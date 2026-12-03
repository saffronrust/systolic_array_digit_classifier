import json
import random
import re
import sys
import threading
import time
from pathlib import Path

from PyQt6.QtCore import Qt, QRectF, QPointF, pyqtSignal, QObject
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QBrush, QPolygonF
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

try:
    import serial
    import serial.tools.list_ports
except ImportError:
    serial = None

BAUD_RATE = 115200
MODEL_PATH = Path(__file__).resolve().parent / "digit_model.json"

# Post-P&R RO baselines from SPEF + GF180MCU Liberty
TT_INV_MHZ = 129.28
TT_NAND_MHZ = 83.83
TT_NOR_MHZ = 68.72
TT_NOR_NAND_RATIO = 0.820

FF_INV_MHZ = 216.82
FF_NOR_NAND_RATIO = 0.844

SS_INV_MHZ = 66.82
SS_NOR_NAND_RATIO = 0.805

FMAX_LINE_RE = re.compile(r"^\s*(\d+)\s*MHz\s*->\s*(\S+)\s*\[(PASS|FAIL)\]")
RO_LINE_RE = re.compile(
    r"INV=([\d.]+)\s*MHz\s*\|\s*NAND2=([\d.]+)\s*MHz\s*\|\s*NOR2=([\d.]+)\s*MHz\s*\|\s*NOR2/NAND2=([\d.]+)"
)


# -----------------------------------------------------------------------------
# Preprocessing, Software Mirror & Corner Classifier
# -----------------------------------------------------------------------------
def preprocess_pixels(pixels):
    """Centers the drawing by center-of-mass inside the 8x8 grid (values 0..8)."""
    total = sum(pixels)
    if total == 0:
        return list(pixels)

    grid = [pixels[r * 8 : (r + 1) * 8] for r in range(8)]
    com_r = sum(r * grid[r][c] for r in range(8) for c in range(8)) / total
    com_c = sum(c * grid[r][c] for r in range(8) for c in range(8)) / total
    shift_r = int(round(3.5 - com_r))
    shift_c = int(round(3.5 - com_c))

    out = [0] * 64
    for r in range(8):
        for c in range(8):
            nr, nc = r + shift_r, c + shift_c
            if 0 <= nr < 8 and 0 <= nc < 8:
                out[nr * 8 + nc] = grid[r][c]
    return out


def sim_2x2_matmul(A, W):
    """Bit-exact software mirror of tt_um_systolic_array."""
    c00 = (A[0][0] * W[0][0] + A[0][1] * W[1][0]) & 0xFF
    c01 = (A[0][0] * W[0][1] + A[0][1] * W[1][1]) & 0xFF
    c10 = (A[1][0] * W[0][0] + A[1][1] * W[1][0]) & 0xFF
    c11 = (A[1][0] * W[0][1] + A[1][1] * W[1][1]) & 0xFF
    return [[c00, c01], [c10, c11]]


def _run_layer_sim(x_vec, layer):
    """Tiles a single dense layer through sim_2x2_matmul using all 4 PEs."""
    W = layer["W_uint4"]
    zp = layer["zp"]
    scale = layer["scale"]
    bias = layer["bias"]
    out_dim = len(W)
    in_dim = len(x_vec)

    x_sum = sum(x_vec)
    out = [0.0] * out_dim

    for c in range(0, out_dim, 2):
        acc0 = 0
        acc1 = 0
        w0 = W[c]
        w1 = W[c + 1]

        for k in range(0, in_dim, 4):
            A = [[x_vec[k], x_vec[k + 1]], [x_vec[k + 2], x_vec[k + 3]]]
            W_first = [[w0[k], w1[k]], [w0[k + 1], w1[k + 1]]]
            W_second = [[w0[k + 2], w1[k + 2]], [w0[k + 3], w1[k + 3]]]

            r1 = sim_2x2_matmul(A, W_first)
            r2 = sim_2x2_matmul(A, W_second)
            acc0 += r1[0][0] + r2[1][0]
            acc1 += r1[0][1] + r2[1][1]

        out[c] = (acc0 - zp[c] * x_sum) * scale[c] + bias[c]
        out[c + 1] = (acc1 - zp[c + 1] * x_sum) * scale[c + 1] + bias[c + 1]

    return out


def sim_classify(model, pixels):
    """Runs 2-layer (64->32->10) INT4 inference on the simulated 2x2 systolic array."""
    x = preprocess_pixels(pixels)
    z1 = _run_layer_sim(x, model["layer1"])
    h_int = [min(8, max(0, int(round(v)))) for v in z1]
    scores = _run_layer_sim(h_int, model["layer2"])
    pred = max(range(10), key=lambda i: scores[i])
    return pred, scores


def classify_corner(mhz_inv, nor_nand):
    """Classifies die into FF, TT, SS, FS, or SF against calibrated TT baselines."""
    if mhz_inv <= 0 or nor_nand <= 0:
        return "UNKNOWN (no toggle)"

    speed_rel = (mhz_inv - TT_INV_MHZ) / TT_INV_MHZ
    skew_rel = (nor_nand - TT_NOR_NAND_RATIO) / TT_NOR_NAND_RATIO

    if abs(speed_rel) < 0.12 and skew_rel <= -0.12:
        corner = "FS (Fast NMOS / Slow PMOS)"
    elif abs(speed_rel) < 0.12 and skew_rel >= 0.12:
        corner = "SF (Slow NMOS / Fast PMOS)"
    elif speed_rel >= 0.12:
        corner = "FF (Fast NMOS / Fast PMOS)"
    elif speed_rel <= -0.12:
        corner = "SS (Slow NMOS / Slow PMOS)"
    else:
        corner = "TT (Typical / Typical)"

    return f"{corner} [speed {speed_rel * 100.0:+.1f}%, skew {skew_rel * 100.0:+.1f}%]"


# -----------------------------------------------------------------------------
# Thread-Safe Qt Signals & Custom Widgets
# -----------------------------------------------------------------------------
class WorkerSignals(QObject):
    log = pyqtSignal(str)
    prediction = pyqtSignal(str, list)
    bringup_done = pyqtSignal()
    ro_result = pyqtSignal(float, float, float, float)
    fmax_start = pyqtSignal()
    fmax_step = pyqtSignal(int, str, bool)


class PixelCanvas(QWidget):
    grid_changed = pyqtSignal()

    def __init__(self, cell_size=46, parent=None):
        super().__init__(parent)
        self.cell_size = cell_size
        self.pixels = [0] * 64
        self.hover_idx = -1
        self.setFixedSize(cell_size * 8 + 2, cell_size * 8 + 2)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def clear(self):
        self.pixels = [0] * 64
        self.update()
        self.grid_changed.emit()

    def _cell_from_pos(self, pos):
        col = int(pos.x()) // self.cell_size
        row = int(pos.y()) // self.cell_size
        if 0 <= row < 8 and 0 <= col < 8:
            return row * 8 + col
        return -1

    def _paint_at(self, pos, value):
        idx = self._cell_from_pos(pos)
        if idx != -1 and self.pixels[idx] != value:
            self.pixels[idx] = value
            self.update()
            self.grid_changed.emit()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._paint_at(event.position(), 8)
        elif event.button() == Qt.MouseButton.RightButton:
            self._paint_at(event.position(), 0)

    def mouseMoveEvent(self, event):
        self.hover_idx = self._cell_from_pos(event.position())
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._paint_at(event.position(), 8)
        elif event.buttons() & Qt.MouseButton.RightButton:
            self._paint_at(event.position(), 0)
        else:
            self.update()

    def leaveEvent(self, event):
        self.hover_idx = -1
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#0b1120"))

        pad = 2
        for r in range(8):
            for c in range(8):
                idx = r * 8 + c
                val = self.pixels[idx]
                x = c * self.cell_size + 1
                y = r * self.cell_size + 1
                rect = QRectF(
                    x + pad, y + pad, self.cell_size - 2 * pad, self.cell_size - 2 * pad
                )

                if val > 0:
                    fill = QColor("#38bdf8")
                elif idx == self.hover_idx:
                    fill = QColor("#1e293b")
                else:
                    fill = QColor("#111827")

                painter.setBrush(QBrush(fill))
                painter.setPen(QPen(QColor("#1e293b"), 1))
                painter.drawRoundedRect(rect, 6, 6)


class ProcessCornerPlot(QWidget):
    """2D scatter plot mapping measured (f_INV, f_NOR2/f_NAND2) against corner regions."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.points = []
        self.setMinimumSize(360, 290)

    def add_point(self, inv_mhz, ratio):
        self.points.append((inv_mhz, ratio))
        if len(self.points) > 12:
            self.points = self.points[-12:]
        self.update()

    def clear_points(self):
        self.points.clear()
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = self.width(), self.height()
        m_l, m_r, m_t, m_b = 58, 22, 20, 44
        pw = max(10, w - m_l - m_r)
        ph = max(10, h - m_t - m_b)

        x_min, x_max = 45.0, 240.0
        y_min, y_max = 0.62, 1.02

        def to_px(x, y):
            xc = max(x_min, min(x_max, x))
            yc = max(y_min, min(y_max, y))
            px = m_l + ((xc - x_min) / (x_max - x_min)) * pw
            py = m_t + (1.0 - (yc - y_min) / (y_max - y_min)) * ph
            return px, py

        p.fillRect(self.rect(), QColor("#0b1120"))

        x_lo = TT_INV_MHZ * 0.88
        x_hi = TT_INV_MHZ * 1.12
        y_lo = TT_NOR_NAND_RATIO * 0.88
        y_hi = TT_NOR_NAND_RATIO * 1.12

        def fill_region(x0, x1, y0, y1, color_hex, alpha, label):
            px0, py1 = to_px(x0, y0)
            px1, py0 = to_px(x1, y1)
            rect = QRectF(px0, py0, px1 - px0, py1 - py0)
            c = QColor(color_hex)
            c.setAlpha(alpha)
            p.fillRect(rect, c)
            p.setPen(QColor("#64748b"))
            p.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)

        fill_region(x_min, x_lo, y_min, y_max, "#ef4444", 26, "SS\n(Slow)")
        fill_region(x_hi, x_max, y_min, y_max, "#10b981", 26, "FF\n(Fast)")
        fill_region(x_lo, x_hi, y_hi, y_max, "#a855f7", 28, "SF")
        fill_region(x_lo, x_hi, y_min, y_lo, "#f59e0b", 28, "FS")
        fill_region(x_lo, x_hi, y_lo, y_hi, "#38bdf8", 34, "TT")

        p.setPen(QPen(QColor("#1e293b"), 1))
        for gx in (60, 100, 140, 180, 220):
            px, _ = to_px(gx, y_min)
            p.drawLine(int(px), m_t, int(px), m_t + ph)
        for gy in (0.65, 0.75, 0.85, 0.95):
            _, py = to_px(x_min, gy)
            p.drawLine(m_l, int(py), m_l + pw, int(py))

        dash_pen = QPen(QColor("#475569"), 1, Qt.PenStyle.DashLine)
        p.setPen(dash_pen)
        for bx in (x_lo, x_hi):
            px, _ = to_px(bx, y_min)
            p.drawLine(int(px), m_t, int(px), m_t + ph)
        px_l, py_lo = to_px(x_lo, y_lo)
        px_r, py_hi = to_px(x_hi, y_hi)
        p.drawLine(int(px_l), int(py_lo), int(px_r), int(py_lo))
        p.drawLine(int(px_l), int(py_hi), int(px_r), int(py_hi))

        p.setPen(QPen(QColor("#334155"), 1))
        p.drawRect(m_l, m_t, pw, ph)

        p.setPen(QColor("#94a3b8"))
        p.setFont(QFont("Segoe UI", 8))
        for gx in (60, 100, 140, 180, 220):
            px, _ = to_px(gx, y_min)
            p.drawText(int(px) - 18, m_t + ph + 14, 36, 14, Qt.AlignmentFlag.AlignCenter, f"{gx}")
        for gy in (0.65, 0.75, 0.85, 0.95):
            _, py = to_px(x_min, gy)
            p.drawText(4, int(py) - 7, m_l - 10, 14, Qt.AlignmentFlag.AlignRight, f"{gy:.2f}")

        p.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
        p.drawText(m_l, h - 16, pw, 16, Qt.AlignmentFlag.AlignCenter, "INV RO Frequency (MHz)")
        p.save()
        p.translate(15, m_t + ph / 2)
        p.rotate(-90)
        p.drawText(-70, -8, 140, 16, Qt.AlignmentFlag.AlignCenter, "NOR2 / NAND2 Ratio")
        p.restore()

        refs = [
            ("SS ref", SS_INV_MHZ, SS_NOR_NAND_RATIO, "#f87171"),
            ("TT ref", TT_INV_MHZ, TT_NOR_NAND_RATIO, "#7dd3fc"),
            ("FF ref", FF_INV_MHZ, FF_NOR_NAND_RATIO, "#34d399"),
        ]
        for name, rx, ry, col in refs:
            px, py = to_px(rx, ry)
            r = 5.0
            diamond = QPolygonF(
                [QPointF(px, py - r), QPointF(px + r, py), QPointF(px, py + r), QPointF(px - r, py)]
            )
            p.setBrush(QBrush(QColor(col)))
            p.setPen(QPen(QColor("#0f172a"), 1))
            p.drawPolygon(diamond)
            p.setPen(QColor(col))
            p.setFont(QFont("Segoe UI", 8))
            p.drawText(int(px) + 7, int(py) + 4, name)

        for i, (mx, my) in enumerate(self.points):
            px, py = to_px(mx, my)
            is_latest = i == len(self.points) - 1
            if is_latest:
                glow = QColor("#fbbf24")
                glow.setAlpha(70)
                p.setBrush(QBrush(glow))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawEllipse(QPointF(px, py), 11, 11)

                p.setBrush(QBrush(QColor("#fbbf24")))
                p.setPen(QPen(QColor("#ffffff"), 1.5))
                p.drawEllipse(QPointF(px, py), 5.5, 5.5)

                p.setPen(QColor("#fef08a"))
                p.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
                lbl = f"Die ({mx:.1f}, {my:.3f})"
                lx = int(px) - 55 if px > m_l + pw - 110 else int(px) + 10
                ly = int(py) - 12 if py > m_t + 24 else int(py) + 18
                p.drawText(lx, ly, lbl)
            else:
                old = QColor("#fbbf24")
                old.setAlpha(90)
                p.setBrush(QBrush(old))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawEllipse(QPointF(px, py), 3.5, 3.5)


class FmaxChart(QWidget):
    """Horizontal pass/fail bar chart for Logic BIST FMAX frequency sweeps."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.results = []
        self.setMinimumSize(340, 290)

    def clear_results(self):
        self.results.clear()
        self.update()

    def add_result(self, freq_mhz, sig_str, passed):
        self.results.append((freq_mhz, sig_str, passed))
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor("#0b1120"))

        if not self.results:
            p.setPen(QColor("#64748b"))
            p.setFont(QFont("Segoe UI", 10))
            p.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "No FMAX sweep data yet.\nClick 'FMAX Sweep' below to populate.",
            )
            return

        m_l, m_r, m_t, m_b = 62, 18, 16, 16
        pw = max(10, w - m_l - m_r)
        ph = max(10, h - m_t - m_b)

        n = len(self.results)
        row_h = min(30.0, ph / max(1, n))
        bar_h = max(14.0, row_h - 7.0)
        max_f = max(50.0, max(r[0] for r in self.results))

        for i, (freq, sig, passed) in enumerate(self.results):
            y = m_t + i * row_h + (row_h - bar_h) / 2.0

            p.setPen(QColor("#cbd5e1"))
            p.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
            p.drawText(
                4, int(y), m_l - 10, int(bar_h),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{freq} MHz",
            )

            track = QRectF(m_l, y, pw, bar_h)
            p.setBrush(QBrush(QColor("#1e293b")))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(track, 4, 4)

            fill_w = max(24.0, (freq / max_f) * pw)
            bar_rect = QRectF(m_l, y, fill_w, bar_h)
            bar_col = QColor("#059669") if passed else QColor("#dc2626")
            p.setBrush(QBrush(bar_col))
            p.drawRoundedRect(bar_rect, 4, 4)

            status_txt = f"{sig}  [{'PASS' if passed else 'FAIL'}]"
            p.setPen(QColor("#f8fafc"))
            p.setFont(QFont("Cascadia Mono", 8, QFont.Weight.Bold))
            p.drawText(
                int(m_l + 8), int(y), int(pw - 14), int(bar_h),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                status_txt,
            )


# -----------------------------------------------------------------------------
# Main PyQt6 Application Window
# -----------------------------------------------------------------------------
DARK_QSS = """
QMainWindow, QWidget {
    background-color: #0f172a;
    color: #e2e8f0;
    font-family: "Segoe UI", "Inter", "Ubuntu", sans-serif;
    font-size: 13px;
}
QTabWidget::pane {
    border: none;
    background-color: #0f172a;
}
QTabBar::tab {
    background-color: #1e293b;
    color: #94a3b8;
    border: 1px solid #334155;
    border-bottom: none;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    padding: 8px 18px;
    margin-right: 4px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #0284c7;
    color: #f8fafc;
    border-color: #0ea5e9;
}
QTabBar::tab:hover:!selected {
    background-color: #334155;
    color: #e2e8f0;
}
QFrame#Card {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 10px;
}
QLabel#Title {
    font-size: 16px;
    font-weight: 700;
    color: #f8fafc;
}
QLabel#SectionTitle {
    font-size: 12px;
    font-weight: 600;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}
QLabel#PredDigit {
    font-size: 64px;
    font-weight: 800;
    color: #38bdf8;
    background-color: #0b1120;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 6px;
}
QLabel#BadgeSim {
    background-color: #78350f;
    color: #fde68a;
    border: 1px solid #b45309;
    border-radius: 10px;
    padding: 3px 10px;
    font-weight: 600;
    font-size: 11px;
}
QLabel#BadgeHw {
    background-color: #064e3b;
    color: #6ee7b7;
    border: 1px solid #059669;
    border-radius: 10px;
    padding: 3px 10px;
    font-weight: 600;
    font-size: 11px;
}
QPushButton {
    background-color: #334155;
    color: #f8fafc;
    border: 1px solid #475569;
    border-radius: 6px;
    padding: 7px 14px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #475569;
    border-color: #64748b;
}
QPushButton:pressed {
    background-color: #1e293b;
}
QPushButton:disabled {
    background-color: #1e293b;
    color: #64748b;
    border-color: #334155;
}
QPushButton#PrimaryBtn {
    background-color: #0284c7;
    border-color: #0ea5e9;
}
QPushButton#PrimaryBtn:hover {
    background-color: #0369a1;
}
QComboBox {
    background-color: #0f172a;
    color: #e2e8f0;
    border: 1px solid #475569;
    border-radius: 6px;
    padding: 5px 10px;
    min-width: 180px;
}
QProgressBar {
    background-color: #0f172a;
    border: none;
    border-radius: 4px;
    height: 12px;
    text-align: center;
}
QProgressBar::chunk {
    background-color: #38bdf8;
    border-radius: 4px;
}
QPlainTextEdit#Console {
    background-color: #090d16;
    color: #cbd5e1;
    border: 1px solid #334155;
    border-radius: 8px;
    font-family: "Cascadia Mono", "Consolas", "JetBrains Mono", "Ubuntu Mono", monospace;
    font-size: 12px;
    padding: 8px;
}
"""


class DigitClassifierWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Tiny Tapeout GF 26f — 2×2 Systolic Array")
        self.setMinimumSize(900, 680)

        with open(MODEL_PATH, "r", encoding="utf-8") as f:
            self.model = json.load(f)

        if "layer1" not in self.model or "layer2" not in self.model:
            raise ValueError("digit_model.json missing 'layer1' or 'layer2'.")

        self.ser = None
        self.serial_lock = threading.Lock()
        self.busy = False
        self.bringup_buttons = []

        self.signals = WorkerSignals()
        self.signals.log.connect(self._append_log)
        self.signals.prediction.connect(self._update_prediction_ui)
        self.signals.bringup_done.connect(self._on_bringup_done)
        self.signals.ro_result.connect(self._on_ro_result)
        self.signals.fmax_start.connect(self._on_fmax_start)
        self.signals.fmax_step.connect(self._on_fmax_step)

        self._build_ui()
        self.refresh_ports()
        self._append_log("Ready. Left-click to draw, right-click to erase.")

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(18, 16, 18, 16)
        root_layout.setSpacing(12)

        # --- Top Header & Connection Bar ---
        header = QHBoxLayout()
        title = QLabel("2×2 INT4 Systolic Array — GF 26f Host")
        title.setObjectName("Title")
        header.addWidget(title)
        header.addStretch()

        self.badge = QLabel("SIMULATION MODE")
        self.badge.setObjectName("BadgeSim")
        header.addWidget(self.badge)

        self.port_combo = QComboBox()
        header.addWidget(self.port_combo)

        refresh_btn = QPushButton("Refresh")
        refresh_btn.setToolTip("Refresh serial ports")
        refresh_btn.clicked.connect(self.refresh_ports)
        header.addWidget(refresh_btn)

        self.conn_btn = QPushButton("Connect")
        self.conn_btn.setObjectName("PrimaryBtn")
        self.conn_btn.clicked.connect(self.toggle_connect)
        header.addWidget(self.conn_btn)

        root_layout.addLayout(header)

        # --- Tabs ---
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_classifier_tab(), "Digit Classifier")
        self.tabs.addTab(
            self._build_characterization_tab(), "Bring-Up && Characterization"
        )
        root_layout.addWidget(self.tabs, stretch=1)

    def _build_classifier_tab(self):
        tab = QWidget()
        lay = QHBoxLayout(tab)
        lay.setContentsMargins(0, 12, 0, 0)
        lay.setSpacing(14)

        # Left Card: 8x8 Canvas
        canvas_card = QFrame()
        canvas_card.setObjectName("Card")
        canvas_lay = QVBoxLayout(canvas_card)
        canvas_lay.setContentsMargins(16, 16, 16, 16)
        canvas_lay.setSpacing(12)

        lbl_draw = QLabel("8×8 Input Grid (Left: Draw · Right: Erase)")
        lbl_draw.setObjectName("SectionTitle")
        canvas_lay.addWidget(lbl_draw)

        self.canvas = PixelCanvas(cell_size=46)
        self.canvas.grid_changed.connect(self.predict_digit)
        canvas_lay.addWidget(self.canvas, alignment=Qt.AlignmentFlag.AlignCenter)

        canvas_btns = QHBoxLayout()
        btn_predict = QPushButton("Predict")
        btn_predict.setObjectName("PrimaryBtn")
        btn_predict.clicked.connect(self.predict_digit)
        btn_clear = QPushButton("Clear Grid")
        btn_clear.clicked.connect(self.clear_grid)
        canvas_btns.addWidget(btn_predict)
        canvas_btns.addWidget(btn_clear)
        canvas_lay.addLayout(canvas_btns)
        canvas_lay.addStretch()

        lay.addWidget(canvas_card)

        # Right Card: Prediction & 0-9 Score Bars
        pred_card = QFrame()
        pred_card.setObjectName("Card")
        pred_lay = QVBoxLayout(pred_card)
        pred_lay.setContentsMargins(18, 16, 18, 16)
        pred_lay.setSpacing(10)

        lbl_pred = QLabel("Predicted Digit")
        lbl_pred.setObjectName("SectionTitle")
        pred_lay.addWidget(lbl_pred)

        self.pred_label = QLabel("—")
        self.pred_label.setObjectName("PredDigit")
        self.pred_label.setMinimumHeight(104)
        self.pred_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pred_lay.addWidget(self.pred_label)

        lbl_scores = QLabel("Class Scores (64 → 32 → 10 INT4 MLP)")
        lbl_scores.setObjectName("SectionTitle")
        pred_lay.addWidget(lbl_scores)

        self.score_bars = []
        self.score_vals = []
        for d in range(10):
            row = QHBoxLayout()
            row.setSpacing(10)
            d_lbl = QLabel(f"{d}")
            d_lbl.setFixedWidth(16)
            d_lbl.setStyleSheet("font-weight: 700; color: #94a3b8;")
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setTextVisible(False)
            val_lbl = QLabel("0.0")
            val_lbl.setFixedWidth(44)
            val_lbl.setAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            val_lbl.setStyleSheet("color: #94a3b8; font-size: 11px;")

            row.addWidget(d_lbl)
            row.addWidget(bar, stretch=1)
            row.addWidget(val_lbl)
            pred_lay.addLayout(row)

            self.score_bars.append(bar)
            self.score_vals.append(val_lbl)

        pred_lay.addStretch()
        lay.addWidget(pred_card, stretch=1)
        return tab

    def _build_characterization_tab(self):
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(0, 12, 0, 0)
        lay.setSpacing(14)

        # Top Row: Side-by-side charts
        charts_row = QHBoxLayout()
        charts_row.setSpacing(14)

        # Left Card: 2D Process-Corner Scatter Plot
        ro_card = QFrame()
        ro_card.setObjectName("Card")
        ro_lay = QVBoxLayout(ro_card)
        ro_lay.setContentsMargins(14, 14, 14, 14)
        ro_lay.setSpacing(8)

        ro_title = QLabel("2D Process-Corner Map (31-Stage Ring Oscillators)")
        ro_title.setObjectName("SectionTitle")
        ro_lay.addWidget(ro_title)

        self.ro_summary = QLabel("Corner: —")
        self.ro_summary.setStyleSheet("font-weight: 700; color: #fde68a;")
        ro_lay.addWidget(self.ro_summary)

        self.corner_plot = ProcessCornerPlot()
        ro_lay.addWidget(self.corner_plot, stretch=1)
        charts_row.addWidget(ro_card, stretch=1)

        # Right Card: FMAX Pass/Fail Chart
        fmax_card = QFrame()
        fmax_card.setObjectName("Card")
        fmax_lay = QVBoxLayout(fmax_card)
        fmax_lay.setContentsMargins(14, 14, 14, 14)
        fmax_lay.setSpacing(8)

        fmax_title = QLabel("Logic BIST FMAX Frequency Sweep (0xB827)")
        fmax_title.setObjectName("SectionTitle")
        fmax_lay.addWidget(fmax_title)

        self.fmax_summary = QLabel("Max Passing FMAX: —")
        self.fmax_summary.setStyleSheet("font-weight: 700; color: #6ee7b7;")
        fmax_lay.addWidget(self.fmax_summary)

        self.fmax_chart = FmaxChart()
        fmax_lay.addWidget(self.fmax_chart, stretch=1)
        charts_row.addWidget(fmax_card, stretch=1)

        lay.addLayout(charts_row, stretch=3)

        # Bottom Card: Silicon Bring-Up Commands & Console
        dft_card = QFrame()
        dft_card.setObjectName("Card")
        dft_lay = QVBoxLayout(dft_card)
        dft_lay.setContentsMargins(14, 14, 14, 14)
        dft_lay.setSpacing(10)

        dft_header = QHBoxLayout()
        lbl_dft = QLabel("Silicon Bring-Up Commands & Console")
        lbl_dft.setObjectName("SectionTitle")
        dft_header.addWidget(lbl_dft)
        dft_header.addStretch()

        clear_plots_btn = QPushButton("Clear Plots")
        clear_plots_btn.setStyleSheet("padding: 3px 10px; font-size: 11px;")
        clear_plots_btn.clicked.connect(self._clear_plots)
        dft_header.addWidget(clear_plots_btn)

        clear_log_btn = QPushButton("Clear Log")
        clear_log_btn.setStyleSheet("padding: 3px 10px; font-size: 11px;")
        clear_log_btn.clicked.connect(lambda: self.console.clear())
        dft_header.addWidget(clear_log_btn)
        dft_lay.addLayout(dft_header)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        commands = [
            ("MATMUL Selftest", "MATMUL", 2.0),
            ("Logic BIST (0xB827)", "BIST", 2.0),
            ("FMAX Sweep", "FMAX", 6.0),
            ("3× Ring Osc (RO)", "RO", 5.0),
        ]
        for label, cmd, timeout_s in commands:
            btn = QPushButton(label)
            btn.clicked.connect(
                lambda checked=False, c=cmd, t=timeout_s: self.trigger_bringup(c, t)
            )
            btn_row.addWidget(btn)
            self.bringup_buttons.append(btn)
        dft_lay.addLayout(btn_row)

        self.console = QPlainTextEdit()
        self.console.setObjectName("Console")
        self.console.setReadOnly(True)
        self.console.setMinimumHeight(165)
        dft_lay.addWidget(self.console, stretch=1)

        lay.addWidget(dft_card, stretch=2)
        return tab

    # -------------------------------------------------------------------------
    # Chart Update Slots
    # -------------------------------------------------------------------------
    def _clear_plots(self):
        self.corner_plot.clear_points()
        self.fmax_chart.clear_results()
        self.ro_summary.setText("Corner: —")
        self.fmax_summary.setText("Max Passing FMAX: —")

    def _on_ro_result(self, inv_mhz, nand_mhz, nor_mhz, ratio):
        self.corner_plot.add_point(inv_mhz, ratio)
        self.ro_summary.setText(f"Corner: {classify_corner(inv_mhz, ratio)}")

    def _on_fmax_start(self):
        self.fmax_chart.clear_results()
        self.fmax_summary.setText("Max Passing FMAX: sweeping...")

    def _on_fmax_step(self, freq_mhz, sig_str, passed):
        self.fmax_chart.add_result(freq_mhz, sig_str, passed)
        passing = [f for f, _, ok in self.fmax_chart.results if ok]
        best = max(passing) if passing else 0
        self.fmax_summary.setText(f"Max Passing FMAX: {best} MHz")

    # -------------------------------------------------------------------------
    # Serial Connection Management (Windows COMx + Linux /dev/ttyACMx)
    # -------------------------------------------------------------------------
    def refresh_ports(self):
        current_dev = self.port_combo.currentData()
        self.port_combo.clear()
        if serial is None:
            self.port_combo.addItem("pyserial not installed", None)
            return

        ports = list(serial.tools.list_ports.comports())
        if not ports:
            self.port_combo.addItem("No ports found", None)
            return

        ports.sort(key=lambda p: (0 if p.vid == 0x2E8A else 1, p.device))
        for p in ports:
            desc = p.description if p.description and p.description != "n/a" else ""
            label = f"{p.device} — {desc}" if desc else p.device
            self.port_combo.addItem(label, p.device)

        if current_dev:
            idx = self.port_combo.findData(current_dev)
            if idx >= 0:
                self.port_combo.setCurrentIndex(idx)

    def _update_badge(self, connected, port_name=""):
        if connected:
            self.badge.setText(f"HARDWARE: {port_name}")
            self.badge.setObjectName("BadgeHw")
            self.conn_btn.setText("Disconnect")
        else:
            self.badge.setText("SIMULATION MODE")
            self.badge.setObjectName("BadgeSim")
            self.conn_btn.setText("Connect")
        self.badge.style().unpolish(self.badge)
        self.badge.style().polish(self.badge)

    def toggle_connect(self):
        if self.ser and self.ser.is_open:
            self.ser.close()
            self.ser = None
            self._update_badge(False)
            self._append_log("Disconnected — switched to Simulation Mode.")
            return

        if serial is None:
            self._append_log("[ERR] pyserial is not installed.")
            return

        port = self.port_combo.currentData()
        if not port:
            self._append_log("[ERR] Select a valid serial port first.")
            return

        try:
            self.ser = serial.Serial(port, BAUD_RATE, timeout=2.0)
            self.ser.dtr = True
            time.sleep(0.4)
            self.ser.reset_input_buffer()
            self._update_badge(True, port)
            self._append_log(
                f"Connected to GF 26f demo board on {port} @ {BAUD_RATE} baud."
            )
        except Exception as e:
            self.ser = None
            self._append_log(f"[ERR] Could not open {port}: {e}")

    def closeEvent(self, event):
        if self.ser and self.ser.is_open:
            try:
                self.ser.close()
            except Exception:
                pass
        event.accept()

    # -------------------------------------------------------------------------
    # Inference & Bring-Up Logic
    # -------------------------------------------------------------------------
    def _append_log(self, msg):
        self.console.appendPlainText(msg)

    def clear_grid(self):
        self.canvas.clear()
        self.pred_label.setText("—")
        for bar, lbl in zip(self.score_bars, self.score_vals):
            bar.setValue(0)
            lbl.setText("0.0")

    def _update_prediction_ui(self, pred_str, scores):
        self.pred_label.setText(pred_str)
        if not scores:
            return
        min_s, max_s = min(scores), max(scores)
        span = max(1e-6, max_s - min_s)
        for d in range(min(10, len(scores))):
            pct = int(((scores[d] - min_s) / span) * 100)
            self.score_bars[d].setValue(pct)
            self.score_vals[d].setText(f"{scores[d]:.1f}")

    def predict_digit(self):
        pixels = self.canvas.pixels
        if sum(pixels) == 0:
            self.pred_label.setText("—")
            return

        if self.ser is None:
            pred, scores = sim_classify(self.model, pixels)
            self._update_prediction_ui(str(pred), scores)
            return

        processed = preprocess_pixels(pixels)
        payload = ",".join(str(p) for p in processed) + "\n"
        threading.Thread(
            target=self._send_predict_worker, args=(payload,), daemon=True
        ).start()

    def _send_predict_worker(self, payload):
        with self.serial_lock:
            try:
                self.ser.reset_input_buffer()
                self.ser.write(payload.encode("utf-8"))
                line = self.ser.readline().decode("utf-8", errors="replace").strip()
                if line.startswith("PRED:"):
                    parts = line.split(":")
                    pred_str = parts[1]
                    scores = (
                        [float(x) for x in parts[2].split(",")]
                        if len(parts) > 2
                        else []
                    )
                    self.signals.prediction.emit(pred_str, scores)
                elif line:
                    self.signals.log.emit(f"[ASIC] {line}")
            except Exception as e:
                self.signals.log.emit(f"[ERR] Serial inference failed: {e}")

    def trigger_bringup(self, cmd, read_window_s):
        if self.busy:
            return

        if self.ser is None:
            self._run_simulated_bringup(cmd)
            return

        self.busy = True
        for btn in self.bringup_buttons:
            btn.setEnabled(False)
        if cmd == "FMAX":
            self.signals.fmax_start.emit()
        self._append_log(f">>> Sending {cmd}...")
        threading.Thread(
            target=self._bringup_worker, args=(cmd, read_window_s), daemon=True
        ).start()

    def _on_bringup_done(self):
        self.busy = False
        for btn in self.bringup_buttons:
            btn.setEnabled(True)

    def _bringup_worker(self, cmd, read_window_s):
        with self.serial_lock:
            try:
                self.ser.reset_input_buffer()
                self.ser.write((cmd + "\n").encode("utf-8"))

                end_time = time.time() + read_window_s
                while time.time() < end_time:
                    raw = self.ser.readline()
                    if not raw:
                        break
                    line = raw.decode("utf-8", errors="replace").strip()
                    if line:
                        self.signals.log.emit(line)

                        m_fmax = FMAX_LINE_RE.match(line)
                        if m_fmax:
                            self.signals.fmax_step.emit(
                                int(m_fmax.group(1)),
                                m_fmax.group(2),
                                m_fmax.group(3) == "PASS",
                            )

                        m_ro = RO_LINE_RE.search(line)
                        if m_ro:
                            self.signals.ro_result.emit(
                                float(m_ro.group(1)),
                                float(m_ro.group(2)),
                                float(m_ro.group(3)),
                                float(m_ro.group(4)),
                            )

                        if (
                            line.startswith("MATMUL SELFTEST:")
                            or line.startswith("BIST:")
                            or line.startswith("Max passing frequency:")
                            or "Estimated raw 31-stage RO:" in line
                        ):
                            break
            except Exception as e:
                self.signals.log.emit(f"[ERR] {cmd} failed: {e}")
            finally:
                self.signals.bringup_done.emit()

    def _run_simulated_bringup(self, cmd):
        self._append_log(
            f">>> [{cmd}] (Simulation preview — connect board for real silicon)"
        )
        if cmd == "MATMUL":
            ok1 = (
                sim_2x2_matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]])
                == [[19, 22], [43, 50]]
            )
            ok2 = (
                sim_2x2_matmul([[8, 8], [8, 8]], [[15, 15], [15, 15]])
                == [[240, 240], [240, 240]]
            )
            ok3 = (
                sim_2x2_matmul([[0, 0], [0, 0]], [[0, 0], [0, 0]])
                == [[0, 0], [0, 0]]
            )
            self._append_log(f"Basic 2x2 matmul: {'PASS' if ok1 else 'FAIL'}")
            self._append_log(f"Max boundary (240): {'PASS' if ok2 else 'FAIL'}")
            self._append_log(f"Back-to-back zero flush: {'PASS' if ok3 else 'FAIL'}")
            self._append_log(
                f"MATMUL SELFTEST: {'ALL PASS' if (ok1 and ok2 and ok3) else 'FAILED'}"
            )
        elif cmd == "BIST":
            self._append_log("BIST: PASS 0xb827 (golden RTL signature)")
        elif cmd == "FMAX":
            self._on_fmax_start()
            freqs = (1, 5, 10, 15, 20, 25, 30, 40, 50)
            for f in freqs:
                passed = f <= 40
                sig = "0xB827" if passed else "0x3F12"
                status = "PASS" if passed else "FAIL"
                self._append_log(f"{f:>3} MHz -> {sig} [{status}]")
                self._on_fmax_step(f, sig, passed)
            self._append_log("Max passing frequency: 40 MHz (simulated preview)")
        elif cmd == "RO":
            inv = TT_INV_MHZ * random.uniform(0.95, 1.05)
            nand = TT_NAND_MHZ * random.uniform(0.95, 1.05)
            nor = TT_NOR_MHZ * random.uniform(0.95, 1.05)
            ratio = nor / nand
            self._append_log(
                f"[SIM] INV   RO divided: {inv * 1e6 / 65536.0:.1f} Hz | {inv:.2f} MHz"
            )
            self._append_log(
                f"[SIM] NAND2 RO divided: {nand * 1e6 / 65536.0:.1f} Hz | {nand:.2f} MHz"
            )
            self._append_log(
                f"[SIM] NOR2  RO divided: {nor * 1e6 / 65536.0:.1f} Hz | {nor:.2f} MHz"
            )
            self._append_log(f"Estimated process corner: {classify_corner(inv, ratio)}")
            self._append_log(
                f"Estimated raw 31-stage RO: INV={inv:.2f} MHz | NAND2={nand:.2f} MHz | "
                f"NOR2={nor:.2f} MHz | NOR2/NAND2={ratio:.3f}"
            )
            self._on_ro_result(inv, nand, nor, ratio)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet(DARK_QSS)
    window = DigitClassifierWindow()
    window.show()
    sys.exit(app.exec())