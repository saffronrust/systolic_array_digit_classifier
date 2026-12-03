import json
import threading
import time
import tkinter as tk
from tkinter import scrolledtext

try:
    import serial
except ImportError:
    serial = None

# Set to your Tiny Tapeout demo board USB serial port when hardware arrives
# e.g. "COM3" on Windows, "/dev/ttyACM0" on Linux, "/dev/cu.usbmodem..." on macOS
SERIAL_PORT = None
BAUD_RATE = 115200
MODEL_PATH = "digit_model.json"

import random

# Post-P&R Typical (25C, 3.30V) RO baselines from SPEF + GF180MCU Liberty
TT_INV_MHZ = 129.28
TT_NAND_MHZ = 83.83
TT_NOR_MHZ = 68.72
TT_NOR_NAND_RATIO = 0.820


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
# Preprocessing & Software Mirror of the 2x2 INT4 Systolic Array (2-Layer MLP)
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
    # Layer 1 + ReLU + requantize to 0..8
    z1 = _run_layer_sim(x, model["layer1"])
    h_int = [min(8, max(0, int(round(v)))) for v in z1]
    # Layer 2 -> 10 class scores
    scores = _run_layer_sim(h_int, model["layer2"])
    pred = max(range(10), key=lambda i: scores[i])
    return pred, scores


# -----------------------------------------------------------------------------
# Desktop Drawing & Silicon Bring-Up GUI
# -----------------------------------------------------------------------------
class DigitClassifierApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Tiny Tapeout 2x2 Systolic Array — Digit Classifier & Bring-Up")
        self.root.resizable(False, False)

        with open(MODEL_PATH, "r") as f:
            self.model = json.load(f)

        if "layer1" not in self.model or "layer2" not in self.model:
            raise ValueError(
                "digit_model.json does not contain a 2-layer MLP ('layer1', 'layer2'). "
                "Run train_mlp_qat.py first."
            )

        self.pixels = [0] * 64
        self.rects = []
        self.ser = None
        self.serial_lock = threading.Lock()
        self.busy = False

        self._connect_serial()
        self._build_ui()

    def _connect_serial(self):
        if SERIAL_PORT is None:
            return
        if serial is None:
            print("pyserial not installed; falling back to simulation mode.")
            return
        try:
            self.ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=2.0)
            time.sleep(0.5)
            self.ser.reset_input_buffer()
        except Exception as e:
            print(f"Could not open {SERIAL_PORT}: {e}")
            self.ser = None

    def _build_ui(self):
        main_frame = tk.Frame(self.root, padx=14, pady=14)
        main_frame.pack()

        # Mode banner
        mode_text = (
            f"HARDWARE CONNECTED ({SERIAL_PORT})"
            if self.ser is not None
            else "SIMULATION MODE (set SERIAL_PORT for GF 26f ASIC)"
        )
        mode_fg = "#15803d" if self.ser is not None else "#b45309"
        tk.Label(
            main_frame,
            text=mode_text,
            font=("Helvetica", 10, "bold"),
            fg=mode_fg,
        ).pack(pady=(0, 8))

        # Top area: 8x8 Canvas + Prediction Readout
        top_frame = tk.Frame(main_frame)
        top_frame.pack()

        self.cell_size = 36
        canvas_px = self.cell_size * 8
        self.canvas = tk.Canvas(
            top_frame,
            width=canvas_px,
            height=canvas_px,
            bg="#111827",
            highlightthickness=1,
            highlightbackground="#374151",
        )
        self.canvas.pack(side=tk.LEFT)

        for r in range(8):
            for c in range(8):
                x0 = c * self.cell_size
                y0 = r * self.cell_size
                rect = self.canvas.create_rectangle(
                    x0,
                    y0,
                    x0 + self.cell_size,
                    y0 + self.cell_size,
                    fill="#111827",
                    outline="#1f2937",
                )
                self.rects.append(rect)

        # Left-click draws (value=8), right-click erases (value=0)
        self.canvas.bind("<B1-Motion>", lambda e: self._on_paint(e, value=8))
        self.canvas.bind("<Button-1>", lambda e: self._on_paint(e, value=8))
        self.canvas.bind("<B3-Motion>", lambda e: self._on_paint(e, value=0))
        self.canvas.bind("<Button-3>", lambda e: self._on_paint(e, value=0))

        # Right-side Prediction & Clear Controls
        side_frame = tk.Frame(top_frame, padx=16)
        side_frame.pack(side=tk.LEFT, fill=tk.Y)

        tk.Label(side_frame, text="Predicted Digit", font=("Helvetica", 11)).pack()
        self.pred_var = tk.StringVar(value="-")
        tk.Label(
            side_frame,
            textvariable=self.pred_var,
            font=("Helvetica", 56, "bold"),
            fg="#2563eb",
        ).pack(pady=6)

        tk.Button(
            side_frame,
            text="Predict",
            width=12,
            command=self.predict_digit,
        ).pack(pady=4)

        tk.Button(
            side_frame,
            text="Clear Grid",
            width=12,
            command=self.clear_grid,
        ).pack(pady=4)

        # Silicon Bring-Up Panel (MATMUL, BIST, FMAX, RO)
        bringup_frame = tk.LabelFrame(
            main_frame,
            text="Silicon Bring-Up Commands",
            padx=10,
            pady=8,
            font=("Helvetica", 10, "bold"),
        )
        bringup_frame.pack(fill=tk.X, pady=(14, 0))

        btn_row = tk.Frame(bringup_frame)
        btn_row.pack(fill=tk.X)

        self.bringup_buttons = []
        commands = [
            ("MATMUL", "MATMUL", 2.0),
            ("BIST (0xB827)", "BIST", 2.0),
            ("FMAX Sweep", "FMAX", 6.0),
            ("Ring Osc (RO)", "RO", 5.0),
        ]
        for label, cmd, timeout_s in commands:
            btn = tk.Button(
                btn_row,
                text=label,
                width=13,
                command=lambda c=cmd, t=timeout_s: self.trigger_bringup(c, t),
            )
            btn.pack(side=tk.LEFT, padx=3)
            self.bringup_buttons.append(btn)

        self.log_box = scrolledtext.ScrolledText(
            bringup_frame,
            height=12,
            width=90,
            wrap=tk.WORD,
            font=("Courier", 9),
            state=tk.DISABLED,
            bg="#0f172a",
            fg="#e2e8f0",
        )
        self.log_box.pack(fill=tk.X, pady=(8, 0))

        self._log("Ready. Left-click to draw, right-click to erase.")

    def _log(self, msg):
        def append():
            self.log_box.configure(state=tk.NORMAL)
            self.log_box.insert(tk.END, msg + "\n")
            self.log_box.see(tk.END)
            self.log_box.configure(state=tk.DISABLED)

        self.root.after(0, append)

    def _set_buttons_enabled(self, enabled):
        state = tk.NORMAL if enabled else tk.DISABLED
        for btn in self.bringup_buttons:
            btn.configure(state=state)

    def _on_paint(self, event, value=8):
        col = event.x // self.cell_size
        row = event.y // self.cell_size
        if not (0 <= row < 8 and 0 <= col < 8):
            return

        idx = row * 8 + col
        if self.pixels[idx] == value:
            return

        self.pixels[idx] = value
        shade = int((value / 8.0) * 255)
        hex_color = "#111827" if value == 0 else f"#{shade:02x}{shade:02x}{shade:02x}"
        self.canvas.itemconfig(self.rects[idx], fill=hex_color)
        self.predict_digit()

    def clear_grid(self):
        self.pixels = [0] * 64
        for rect in self.rects:
            self.canvas.itemconfig(rect, fill="#111827")
        self.pred_var.set("-")

    def predict_digit(self):
        if sum(self.pixels) == 0:
            self.pred_var.set("-")
            return

        if self.ser is None:
            pred, _ = sim_classify(self.model, self.pixels)
            self.pred_var.set(str(pred))
            return

        processed = preprocess_pixels(self.pixels)
        payload = ",".join(str(p) for p in processed) + "\n"
        threading.Thread(
            target=self._send_predict_worker,
            args=(payload,),
            daemon=True,
        ).start()

    def _send_predict_worker(self, payload):
        with self.serial_lock:
            try:
                self.ser.reset_input_buffer()
                self.ser.write(payload.encode("utf-8"))
                line = self.ser.readline().decode("utf-8", errors="replace").strip()
                if line.startswith("PRED:"):
                    pred_str = line.split(":")[1]
                    self.root.after(0, lambda: self.pred_var.set(pred_str))
                elif line:
                    self._log(f"[ASIC] {line}")
            except Exception as e:
                self._log(f"[ERR] Serial inference failed: {e}")

    def trigger_bringup(self, cmd, read_window_s):
        if self.busy:
            return

        if self.ser is None:
            self._run_simulated_bringup(cmd)
            return

        self.busy = True
        self._set_buttons_enabled(False)
        self._log(f">>> Sending {cmd}...")
        threading.Thread(
            target=self._bringup_worker,
            args=(cmd, read_window_s),
            daemon=True,
        ).start()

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
                        self._log(line)
                        if (
                            line.startswith("MATMUL SELFTEST:")
                            or line.startswith("BIST:")
                            or line.startswith("Max passing frequency:")
                            or "Estimated raw 31-stage RO:" in line
                        ):
                            break
            except Exception as e:
                self._log(f"[ERR] {cmd} failed: {e}")
            finally:
                def finish():
                    self.busy = False
                    self._set_buttons_enabled(True)

                self.root.after(0, finish)

    def _run_simulated_bringup(self, cmd):
        """Local preview when SERIAL_PORT is None."""
        self._log(f">>> [{cmd}] (Simulation preview — set SERIAL_PORT for real silicon)")
        if cmd == "MATMUL":
            ok1 = sim_2x2_matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]]) == [[19, 22], [43, 50]]
            ok2 = sim_2x2_matmul([[8, 8], [8, 8]], [[15, 15], [15, 15]]) == [[240, 240], [240, 240]]
            ok3 = sim_2x2_matmul([[0, 0], [0, 0]], [[0, 0], [0, 0]]) == [[0, 0], [0, 0]]
            self._log(f"Basic 2x2 matmul: {'PASS' if ok1 else 'FAIL'}")
            self._log(f"Max boundary (240): {'PASS' if ok2 else 'FAIL'}")
            self._log(f"Back-to-back zero flush: {'PASS' if ok3 else 'FAIL'}")
            self._log(f"MATMUL SELFTEST: {'ALL PASS' if (ok1 and ok2 and ok3) else 'FAILED'}")
        elif cmd == "BIST":
            self._log("BIST: PASS 0xb827 (golden RTL signature)")
        elif cmd == "FMAX":
            self._log("FMAX sweep requires physical GF 26f hardware (SERIAL_PORT).")
        elif cmd == "RO":
            # Mock a typical TT die with +/-2% measurement jitter
            inv = TT_INV_MHZ * random.uniform(0.98, 1.02)
            nand = TT_NAND_MHZ * random.uniform(0.98, 1.02)
            nor = TT_NOR_MHZ * random.uniform(0.98, 1.02)
            ratio = nor / nand

            self._log(f"[SIM] INV   RO divided: {inv * 1e6 / 65536.0:.1f} Hz | {inv:.2f} MHz")
            self._log(f"[SIM] NAND2 RO divided: {nand * 1e6 / 65536.0:.1f} Hz | {nand:.2f} MHz")
            self._log(f"[SIM] NOR2  RO divided: {nor * 1e6 / 65536.0:.1f} Hz | {nor:.2f} MHz")
            self._log(f"Estimated process corner: {classify_corner(inv, ratio)}")
            self._log(
                f"Estimated raw 31-stage RO: INV={inv:.2f} MHz | NAND2={nand:.2f} MHz | "
                f"NOR2={nor:.2f} MHz | NOR2/NAND2={ratio:.3f}"
            )


if __name__ == "__main__":
    root = tk.Tk()
    app = DigitClassifierApp(root)
    root.mainloop()