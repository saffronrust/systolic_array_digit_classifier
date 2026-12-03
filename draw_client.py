import time
import tkinter as tk
from tkinter import ttk
import serial
import serial.tools.list_ports

GRID_SIZE = 8
CELL_PX = 44


class SystolicDrawClient:
    def __init__(self, root):
        self.root = root
        self.root.title("Tiny Tapeout GF 26f — 2x2 Systolic Array Digit Classifier")
        self.root.resizable(False, False)

        self.ser = None
        self.grid = [[0 for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]
        self.rects = [[None for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]

        self._build_ui()
        self.refresh_ports()

    def _build_ui(self):
        # Top Serial Connection Bar
        conn_frame = ttk.Frame(self.root, padding=8)
        conn_frame.pack(fill="x")

        ttk.Label(conn_frame, text="Port:").pack(side="left")
        self.port_var = tk.StringVar()
        self.port_combo = ttk.Combobox(conn_frame, textvariable=self.port_var, width=18, state="readonly")
        self.port_combo.pack(side="left", padx=4)

        ttk.Button(conn_frame, text="Refresh", command=self.refresh_ports).pack(side="left", padx=2)
        self.conn_btn = ttk.Button(conn_frame, text="Connect", command=self.toggle_connect)
        self.conn_btn.pack(side="left", padx=4)

        # Silicon Bring-Up & DFT Controls
        dft_frame = ttk.LabelFrame(self.root, text="On-Chip DFT & Process Characterization", padding=8)
        dft_frame.pack(fill="x", padx=8, pady=4)

        btn_row = ttk.Frame(dft_frame)
        btn_row.pack(fill="x")
        ttk.Button(btn_row, text="Run Logic BIST (0xB827)", command=self.run_bist_check).pack(side="left", padx=4)
        ttk.Button(btn_row, text="Measure 3x Ring Osc (RO)", command=self.run_ro_check).pack(side="left", padx=4)

        self.status_var = tk.StringVar(value="Status: Disconnected")
        status_lbl = ttk.Label(dft_frame, textvariable=self.status_var, wraplength=520, foreground="#1a4b84")
        status_lbl.pack(fill="x", pady=(6, 0))

        # Main Drawing Canvas + Prediction Readout
        main_frame = ttk.Frame(self.root, padding=8)
        main_frame.pack(fill="both")

        canvas_size = GRID_SIZE * CELL_PX
        self.canvas = tk.Canvas(main_frame, width=canvas_size, height=canvas_size, bg="#111111", highlightthickness=1)
        self.canvas.pack(side="left")

        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                x0, y0 = c * CELL_PX, r * CELL_PX
                rect = self.canvas.create_rectangle(
                    x0, y0, x0 + CELL_PX, y0 + CELL_PX, fill="#111111", outline="#333333"
                )
                self.rects[r][c] = rect

        self.canvas.bind("<B1-Motion>", lambda e: self._paint(e, 7))
        self.canvas.bind("<Button-1>", lambda e: self._paint(e, 7))
        self.canvas.bind("<B3-Motion>", lambda e: self._paint(e, 0))
        self.canvas.bind("<Button-3>", lambda e: self._paint(e, 0))

        # Right-hand Inference & Score Bars
        right_frame = ttk.Frame(main_frame, padding=(12, 0, 0, 0))
        right_frame.pack(side="left", fill="both", expand=True)

        self.pred_var = tk.StringVar(value="Prediction: —")
        ttk.Label(right_frame, textvariable=self.pred_var, font=("Helvetica", 18, "bold")).pack(anchor="w")

        self.score_bars = []
        self.score_labels = []
        for d in range(10):
            row = ttk.Frame(right_frame)
            row.pack(fill="x", pady=1)
            ttk.Label(row, text=f"{d}:", width=2).pack(side="left")
            bar = ttk.Progressbar(row, length=120, maximum=100, mode="determinate")
            bar.pack(side="left", padx=4)
            lbl = ttk.Label(row, text="0", width=5)
            lbl.pack(side="left")
            self.score_bars.append(bar)
            self.score_labels.append(lbl)

        ctrl_row = ttk.Frame(right_frame)
        ctrl_row.pack(fill="x", pady=(10, 0))
        ttk.Button(ctrl_row, text="Classify", command=self.send_image).pack(side="left", padx=2)
        ttk.Button(ctrl_row, text="Clear", command=self.clear_grid).pack(side="left", padx=2)

    def refresh_ports(self):
        ports = [p.device for p in serial.tools.list_ports.comports()]
        self.port_combo["values"] = ports
        if ports and not self.port_var.get():
            self.port_var.set(ports[0])

    def toggle_connect(self):
        if self.ser and self.ser.is_open:
            self.ser.close()
            self.ser = None
            self.conn_btn.config(text="Connect")
            self.status_var.set("Status: Disconnected")
            return

        port = self.port_var.get()
        if not port:
            self.status_var.set("Status: Select a serial port first")
            return

        try:
            self.ser = serial.Serial(port, 115200, timeout=0.5)
            time.sleep(0.2)
            self.conn_btn.config(text="Disconnect")
            self.status_var.set(f"Status: Connected to {port}")
        except Exception as e:
            self.status_var.set(f"Connection failed: {e}")

    def _paint(self, event, val):
        c = event.x // CELL_PX
        r = event.y // CELL_PX
        if 0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE:
            self.grid[r][c] = val
            color = "#f5f5f5" if val > 0 else "#111111"
            self.canvas.itemconfig(self.rects[r][c], fill=color)
            # Soft anti-aliasing on neighboring pixels when drawing
            if val > 0:
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE and self.grid[nr][nc] < 3:
                        self.grid[nr][nc] = 3
                        self.canvas.itemconfig(self.rects[nr][nc], fill="#6e6e6e")

    def clear_grid(self):
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                self.grid[r][c] = 0
                self.canvas.itemconfig(self.rects[r][c], fill="#111111")
        self.pred_var.set("Prediction: —")
        for d in range(10):
            self.score_bars[d]["value"] = 0
            self.score_labels[d].config(text="0")

    def send_image(self):
        if not self.ser or not self.ser.is_open:
            self.status_var.set("Status: Connect to board before classifying")
            return

        flat = [str(self.grid[r][c]) for r in range(GRID_SIZE) for c in range(GRID_SIZE)]
        self.ser.reset_input_buffer()
        self.ser.write(("IMG " + " ".join(flat) + "\n").encode("utf-8"))

        deadline = time.time() + 2.0
        while time.time() < deadline:
            raw = self.ser.readline()
            if not raw:
                continue
            line = raw.decode("utf-8", errors="ignore").strip()
            if line.startswith("PRED:"):
                # Format: PRED: 3 | SCORES: s0 s1 ... s9
                parts = line.split("|")
                pred = parts[0].replace("PRED:", "").strip()
                self.pred_var.set(f"Prediction: {pred}")
                if len(parts) > 1 and "SCORES:" in parts[1]:
                    scores = [int(x) for x in parts[1].replace("SCORES:", "").strip().split()]
                    min_s, max_s = min(scores), max(scores)
                    span = max(1, max_s - min_s)
                    for d in range(min(10, len(scores))):
                        pct = int(((scores[d] - min_s) / span) * 100)
                        self.score_bars[d]["value"] = pct
                        self.score_labels[d].config(text=str(scores[d]))
                return

    def run_bist_check(self):
        if not self.ser or not self.ser.is_open:
            self.status_var.set("BIST: Serial port not connected")
            return

        self.status_var.set("BIST: Running 1,024-cycle scan...")
        self.root.update_idletasks()
        self.ser.reset_input_buffer()
        self.ser.write(b"BIST\n")

        deadline = time.time() + 3.0
        while time.time() < deadline:
            raw = self.ser.readline()
            if not raw:
                continue
            line = raw.decode("utf-8", errors="ignore").strip()
            if line.startswith("BIST:"):
                self.status_var.set(line)
                return
        self.status_var.set("BIST: Timed out waiting for board response")

    def run_ro_check(self):
        if not self.ser or not self.ser.is_open:
            self.status_var.set("RO: Serial port not connected")
            return

        self.status_var.set("RO: Measuring INV, NAND2, NOR2 (~3s)...")
        self.root.update_idletasks()

        self.ser.reset_input_buffer()
        self.ser.write(b"RO\n")

        corner_line = ""
        summary_line = ""
        deadline = time.time() + 6.0

        while time.time() < deadline:
            raw = self.ser.readline()
            if not raw:
                continue
            line = raw.decode("utf-8", errors="ignore").strip()
            if line.startswith("Estimated process corner:"):
                corner_line = line.replace("Estimated process corner:", "").strip()
            elif line.startswith("Estimated raw 31-stage RO:"):
                summary_line = line.replace("Estimated raw 31-stage RO:", "").strip()
                break

        if summary_line and corner_line:
            self.status_var.set(f"Corner: {corner_line} | {summary_line}")
        elif summary_line:
            self.status_var.set(f"RO: {summary_line}")
        else:
            self.status_var.set("RO: Timed out waiting for board response")


if __name__ == "__main__":
    root = tk.Tk()
    app = SystolicDrawClient(root)
    root.mainloop()
