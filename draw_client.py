import json
import tkinter as tk

# Set to None for local software simulation, or your board's port (e.g. "/dev/ttyACM0" / "COM3")
SERIAL_PORT = None
BAUD_RATE = 115200

with open("digit_model.json") as f:
    MODEL = json.load(f)

ser = None
if SERIAL_PORT:
    import serial
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=3)


def simulate_2x2_tile(A_tile, W_tile):
    """Bit-exact software mirror of the 2x2 INT4 systolic array."""
    return [
        [
            A_tile[0][0] * W_tile[0][0] + A_tile[0][1] * W_tile[1][0],
            A_tile[0][0] * W_tile[0][1] + A_tile[0][1] * W_tile[1][1],
        ],
        [
            A_tile[1][0] * W_tile[0][0] + A_tile[1][1] * W_tile[1][0],
            A_tile[1][0] * W_tile[0][1] + A_tile[1][1] * W_tile[1][1],
        ],
    ]


def classify_local(pixels):
    """Tiles the 64-pixel image into 2x2 chunks and runs the systolic math."""
    W = MODEL["W_uint4"]
    b = MODEL["b_quant"]
    Z_w = MODEL["zero_point_w"]

    accum = [0] * 10
    for k in range(0, 64, 2):
        A_tile = [[pixels[k], pixels[k + 1]], [0, 0]]
        for col in range(0, 10, 2):
            W_tile = [
                [W[k][col], W[k][col + 1]],
                [W[k + 1][col], W[k + 1][col + 1]],
            ]
            C_tile = simulate_2x2_tile(A_tile, W_tile)
            accum[col] += C_tile[0][0]
            accum[col + 1] += C_tile[0][1]

    row_sum = sum(pixels)
    scores = [accum[c] - (Z_w * row_sum) + b[c] for c in range(10)]
    return scores.index(max(scores))


def classify_hardware(pixels):
    """Sends 64 comma-separated pixels over USB serial to the Tiny Tapeout board."""
    line = ",".join(str(p) for p in pixels) + "\n"
    ser.write(line.encode("utf-8"))
    reply = ser.readline().decode("utf-8").strip()
    return int(reply) if reply.isdigit() else "?"


class DigitApp:
    def __init__(self, root):
        self.root = root
        self.root.title("8x8 Systolic Array Digit Classifier")
        self.pixels = [0] * 64
        self.cell_size = 40

        self.canvas = tk.Canvas(
            root, width=8 * self.cell_size, height=8 * self.cell_size, bg="black"
        )
        self.canvas.pack(padx=10, pady=10)
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<Button-1>", self.paint)

        self.rects = []
        for r in range(8):
            for c in range(8):
                x0, y0 = c * self.cell_size, r * self.cell_size
                rect = self.canvas.create_rectangle(
                    x0, y0, x0 + self.cell_size, y0 + self.cell_size,
                    fill="#000000", outline="#222222"
                )
                self.rects.append(rect)

        self.result_label = tk.Label(root, text="Draw a digit (0-9)", font=("Arial", 16))
        self.result_label.pack(pady=5)

        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=5)
        tk.Button(btn_frame, text="Classify", command=self.predict, width=10).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Clear", command=self.clear, width=10).pack(side=tk.LEFT, padx=5)

    def paint(self, event):
        c, r = event.x // self.cell_size, event.y // self.cell_size
        if 0 <= r < 8 and 0 <= c < 8:
            # Soft brush: center pixel = 8, direct neighbors >= 3 (clamped to 8)
            for dr, dc, val in [(0, 0, 8), (-1, 0, 3), (1, 0, 3), (0, -1, 3), (0, 1, 3)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < 8 and 0 <= nc < 8:
                    idx = nr * 8 + nc
                    self.pixels[idx] = min(8, max(self.pixels[idx], val))
                    shade = int((self.pixels[idx] / 8) * 255)
                    self.canvas.itemconfig(self.rects[idx], fill=f"#{shade:02x}{shade:02x}{shade:02x}")

    def predict(self):
        digit = classify_hardware(self.pixels) if ser else classify_local(self.pixels)
        mode = "Chip" if ser else "Sim"
        self.result_label.config(text=f"[{mode}] Predicted: {digit}")

    def clear(self):
        self.pixels = [0] * 64
        for rect in self.rects:
            self.canvas.itemconfig(rect, fill="#000000")
        self.result_label.config(text="Draw a digit (0-9)")


if __name__ == "__main__":
    root = tk.Tk()
    DigitApp(root)
    root.mainloop()