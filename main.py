import json
import sys
import time
from ttboard.demoboard import DemoBoard
from ttboard.mode import RPMode

# -----------------------------------------------------------------------------
# Constants & Pin Masks
# -----------------------------------------------------------------------------
# uio[0]=load_weight (in), uio[1]=col_select (in), uio[2]=bist_en (in),
# uio[3]=bist_done (out),  uio[4]=ro_en (in),      uio[5]=ro_out (out)
UIO_OE_PICO = 0b0001_0111
GOLDEN_BIST_SIG = 0xB827

# Common-cathode 7-segment bitmasks (gfedcba) for digits 0-9
SEG7_DIGITS = (
    0x3F,  # 0
    0x06,  # 1
    0x5B,  # 2
    0x4F,  # 3
    0x66,  # 4
    0x6D,  # 5
    0x7D,  # 6
    0x07,  # 7
    0x7F,  # 8
    0x6F,  # 9
)


# -----------------------------------------------------------------------------
# Hardware Initialization & Helpers
# -----------------------------------------------------------------------------
def init_chip(tt):
    """Selects tt_um_systolic_array, configures bidirectional pins, and resets."""
    tt.mode = RPMode.ASIC_RP_CONTROL
    tt.shuttle.tt_um_systolic_array.enable()
    tt.uio_oe_pico.value = UIO_OE_PICO
    tt.clock_project_stop()

    tt.ui_in.value = 0
    tt.uio_in.value = 0
    tt.reset_project(True)
    for _ in range(3):
        tt.clock_project_once()
    tt.reset_project(False)
    tt.clock_project_once()


def display_digit_on_7seg(tt, digit):
    """Bodge: switches to tt_um_factory_test (Project 0) to drive the PCB 7-seg."""
    if 0 <= digit <= 9:
        tt.shuttle.tt_um_factory_test.enable()
        tt.ui_in.value = SEG7_DIGITS[digit]
        tt.uio_in.value = 0x00


def run_2x2_matmul(tt, A, W):
    """Executes one 6-cycle 2x2 INT4 matmul on tt_um_systolic_array."""
    # Phase 1: Load weights (load_weight = 1, bist_en = 0, ro_en = 0)
    tt.uio_in.value = 0b0000_0001
    tt.ui_in.value = ((W[1][1] & 0xF) << 4) | (W[0][1] & 0xF)  # Tick 1: Right col
    tt.clock_project_once()
    tt.ui_in.value = ((W[1][0] & 0xF) << 4) | (W[0][0] & 0xF)  # Tick 2: Left col
    tt.clock_project_once()

    # Phase 2: Stream skewed activations (load_weight = 0, col_select = 0)
    tt.uio_in.value = 0b0000_0000
    tt.ui_in.value = A[0][0] & 0xF                              # Tick 3
    tt.clock_project_once()

    tt.ui_in.value = ((A[0][1] & 0xF) << 4) | (A[1][0] & 0xF)  # Tick 4 -> c00
    tt.clock_project_once()
    c00 = tt.uo_out.value

    tt.ui_in.value = (A[1][1] & 0xF) << 4                       # Tick 5 -> c10, c01
    tt.clock_project_once()
    c10 = tt.uo_out.value
    tt.uio_in.value = 0b0000_0010                               # col_select = 1
    c01 = tt.uo_out.value

    tt.ui_in.value = 0                                          # Tick 6 -> c11
    tt.clock_project_once()
    c11 = tt.uo_out.value

    tt.uio_in.value = 0b0000_0000
    return [[c00, c01], [c10, c11]]


# -----------------------------------------------------------------------------
# 8x8 Handwritten Digit Classifier
# -----------------------------------------------------------------------------
def load_model(path="digit_model.json"):
    with open(path, "r") as f:
        return json.load(f)


def classify_pixels(tt, model, pixels):
    """Tiles 64 pixels (0..8) through the 2x2 ASIC and returns (pred, scores)."""
    weights = model["weights_q"]      # Shape: [10][64], unsigned 0..15
    biases = model["biases_q"]        # Shape: [10], signed ints
    zp_w = model["zero_point_w"]

    init_chip(tt)
    pixel_sum = sum(pixels)
    scores = [0] * 10

    # Process 2 output classes per pass (5 passes x 32 tiles)
    for c in range(0, 10, 2):
        acc0 = 0
        acc1 = 0
        w_c0 = weights[c]
        w_c1 = weights[c + 1]

        for k in range(0, 64, 2):
            A = [[pixels[k], pixels[k + 1]], [0, 0]]
            W = [
                [w_c0[k],     w_c1[k]],
                [w_c0[k + 1], w_c1[k + 1]],
            ]
            res = run_2x2_matmul(tt, A, W)
            acc0 += res[0][0]
            acc1 += res[0][1]

        scores[c]     = acc0 - (zp_w * pixel_sum) + biases[c]
        scores[c + 1] = acc1 - (zp_w * pixel_sum) + biases[c + 1]

    pred = max(range(10), key=lambda i: scores[i])
    display_digit_on_7seg(tt, pred)
    return pred, scores


# -----------------------------------------------------------------------------
# Silicon Bring-Up: Logic BIST (Fmax) & Ring Oscillator
# -----------------------------------------------------------------------------
def run_lbist(tt, freq_hz=1_000_000):
    """Runs 1,024-cycle LBIST at freq_hz and returns (passed, signature)."""
    tt.mode = RPMode.ASIC_RP_CONTROL
    tt.shuttle.tt_um_systolic_array.enable()
    tt.uio_oe_pico.value = UIO_OE_PICO
    tt.clock_project_PWM(freq_hz)

    # Clear BIST (bist_en = 0) and pulse reset
    tt.uio_in.value = 0b0000_0000
    tt.reset_project(True)
    time.sleep_ms(1)
    tt.reset_project(False)

    # Start LBIST (bist_en = 1, col_select = 0)
    tt.uio_in.value = 0b0000_0100

    # Wait for bist_done (uio_out[3] == 1) with 100 ms timeout
    t0 = time.ticks_ms()
    while not ((tt.uio_out.value >> 3) & 1):
        if time.ticks_diff(time.ticks_ms(), t0) > 100:
            tt.uio_in.value = 0
            tt.clock_project_stop()
            return False, None

    # Read low byte (0x27) then high byte (0xB8)
    sig_lo = tt.uo_out.value
    tt.uio_in.value = 0b0000_0110  # bist_en = 1, col_select = 1
    sig_hi = tt.uo_out.value

    tt.uio_in.value = 0b0000_0000
    tt.clock_project_stop()

    sig = (sig_hi << 8) | sig_lo
    return (sig == GOLDEN_BIST_SIG), sig


def sweep_fmax(tt, freqs_mhz=(1, 5, 10, 15, 20, 25, 30, 40, 50)):
    """Sweeps clock frequencies to find the highest passing Fmax."""
    max_pass = 0
    for f in freqs_mhz:
        passed, sig = run_lbist(tt, f * 1_000_000)
        sig_str = "0x{:04X}".format(sig) if sig is not None else "TIMEOUT"
        status = "PASS" if passed else "FAIL"
        print("{:>3} MHz -> {} [{}]".format(f, sig_str, status))
        if passed:
            max_pass = f
    print("Max passing frequency: {} MHz".format(max_pass))
    return max_pass


def measure_ring_osc(tt, window_ms=1000):
    """Counts rising edges on ro_out (uio[5]) over window_ms and estimates raw RO MHz."""
    tt.mode = RPMode.ASIC_RP_CONTROL
    tt.shuttle.tt_um_systolic_array.enable()
    tt.uio_oe_pico.value = UIO_OE_PICO
    tt.clock_project_stop()

    # Enable ring oscillator (ro_en = 1 on uio_in[4])
    tt.uio_in.value = 0b0001_0000

    edges = 0
    prev = (tt.uio_out.value >> 5) & 1
    t0 = time.ticks_ms()
    while time.ticks_diff(time.ticks_ms(), t0) < window_ms:
        cur = (tt.uio_out.value >> 5) & 1
        if cur and not prev:
            edges += 1
        prev = cur

    # Turn ring oscillator back off
    tt.uio_in.value = 0b0000_0000

    div_hz = edges * (1000.0 / window_ms)
    raw_mhz = (div_hz * 65536.0) / 1_000_000.0
    print("RO divided: {:.1f} Hz | Estimated raw 31-stage RO: {:.2f} MHz".format(div_hz, raw_mhz))
    return raw_mhz


# -----------------------------------------------------------------------------
# Main Serial Loop (for draw_client.py + interactive bring-up commands)
# -----------------------------------------------------------------------------
def main():
    tt = DemoBoard()
    model = load_model("digit_model.json")
    init_chip(tt)
    print("READY (send 64 comma-separated pixels, or BIST / FMAX / RO)")

    while True:
        line = sys.stdin.readline()
        if not line:
            continue
        cmd = line.strip()
        if not cmd:
            continue

        if cmd == "BIST":
            passed, sig = run_lbist(tt, 1_000_000)
            print("BIST:", "PASS" if passed else "FAIL", hex(sig) if sig is not None else "TIMEOUT")
        elif cmd == "FMAX":
            sweep_fmax(tt)
        elif cmd == "RO":
            measure_ring_osc(tt)
        else:
            try:
                pixels = [int(x) for x in cmd.split(",")]
                if len(pixels) != 64:
                    print("ERR: expected 64 pixels")
                    continue
                pred, scores = classify_pixels(tt, model, pixels)
                print("PRED:{}:{}".format(pred, ",".join(str(s) for s in scores)))
            except Exception as e:
                print("ERR:", e)


if __name__ == "__main__":
    main()