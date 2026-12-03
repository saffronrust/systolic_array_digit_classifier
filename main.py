import json
import sys
import time
import select
from machine import Pin
from ttboard.demoboard import DemoBoard
from ttboard.mode import RPMode

# ==============================================================================
# Design Constants & Post-P&R Calibrated Baselines (GF180MCU 7T 5V/3.3V)
# ==============================================================================
GOLDEN_BIST_SIG   = 0xB827  # 1,024-cycle Logic BIST MISR golden signature
TT_INV_MHZ        = 129.28  # Post-P&R TT (25C, 3.30V) 31-stage clkinv_1 frequency
TT_NOR_NAND_RATIO = 0.820   # Post-P&R TT f_NOR2 / f_NAND2 skew baseline

# Bidirectional Pin Map (uio[7:0]):
#   [0] load_w   (input)
#   [1] start    (input)
#   [2] bist_en  (input)
#   [3] bist_done(output)
#   [4] ro_en    (input)
#   [5] ro_out   (output - 31-stage RO divided by 65,536)
#   [7:6] ro_sel (input: 00=INV, 01=NOR2, 10=NAND2, 11=OFF)
UIO_OE_PICO = 0b11010111    # RP2040/RP2350 drives uio[7:6, 4, 2:0]; reads uio[5, 3]

# ==============================================================================
# Hardware Control Helpers
# ==============================================================================
def init_board():
    tt = DemoBoard.get()
    tt.mode = RPMode.ASIC_RP_CONTROL
    tt.shuttle.tt_um_systolic_array.enable()
    tt.uio_oe_pico.value = UIO_OE_PICO
    tt.uio_in.value = 0x00
    tt.ui_in.value = 0x00
    tt.reset_project(True)
    time.sleep_ms(2)
    tt.reset_project(False)
    return tt


def pulse_clock(tt, cycles=1):
    for _ in range(cycles):
        tt.clock_project_once()


def run_bist(tt):
    """Runs the 1,024-cycle on-chip Logic BIST and compares against 0xB827."""
    tt.mode = RPMode.ASIC_RP_CONTROL
    tt.shuttle.tt_um_systolic_array.enable()
    tt.uio_oe_pico.value = UIO_OE_PICO

    # Reset cleanly with bist_en=0
    tt.uio_in.value = 0x00
    tt.ui_in.value = 0x00
    tt.reset_project(True)
    pulse_clock(tt, 2)
    tt.reset_project(False)

    # Assert bist_en (uio[2] = 1) and clock through 1,024 patterns + margin
    tt.uio_in.value = (1 << 2)
    done = False
    for _ in range(1100):
        pulse_clock(tt, 1)
        if (tt.uio_out.value >> 3) & 0x1:
            done = True
            break

    sig_lo = tt.uo_out.value & 0xFF
    pulse_clock(tt, 1)
    sig_hi = tt.uo_out.value & 0xFF
    sig = (sig_hi << 8) | sig_lo

    # Return to functional mode
    tt.uio_in.value = 0x00
    passed = done and (sig == GOLDEN_BIST_SIG)
    print(
        "BIST: {} | done={} | sig=0x{:04X} (expected 0x{:04X})".format(
            "PASS" if passed else "FAIL", int(done), sig, GOLDEN_BIST_SIG
        )
    )
    return passed, sig


def _measure_single_ro(tt, ro_sel_bits, window_ms=1000):
    """Measures divided RO frequency on uio[5] over `window_ms` milliseconds."""
    # Set ro_en = 1 (bit 4) and ro_sel = ro_sel_bits (bits 7:6)
    tt.uio_in.value = (1 << 4) | ((ro_sel_bits & 0x3) << 6)
    time.sleep_ms(5)

    ro_pin = tt.uio_out[5]
    edges = 0
    last = ro_pin.value
    t_start = time.ticks_ms()

    while time.ticks_diff(time.ticks_ms(), t_start) < window_ms:
        cur = ro_pin.value
        if cur != last:
            if cur == 1:
                edges += 1
            last = cur

    elapsed_s = time.ticks_diff(time.ticks_ms(), t_start) / 1000.0
    tt.uio_in.value = 0x00

    if elapsed_s <= 0 or edges == 0:
        return "FAIL", 0.0, 0.0

    div_hz = edges / elapsed_s
    raw_mhz = (div_hz * 65536.0) / 1e6
    return "OK", div_hz, raw_mhz


def _classify_corner(mhz_inv, nor_nand):
    """Classifies silicon die into FF, TT, SS, FS, or SF from TT baselines."""
    if mhz_inv <= 0 or nor_nand <= 0:
        return "UNKNOWN (no toggle)"

    speed_rel = (mhz_inv - TT_INV_MHZ) / TT_INV_MHZ
    skew_rel  = (nor_nand - TT_NOR_NAND_RATIO) / TT_NOR_NAND_RATIO

    # +/-12% window around calibrated TT baselines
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

    return "{} [speed {:+.1f}%, skew {:+.1f}%]".format(
        corner, speed_rel * 100.0, skew_rel * 100.0
    )


def measure_ring_osc(tt, window_ms=1000):
    """Measures all three 31-stage ROs (INV, NAND2, NOR2) and prints process corner."""
    tt.mode = RPMode.ASIC_RP_CONTROL
    tt.shuttle.tt_um_systolic_array.enable()
    tt.uio_oe_pico.value = UIO_OE_PICO
    tt.clock_project_stop()

    m_inv, div_inv, mhz_inv = _measure_single_ro(tt, 0b00, window_ms)
    print("[{}] INV   RO divided: {:.1f} Hz | {:.2f} MHz".format(m_inv, div_inv, mhz_inv))

    m_nand, div_nand, mhz_nand = _measure_single_ro(tt, 0b10, window_ms)
    print("[{}] NAND2 RO divided: {:.1f} Hz | {:.2f} MHz".format(m_nand, div_nand, mhz_nand))

    m_nor, div_nor, mhz_nor = _measure_single_ro(tt, 0b01, window_ms)
    print("[{}] NOR2  RO divided: {:.1f} Hz | {:.2f} MHz".format(m_nor, div_nor, mhz_nor))

    nor_nand = (mhz_nor / mhz_nand) if mhz_nand > 0 else 0.0
    corner_str = _classify_corner(mhz_inv, nor_nand)

    # Printed before the summary line so draw_client.py captures both
    print("Estimated process corner: {}".format(corner_str))
    print(
        "Estimated raw 31-stage RO: INV={:.2f} MHz | NAND2={:.2f} MHz | NOR2={:.2f} MHz | NOR2/NAND2={:.3f}".format(
            mhz_inv, mhz_nand, mhz_nor, nor_nand
        )
    )
    return mhz_inv, mhz_nand, mhz_nor, nor_nand


# ==============================================================================
# 2x2 INT4 Systolic Array Matrix Multiply & Digit Inference
# ==============================================================================
def _pack_nibbles(hi_val, lo_val):
    return ((hi_val & 0xF) << 4) | (lo_val & 0xF)


def _to_int8(byte_val):
    return byte_val - 256 if (byte_val & 0x80) else byte_val


def systolic_matmul_2x2(tt, a_tile, b_tile):
    """
    Computes 2x2 INT4 matmul C = A * B on the hardware systolic array.
    a_tile: 2x2 list [[a00, a01], [a10, a11]] (INT4: -8..7)
    b_tile: 2x2 list [[b00, b01], [b10, b11]] (INT4: -8..7)
    """
    # Load weight stationary B tile (row 1 first, then row 0)
    tt.uio_in.value = (1 << 0)  # load_w = 1
    tt.ui_in.value = _pack_nibbles(b_tile[1][1], b_tile[1][0])
    pulse_clock(tt, 1)
    tt.ui_in.value = _pack_nibbles(b_tile[0][1], b_tile[0][0])
    pulse_clock(tt, 1)

    # Stream skewed activations A with start = 1 (uio[1] = 1)
    tt.uio_in.value = (1 << 1)
    # Cycle 0: a00, 0
    tt.ui_in.value = _pack_nibbles(0, a_tile[0][0])
    pulse_clock(tt, 1)
    # Cycle 1: a01, a10
    tt.ui_in.value = _pack_nibbles(a_tile[1][0], a_tile[0][1])
    pulse_clock(tt, 1)
    # Cycle 2: 0, a11
    tt.ui_in.value = _pack_nibbles(a_tile[1][1], 0)
    pulse_clock(tt, 1)

    # Drain pipeline and read accumulators
    tt.ui_in.value = 0x00
    pulse_clock(tt, 3)

    c00 = _to_int8(tt.uo_out.value & 0xFF)
    pulse_clock(tt, 1)
    c01 = _to_int8(tt.uo_out.value & 0xFF)
    pulse_clock(tt, 1)
    c10 = _to_int8(tt.uo_out.value & 0xFF)
    pulse_clock(tt, 1)
    c11 = _to_int8(tt.uo_out.value & 0xFF)

    tt.uio_in.value = 0x00
    return [[c00, c01], [c10, c11]]


def load_model(path="digit_model.json"):
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception as e:
        print("WARN: Could not load {}: {}".format(path, e))
        return None


def predict_digit(tt, pixels_64, model):
    """Tiles 1x64 * 64x10 INT4 matmul onto the 2x2 hardware systolic array."""
    if model is None:
        return -1, [0] * 10

    weights = model["weights"]  # 64 x 10 INT4 matrix
    bias = model.get("bias", [0] * 10)
    scores = list(bias)

    # Pad 1x64 input vector to 2x64 (second row zeros) and 64x10 weights to 64x10
    for col in range(0, 10, 2):
        acc0, acc1 = 0, 0
        for k in range(0, 64, 2):
            a_tile = [
                [pixels_64[k], pixels_64[k + 1]],
                [0, 0],
            ]
            b_tile = [
                [weights[k][col], weights[k][col + 1]],
                [weights[k + 1][col], weights[k + 1][col + 1]],
            ]
            c_tile = systolic_matmul_2x2(tt, a_tile, b_tile)
            acc0 += c_tile[0][0]
            acc1 += c_tile[0][1]
        scores[col] += acc0
        scores[col + 1] += acc1

    best_digit = 0
    for d in range(1, 10):
        if scores[d] > scores[best_digit]:
            best_digit = d
    return best_digit, scores


# ==============================================================================
# Serial Command Loop for Host GUI (draw_client.py)
# ==============================================================================
def main():
    tt = init_board()
    model = load_model("digit_model.json")
    print("READY: tt_um_systolic_array initialized")

    poll = select.poll()
    poll.register(sys.stdin, select.POLLIN)

    while True:
        if not poll.poll(50):
            continue
        line = sys.stdin.readline()
        if not line:
            continue
        cmd = line.strip()
        if not cmd:
            continue

        if cmd == "BIST":
            run_bist(tt)
        elif cmd == "RO":
            measure_ring_osc(tt, window_ms=1000)
        elif cmd.startswith("IMG "):
            parts = cmd[4:].split()
            if len(parts) != 64:
                print("ERR: Expected 64 pixel values, got {}".format(len(parts)))
                continue
            pixels = [max(-8, min(7, int(v))) for v in parts]
            digit, scores = predict_digit(tt, pixels, model)
            print("PRED: {} | SCORES: {}".format(digit, " ".join(str(s) for s in scores)))
        else:
            print("ERR: Unknown command '{}'".format(cmd))


if __name__ == "__main__":
    main()
