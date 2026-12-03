import json
import sys
import time
from machine import PWM, Pin
from ttboard.demoboard import DemoBoard
from ttboard.mode import RPMode

# -----------------------------------------------------------------------------
# Constants & Pin Masks
# -----------------------------------------------------------------------------
# uio[0]=load_weight (in), uio[1]=col_select (in), uio[2]=bist_en (in),
# uio[3]=bist_done (out),  uio[4]=ro_en (in),      uio[5]=ro_out (out),
# uio[7:6]=ro_sel (in: 00=INV, 01=NOR2, 10=NAND2)
UIO_OE_PICO = 0b1101_0111
GOLDEN_BIST_SIG = 0xB827

# Post-P&R Typical (25C, 3.30V) RO baselines from SPEF + GF180MCU Liberty
# (FF -40C/3.60V: INV=216.82, NAND2=143.20, NOR2=120.90, Ratio=0.844)
# (SS 125C/3.00V: INV=66.82,  NAND2=42.54,  NOR2=34.24,  Ratio=0.805)
TT_INV_MHZ = 129.28
TT_NOR_NAND_RATIO = 0.820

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
# 2-Layer (64->32->10) INT4 MLP Inference on tt_um_systolic_array
# -----------------------------------------------------------------------------
def load_model(path="digit_model.json"):
    with open(path, "r") as f:
        return json.load(f)


def _run_layer_asic(tt, x_vec, layer):
    """Tiles a dense layer across tt_um_systolic_array using all 4 PEs."""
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

            r1 = run_2x2_matmul(tt, A, W_first)
            r2 = run_2x2_matmul(tt, A, W_second)
            acc0 += r1[0][0] + r2[1][0]
            acc1 += r1[0][1] + r2[1][1]

        out[c] = (acc0 - zp[c] * x_sum) * scale[c] + bias[c]
        out[c + 1] = (acc1 - zp[c + 1] * x_sum) * scale[c + 1] + bias[c + 1]

    return out


def classify_pixels(tt, model, pixels):
    """Runs 2-layer (64->32->10) INT4 MLP inference on tt_um_systolic_array."""
    init_chip(tt)
    z1 = _run_layer_asic(tt, pixels, model["layer1"])
    h_int = [min(8, max(0, int(round(v)))) for v in z1]
    scores = _run_layer_asic(tt, h_int, model["layer2"])

    pred = max(range(10), key=lambda i: scores[i])
    display_digit_on_7seg(tt, pred)
    return pred, [round(s, 2) for s in scores]


# -----------------------------------------------------------------------------
# On-Silicon Matrix Multiplication Smoke-Test Suite
# -----------------------------------------------------------------------------
def run_matmul_selftest(tt):
    """Runs the core cocotb matrix test cases on real silicon."""
    init_chip(tt)
    all_passed = True

    cases = [
        (
            "Basic 2x2 matmul",
            [[1, 2], [3, 4]],
            [[5, 6], [7, 8]],
            [[19, 22], [43, 50]],
        ),
        (
            "Max boundary (240)",
            [[8, 8], [8, 8]],
            [[15, 15], [15, 15]],
            [[240, 240], [240, 240]],
        ),
        (
            "Back-to-back zero flush",
            [[0, 0], [0, 0]],
            [[0, 0], [0, 0]],
            [[0, 0], [0, 0]],
        ),
    ]

    for name, A, W, expected in cases:
        got = run_2x2_matmul(tt, A, W)
        ok = (got == expected)
        all_passed = all_passed and ok
        print("{}: {} (got={})".format(name, "PASS" if ok else "FAIL", got))

    print("MATMUL SELFTEST:", "ALL PASS" if all_passed else "FAILED")
    return all_passed


# -----------------------------------------------------------------------------
# Logic BIST (Fmax Sweep)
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


# -----------------------------------------------------------------------------
# Hardware PWM Edge Counter for Ring Oscillator
# -----------------------------------------------------------------------------
def _count_edges_hw_pwm(gpio_num, window_ms):
    """Uses RP2040/RP2350 PWM slice in rising-edge counter mode on an odd GPIO (PWM_B)."""
    import machine

    is_rp2350 = "RP2350" in sys.implementation._machine
    pwm_base = 0x400A8000 if is_rp2350 else 0x40050000

    # Odd GPIO pins map to PWM channel B (required for edge-counting mode)
    if (gpio_num & 1) == 0:
        return None

    pwm_slice = (gpio_num >> 1) & 7
    slice_offset = pwm_base + (pwm_slice * 0x14)
    CSR = slice_offset + 0x00
    DIV = slice_offset + 0x04
    CTR = slice_offset + 0x08
    TOP = slice_offset + 0x10

    pin = Pin(gpio_num, Pin.IN)
    pwm_obj = PWM(pin)

    machine.mem32[CSR] = 0
    machine.mem32[TOP] = 0xFFFF
    machine.mem32[DIV] = 0x0010
    machine.mem32[CTR] = 0

    t0 = time.ticks_us()
    machine.mem32[CSR] = (3 << 4) | 1  # Enable rising-edge count on channel B
    time.sleep_ms(window_ms)
    machine.mem32[CSR] = 0             # Freeze counter immediately
    elapsed_us = time.ticks_diff(time.ticks_us(), t0)
    count = machine.mem32[CTR] & 0xFFFF

    pwm_obj.deinit()
    Pin(gpio_num, Pin.IN)
    return count, elapsed_us


def _measure_single_ro(tt, ro_sel, window_ms):
    """Measures one ring oscillator (ro_sel: 0=INV, 1=NOR2, 2=NAND2)."""
    # ro_en = uio_in[4], ro_sel = uio_in[7:6]
    tt.uio_in.value = ((ro_sel & 0x3) << 6) | 0b0001_0000
    time.sleep_ms(2)

    try:
        ro_gpio = tt.pins.uio5.raw_pin.id()
    except Exception:
        ro_gpio = 26

    hw_res = _count_edges_hw_pwm(ro_gpio, window_ms)

    if hw_res is not None:
        edges, elapsed_us = hw_res
        div_hz = (edges * 1_000_000.0) / elapsed_us
        method = "HW_PWM"
    else:
        edges = 0
        prev = (tt.uio_out.value >> 5) & 1
        t0 = time.ticks_us()
        while time.ticks_diff(time.ticks_us(), t0) < (window_ms * 1000):
            cur = (tt.uio_out.value >> 5) & 1
            if cur and not prev:
                edges += 1
            prev = cur
        elapsed_us = time.ticks_diff(time.ticks_us(), t0)
        div_hz = (edges * 1_000_000.0) / elapsed_us
        method = "POLL"

    tt.uio_in.value = 0b0000_0000
    raw_mhz = (div_hz * 65536.0) / 1_000_000.0
    return method, div_hz, raw_mhz


def _classify_corner(mhz_inv, nor_nand):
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

    return "{} [speed {:+.1f}%, skew {:+.1f}%]".format(
        corner, speed_rel * 100.0, skew_rel * 100.0
    )


def measure_ring_osc(tt, window_ms=1000):
    """Measures all three 31-stage ROs (INV, NAND2, NOR2) and prints corner classification."""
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
    print("Estimated process corner: {}".format(_classify_corner(mhz_inv, nor_nand)))
    print(
        "Estimated raw 31-stage RO: INV={:.2f} MHz | NAND2={:.2f} MHz | NOR2={:.2f} MHz | NOR2/NAND2={:.3f}".format(
            mhz_inv, mhz_nand, mhz_nor, nor_nand
        )
    )
    return mhz_inv, mhz_nand, mhz_nor, nor_nand


# -----------------------------------------------------------------------------
# Main Serial Loop (for draw_client.py + interactive bring-up commands)
# -----------------------------------------------------------------------------
def main():
    tt = DemoBoard()
    model = load_model("digit_model.json")
    init_chip(tt)
    print("READY (send 64 comma-separated pixels, or MATMUL / BIST / FMAX / RO)")

    while True:
        line = sys.stdin.readline()
        if not line:
            continue
        cmd = line.strip()
        if not cmd:
            continue

        if cmd == "MATMUL":
            run_matmul_selftest(tt)
        elif cmd == "BIST":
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