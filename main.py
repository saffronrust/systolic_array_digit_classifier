import json
import sys
from ttboard.demoboard import DemoBoard
from ttboard.mode import RPMode

# Active-high 7-segment bitmasks: bit 0=a, 1=b, 2=c, 3=d, 4=e, 5=f, 6=g, 7=dp
SEG7_DIGITS = [
    0b00111111,  # 0
    0b00000110,  # 1
    0b01011011,  # 2
    0b01001111,  # 3
    0b01100110,  # 4
    0b01101101,  # 5
    0b01111101,  # 6
    0b00000111,  # 7
    0b01111111,  # 8
    0b01101111,  # 9
]

# 1. Initialize demo board and load quantized weights
tt = DemoBoard.get()
tt.mode = RPMode.ASIC_RP_CONTROL

with open("digit_model.json") as f:
    model = json.load(f)

W = model["W_uint4"]
b = model["b_quant"]
Z_w = model["zero_point_w"]


def select_systolic_array():
    """Safely reset bidir pins, then enable tt_um_systolic_array."""
    tt.uio_oe_pico.value = 0
    tt.shuttle.tt_um_systolic_array.enable()
    tt.uio_oe_pico.value = 0b00000011  # Drive uio_in[1:0] (load_weight, col_select)


def show_digit_on_pcb(digit):
    """Switch to factory_test passthrough (ui_in=0) to drive uo_out from uio_in."""
    tt.uio_oe_pico.value = 0
    tt.shuttle.tt_um_factory_test.enable()
    tt.reset_project(False)
    tt.ui_in.value = 0                 # 0 = passthrough mode (uo_out = uio_in)
    tt.uio_oe_pico.value = 0xFF        # Drive all 8 uio pins from RP2040/RP2350
    tt.uio_in.value = SEG7_DIGITS[digit]


def run_2x2_tile(A_tile, W_tile):
    """Executes one 2x2 matrix multiply on the physical systolic array."""
    tt.reset_project(True)
    tt.clock_project_once()
    tt.reset_project(False)

    # Phase 1: Load Weights (uio_in[0] = 1)
    tt.uio_in.value = 0b01
    tt.ui_in.value = (W_tile[1][1] << 4) | W_tile[0][1]  # Tick 1: Right col
    tt.clock_project_once()
    tt.ui_in.value = (W_tile[1][0] << 4) | W_tile[0][0]  # Tick 2: Left col
    tt.clock_project_once()

    # Phase 2: Stream Skewed Inputs (uio_in[0] = 0, col_select = 0)
    tt.uio_in.value = 0b00
    tt.ui_in.value = A_tile[0][0]                        # Tick 3
    tt.clock_project_once()

    tt.ui_in.value = (A_tile[0][1] << 4) | A_tile[1][0]  # Tick 4 -> c00
    tt.clock_project_once()
    c00 = tt.uo_out.value

    tt.ui_in.value = A_tile[1][1] << 4                   # Tick 5 -> c01 on Col 1
    tt.clock_project_once()
    tt.uio_in.value = 0b10                               # col_select = 1
    c01 = tt.uo_out.value

    return c00, c01


# 2. Main serial loop: receive 64 comma-separated pixel values, classify, display
select_systolic_array()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    pixels = [int(x) for x in line.split(",")]
    if len(pixels) != 64:
        continue

    select_systolic_array()

    accum = [0] * 10
    for k in range(0, 64, 2):
        A_tile = [[pixels[k], pixels[k + 1]], [0, 0]]
        for col in range(0, 10, 2):
            W_tile = [
                [W[k][col], W[k][col + 1]],
                [W[k + 1][col], W[k + 1][col + 1]],
            ]
            c00, c01 = run_2x2_tile(A_tile, W_tile)
            accum[col] += c00
            accum[col + 1] += c01

    row_sum = sum(pixels)
    scores = [accum[c] - (Z_w * row_sum) + b[c] for c in range(10)]
    predicted = scores.index(max(scores))

    show_digit_on_pcb(predicted)
    print(predicted)