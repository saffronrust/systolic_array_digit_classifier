# 8×8 Handwritten Digit Classifier (Tiny Tapeout Host Software)

Host software, quantized model training, and RP2040/RP2350 MicroPython firmware for running a **2-layer (`64 → 32 → 10`) INT4 handwritten digit classifier** and **on-chip Design-for-Test (DFT) characterization** on my custom **2×2 INT4 weight-stationary systolic array ASIC** (`tt_um_systolic_array`), taped out on the **Tiny Tapeout GF 26f** shuttle (GlobalFoundries 180 nm).

* **Hardware ASIC Repository:** [saffronrust/2x2_systolic_array](https://github.com/saffronrust/2x2_systolic_array)

## Overview

This repository provides the end-to-end software stack to train, quantize, and run live handwritten digit inference on the physical chip—or locally via a bit-exact software simulator before silicon arrives:

1. **Train & Quantize (`train_mlp_qat.py`):** Trains a quantization-aware 2-layer (`64 → 32 → 10`) INT4 MLP on 8×8 MNIST digits, scales activations to `0..8`, quantizes weights to unsigned 4-bit integers (`0..15`) with per-channel affine zero-point/scale parameters, and exports `digit_model.json`.
2. **Interactive Desktop Client (`draw_client.py`):** A cross-platform **PyQt6** dark-theme desktop app (Windows & Linux) split into two tabs:
   * **Digit Classifier:** Interactive 8×8 drawing canvas, predicted digit display, and real-time 0–9 class score bars.
   * **Bring-Up & Characterization:** Live **2D process-corner scatter plot** (TT/FF/SS/FS/SF regions), **FMAX pass/fail bar chart**, bring-up buttons (`MATMUL`, `BIST`, `FMAX`, `RO`), and serial console.
   * Automatically launches in **Simulation Mode** when no board is connected, with a live USB serial port selector in the header.
3. **Demo Board Firmware (`main.py`):** MicroPython firmware for the Tiny Tapeout demo board's RP2040/RP2350 microcontroller. Tiles both MLP layers across all 4 PEs of `tt_um_systolic_array`, applies dequantization/ReLU/requantization, displays the predicted digit (`0`–`9`) on the PCB's 7-segment LED, and handles serial DFT commands (`MATMUL`, `BIST`, `FMAX`, `RO`).

## How the Math Maps to the 2×2 Chip

Because the ASIC implements unsigned 4-bit multiplication with an 8-bit accumulator (maximum value `255`), activations and weights are bounded so every 2×2 tile stays overflow-free:

* **Input Pixels & Hidden Activations (`A`):** Scaled / requantized to `0..8`
* **Weights (`W`):** Quantized to unsigned INT4 (`0..15`)
* **Max 2×2 MAC Output:** `2 × (8 × 15) = 240` (fits cleanly in 8 bits without overflow)
* **Per-Channel Dequantization (MCU / Host):**
  `out[c] = (acc[c] - zp[c] * sum(x)) * scale[c] + bias[c]`
* **Hidden Layer (`layer1` → `layer2`):** `layer1` outputs pass through `ReLU` and clamp-round to `0..8` before tiling through `layer2` on the same 2×2 array.

## Repository Structure

| File | Description |
| :--- | :--- |
| `train_mlp_qat.py` | Trains the active 2-layer (`64 → 32 → 10`) QAT INT4 MLP on 8×8 MNIST and exports `digit_model.json`. |
| `digit_model.json` | Exported 2-layer INT4 model (`layer1` and `layer2`: `W_uint4`, `zp`, `scale`, `bias`) shared by `draw_client.py` and `main.py`. |
| `draw_client.py` | Cross-platform **PyQt6** GUI with an 8×8 drawing canvas, 0–9 score bars, live serial port selector, bit-exact software simulator, and bring-up console. |
| `main.py` | MicroPython firmware for the Tiny Tapeout demo board (RP2040/RP2350) implementing 2-layer tiled inference, 7-segment output, LBIST, FMAX sweep, and 3× RO corner classification. |

## Setup & Usage

### 1. Train the Quantized Model (Optional)

`digit_model.json` is already included in the repository. To retrain the 2-layer INT4 MLP from scratch:

```bash
pip install torch torchvision numpy
python train_mlp_qat.py
```

### 2. Host GUI Setup (`draw_client.py`)

Without a connected board, `draw_client.py` launches directly in **Simulation Mode** using a bit-exact software mirror of `tt_um_systolic_array`.

#### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install PyQt6 pyserial
python draw_client.py
```

#### Linux (Ubuntu / Debian / Zorin OS)

```bash
sudo apt install -y libxcb-cursor0
python3 -m venv .venv
source .venv/bin/activate
pip install PyQt6 pyserial
python3 draw_client.py
```

> **Note:** On Linux, if opening `/dev/ttyACM0` raises a permission error, add your user to the `dialout` group (`sudo usermod -aG dialout $USER`) and log out and back in.

### 3. Deploy to the Tiny Tapeout GF 26f Demo Board

1. Copy `main.py` and `digit_model.json` onto the RP2040/RP2350 demo board via Thonny or [`mpremote`](https://docs.micropython.org/en/latest/reference/mpremote.html):
   ```bash
   mpremote fs cp main.py :main.py
   mpremote fs cp digit_model.json :digit_model.json
   mpremote reset
   ```
2. Plug the demo board into your PC over USB and launch `draw_client.py`.
3. Click **Refresh** next to the serial port dropdown (RP2040/RP2350 boards with VID `0x2E8A` are automatically prioritized at the top—`COMx` on Windows, `/dev/ttyACMx` on Linux) and click **Connect**.

### 4. Using the App

- Use the **Digit Classifier** tab (left-click to draw, right-click to erase) for live ASIC inference.

- Switch to the **Bring-Up & Characterization** tab to run DFT commands and plot live FMAX and process-corner results.

## Silicon Bring-Up Commands

All four bring-up routines can be triggered from the **Bring-Up & Characterization** tab in `draw_client.py` or sent manually over USB serial (`115200` baud):

| Command | What It Does | Expected Result |
| :--- | :--- | :--- |
| `MATMUL` | Runs three 6-cycle matrix test cases (`[[1,2],[3,4]] × [[5,6],[7,8]]`, max boundary `240`, and zero-flush) on real silicon. | `MATMUL SELFTEST: ALL PASS` |
| `BIST` | Asserts `bist_en = 1` at 1 MHz for 1,024 LFSR cycles (`0xACE1` seed, `0xB400` polynomial) and reads the 16-bit MISR signature (`0x27` low byte, `0xB8` high byte). | `BIST: PASS 0xb827` |
| `FMAX` | Sweeps the project clock across `1, 5, 10, 15, 20, 25, 30, 40, 50 MHz` running LBIST at each step to locate the silicon timing ceiling. | Updates the **FMAX Pass/Fail Chart** and prints `Max passing frequency: <N> MHz` |
| `RO` | Enables `ro_en = 1` and sweeps `ro_sel` (`uio[7:6]`) across `INV` (`00`), `NAND2` (`10`), and `NOR2` (`01`), counting `uio[5]` rising edges over 1.0 s via the RP2040/RP2350 hardware PWM counter (`× 65,536`) to classify the die into **FF / TT / SS / FS / SF**. | Plots the die on the **2D Process-Corner Map** and prints divided Hz, raw MHz, `NOR2/NAND2` ratio, and estimated corner |

### Post-P&R Ring Oscillator Baselines (`gf180mcu_fd_sc_mcu7t5v0`)

Extracted from post-route SPEF net capacitances (`INV = 0.75 fF`, `NAND2 = 0.77 fF`, `NOR2 = 0.67 fF`) and 2D Liberty slew/load lookup, embedded in `main.py` and `draw_client.py` for corner classification:

| Corner | `INV` (`clkinv_1`) | `NAND2` (`nand2_1`) | `NOR2` (`nor2_1`) | `NOR2 / NAND2` | Divided `uio[5]` (`INV ÷ 65536`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TT** (`25 °C, 3.30 V`) | **129.28 MHz** | **83.83 MHz** | **68.72 MHz** | **0.820** | **1,973 Hz** |
| **FF** (`-40 °C, 3.60 V`) | **216.82 MHz** | **143.20 MHz** | **120.90 MHz** | **0.844** | **3,308 Hz** |
| **SS** (`125 °C, 3.00 V`) | **66.82 MHz** | **42.54 MHz** | **34.24 MHz** | **0.805** | **1,020 Hz** |

### Onboard 7-Segment Display Behavior

* **During inference:** The 7-segment display briefly flickers as `tt_um_systolic_array` streams 8-bit partial sums onto `uo_out[7:0]`.
* **After inference:** `main.py` switches the shuttle to `tt_um_factory_test` (Project 0) and drives the predicted digit's common-cathode bitmask onto `ui_in` (`uio_in = 0x00`), latching the predicted digit (`0`–`9`) on the PCB display until the next image is submitted.