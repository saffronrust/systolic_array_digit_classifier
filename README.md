# 8×8 Handwritten Digit Classifier (Tiny Tapeout Host Software)

Host software, quantized model training, and RP2040/RP2350 MicroPython firmware for running an **8×8 handwritten digit classifier** and **on-chip Design-for-Test (DFT) characterization** on my custom **2×2 INT4 weight-stationary systolic array ASIC** (`tt_um_systolic_array`), taped out on the **Tiny Tapeout GF 26f** shuttle (GlobalFoundries 180 nm).

* **Hardware ASIC Repository:** [saffronrust/2x2_systolic_array](https://github.com/saffronrust/2x2_systolic_array)

## Overview

This repository provides the end-to-end software stack to train, quantize, and run live handwritten digit inference on the physical chip (or locally via a bit-exact software simulator before the silicon arrives):

1. **Train & Quantize (`train_quantize.py`):** Trains a linear classifier on `scikit-learn`'s 8×8 handwritten digits dataset, scales pixels to `0..8`, quantizes weights to unsigned 4-bit integers (`0..15`) with an affine zero-point offset, and exports `digit_model.json`.
2. **Interactive Drawing Client (`draw_client.py`):** A `tkinter` desktop app with an 8×8 drawing canvas. Supports both **local simulation mode** (bit-exact mirror of the 2×2 array) and **hardware mode** over USB serial.
3. **Demo Board Firmware (`main.py`):** A MicroPython script for the Tiny Tapeout demo board's RP2040/RP2350 microcontroller. It tiles each 64-pixel image into 2×2 blocks, clocks them through `tt_um_systolic_array`, applies the zero-point correction and bias, and displays the predicted digit (`0`–`9`) on the PCB's onboard 7-segment LED.

## How the Math Maps to the 2×2 Chip

Because the ASIC implements unsigned 4-bit multiplication with an 8-bit accumulator (maximum output `255`), inputs and weights are constrained so every 2×2 tile stays within bounds:

* **Pixels (`A`):** Scaled to `0..8`
* **Weights (`W`):** Quantized to `0..15`
* **Max 2×2 MAC Output:** `2 × (8 × 15) = 240` (fits cleanly in 8 bits without overflow)
* **Zero-Point Correction:** Performed on the MCU/host after tiling:
  `score[c] = sum(tile_outputs[c]) - (zero_point_w * sum(pixels)) + bias[c]`

## Repository Structure

| File | Description |
| :--- | :--- |
| `train_quantize.py` | Trains a single-layer linear classifier on `scikit-learn`'s 8×8 digits dataset, quantizes weights to unsigned INT4 (`0..15`) with zero-point offset, and exports `digit_model.json`. |
| `digit_model.json` | Exported INT4 weights (`[10][64]`), quantized biases (`[10]`), and `zero_point_w` used by both the desktop simulator and the ASIC firmware. |
| `draw_client.py` | `tkinter` desktop app with an interactive 8×8 drawing canvas, software/hardware inference, and GUI buttons for `MATMUL`, `BIST`, `FMAX`, and `RO` bring-up. |
| `main.py` | MicroPython firmware for the Tiny Tapeout demo board (RP2040/RP2350) implementing full 4-PE tiled inference, 7-segment display output, and serial bring-up commands. |

## Quick Start

### 1. Train & Export the Quantized Model
```bash
pip install scikit-learn numpy
python train_quantize.py
```
This generates `digit_model.json` (~90%+ test accuracy on 8×8 digits with INT4 quantization).

### 2. Run in Software Simulation Mode (No Hardware Needed)
```bash
python draw_client.py
```
With `SERIAL_PORT = None` at the top of `draw_client.py`, the GUI runs a bit-exact Python mirror of the 2×2 systolic array and lets you test the `MATMUL` and `BIST` preview buttons immediately.

### 3. Deploy to the Tiny Tapeout Demo Board (Mid-2027 Silicon Bring-Up)
1. Flash `main.py` and `digit_model.json` to the RP2040/RP2350 on your Tiny Tapeout demo board using [`mpremote`](https://docs.micropython.org/en/latest/reference/mpremote.html):
   ```bash
   mpremote fs cp main.py :main.py
   mpremote fs cp digit_model.json :digit_model.json
   mpremote reset
   ```
2. Set `SERIAL_PORT` in `draw_client.py` to your demo board's USB serial device (e.g. `"/dev/ttyACM0"` on Linux, `"COM3"` on Windows, `"/dev/cu.usbmodem..."` on macOS) and launch `python draw_client.py`.

## Silicon Bring-Up Commands

You can trigger all four bring-up tests either from the **Silicon Bring-Up Commands** panel in `draw_client.py` or directly over USB serial (`115200` baud):

| Command | What It Does | Expected Result |
| :--- | :--- | :--- |
| `MATMUL` | Runs three 6-cycle matrix test cases (`[[1,2],[3,4]] × [[5,6],[7,8]]`, max boundary `240`, and zero-flush) on real silicon. | `MATMUL SELFTEST: ALL PASS` |
| `BIST` | Asserts `bist_en = 1` at 1 MHz for 1,024 LFSR cycles (`0xACE1` seed, `0xB400` polynomial) and reads the 16-bit MISR signature (`uo_out` low byte `0x27`, high byte `0xB8`). | `BIST: PASS 0xb827` |
| `FMAX` | Sweeps the project clock across `1, 5, 10, 15, 20, 25, 30, 40, 50 MHz` running LBIST at each step to locate the silicon timing ceiling. | Prints `PASS`/`FAIL` per step and `Max passing frequency: <N> MHz` |
| `RO` | Enables `ro_en = 1` and counts rising edges on `ro_out` (`uio[5]`) over 1.0 s using the RP2040/RP2350 hardware PWM counter, multiplying by $65{,}536$ to estimate the raw 31-stage oscillator speed. | Divided frequency ~`1.5–3.0 kHz` (raw 31-stage RO ~`100–200 MHz` on GF 180 nm) |

### Onboard 7-Segment Display Behavior

* **During inference:** The 7-segment display briefly flickers as `tt_um_systolic_array` streams 8-bit partial sums onto `uo_out[7:0]`.
* **After inference:** `main.py` switches the shuttle to `tt_um_factory_test` in passthrough mode (`ui_in = 0`) and drives the predicted digit's segment bitmask onto `uio_in`, locking the predicted digit (`0`–`9`) onto the PCB display until the next image is submitted.
