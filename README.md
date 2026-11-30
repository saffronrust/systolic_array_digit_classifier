# 8×8 Handwritten Digit Classifier (Tiny Tapeout Host Software)

Host software and MicroPython firmware for running an **8×8 handwritten digit classifier** on a custom **2×2 INT4 Weight-Stationary Systolic Array** ASIC fabricated on **Tiny Tapeout GF 26f**.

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

```text
├── train_quantize.py    # Trains the 8x8 digit model and exports INT4 weights
├── draw_client.py       # PC 8x8 drawing UI (local simulator + USB serial client)
├── main.py              # MicroPython firmware for the Tiny Tapeout demo board
└── digit_model.json     # Generated quantized weights, biases, and zero-point offset
```

## Quick Start (Local Simulation Mode)

You can test the full pipeline on your PC without the physical board:

1. **Install dependencies:**
   ```bash
   pip install scikit-learn numpy pyserial
   ```
2. **Train and export the INT4 model:**
   ```bash
   python train_quantize.py
   ```
   This generates `digit_model.json` and prints the quantized test accuracy (~93–96%).
3. **Launch the drawing app:**
   ```bash
   python draw_client.py
   ```
   Draw a digit on the 8×8 grid and click **Classify** to run inference using the local bit-exact 2×2 systolic array simulator.

## Running on the Tiny Tapeout Demo Board

Once your fabricated chip arrives on the Tiny Tapeout carrier board:

1. **Set all physical input DIP switches on the board to OFF** so they do not conflict with the RP2040/RP2350 signals.
2. **Install `mpremote`:**
   ```bash
   pip install mpremote
   ```
3. **Upload the model and MicroPython firmware to the board:**
   ```bash
   mpremote cp digit_model.json :digit_model.json
   mpremote cp main.py :main.py
   mpremote reset
   ```
   *(Linux users: if you hit a serial permission error on `/dev/ttyACM0`, run `sudo usermod -aG dialout $USER` and log back in.)*
4. **Switch `draw_client.py` to hardware mode:**
   * Find your board's serial port with `mpremote devs` (e.g., `/dev/ttyACM0` on Linux, `COM3` on Windows, or `/dev/cu.usbmodem...` on macOS).
   * Update `SERIAL_PORT` at the top of `draw_client.py` from `None` to your board's port.
   * Close `mpremote` (or Thonny) so the serial port is free, then run:
     ```bash
     python draw_client.py
     ```

### Onboard 7-Segment Display Behavior

* **During inference:** The 7-segment display briefly flickers as `tt_um_systolic_array` streams 8-bit partial sums onto `uo_out[7:0]`.
* **After inference:** `main.py` switches the shuttle to `tt_um_factory_test` in passthrough mode (`ui_in = 0`) and drives the predicted digit's segment bitmask onto `uio_in`, locking the predicted digit (`0`–`9`) onto the PCB display until the next image is submitted.
