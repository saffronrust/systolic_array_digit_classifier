import json
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


# -----------------------------------------------------------------------------
# 1. Synthetic Thin-Stroke & Shift Augmentation Helpers
# -----------------------------------------------------------------------------
def thin_to_1px(images_8x8):
    """Converts thick anti-aliased 8x8 digits into 1-px crisp strokes (0 or 8)."""
    thinned = np.zeros_like(images_8x8)
    for i, img in enumerate(images_8x8):
        pad = np.pad(img, 1, mode="constant", constant_values=0)
        c = pad[1:-1, 1:-1]
        left, right = pad[1:-1, :-2], pad[1:-1, 2:]
        up, down = pad[:-2, 1:-1], pad[2:, 1:-1]

        # Keep pixels that are local maxima horizontally OR vertically
        horiz_peak = (c >= left) & (c > right)
        vert_peak = (c >= up) & (c > down)
        mask = (c >= 4) & (horiz_peak | vert_peak)
        thinned[i, mask] = 8
    return thinned


def shift_images(images_8x8, labels, shifts=((0, -1), (0, 1), (-1, 0), (1, 0))):
    """Generates shifted copies of 8x8 images to build translation tolerance."""
    out_imgs = []
    out_labels = []
    for dr, dc in shifts:
        shifted = np.zeros_like(images_8x8)
        src_r0, src_r1 = max(0, -dr), min(8, 8 - dr)
        dst_r0, dst_r1 = max(0, dr), min(8, 8 + dr)
        src_c0, src_c1 = max(0, -dc), min(8, 8 - dc)
        dst_c0, dst_c1 = max(0, dc), min(8, 8 + dc)

        shifted[:, dst_r0:dst_r1, dst_c0:dst_c1] = images_8x8[
            :, src_r0:src_r1, src_c0:src_c1
        ]
        out_imgs.append(shifted)
        out_labels.append(labels)

    return np.concatenate(out_imgs, axis=0), np.concatenate(out_labels, axis=0)


def build_canonical_mouse_templates(repeats=25):
    """Creates crisp 1-px 8x8 mouse-drawn templates for digits 0-9 (plus shifts)."""
    raw_templates = {
        0: [
            "..####..",
            ".#....#.",
            ".#....#.",
            ".#....#.",
            ".#....#.",
            ".#....#.",
            ".#....#.",
            "..####..",
        ],
        1: [
            "...#....",
            "...#....",
            "...#....",
            "...#....",
            "...#....",
            "...#....",
            "...#....",
            "...#....",
            # Variant 2: serif + base
            "...#....",
            "..##....",
            "...#....",
            "...#....",
            "...#....",
            "...#....",
            "...#....",
            "..###...",
            # Variant 3: slight slant
            "....#...",
            "...##...",
            "...#....",
            "...#....",
            "..#.....",
            "..#.....",
            "..#.....",
            "..#.....",
        ],
        2: [
            "..####..",
            ".#....#.",
            "......#.",
            ".....#..",
            "...##...",
            "..#.....",
            ".#......",
            ".######.",
        ],
        3: [
            "..####..",
            ".#....#.",
            "......#.",
            "...###..",
            "......#.",
            "......#.",
            ".#....#.",
            "..####..",
        ],
        4: [
            ".#...#..",
            ".#...#..",
            ".#...#..",
            ".######.",
            ".....#..",
            ".....#..",
            ".....#..",
            ".....#..",
            # Variant 2: closed-top 4
            "....#...",
            "...##...",
            "..#.#...",
            ".#..#...",
            ".######.",
            "....#...",
            "....#...",
            "....#...",
        ],
        5: [
            ".######.",
            ".#......",
            ".#####..",
            "......#.",
            "......#.",
            "......#.",
            ".#....#.",
            "..####..",
        ],
        6: [
            "..####..",
            ".#......",
            ".#......",
            ".#####..",
            ".#....#.",
            ".#....#.",
            ".#....#.",
            "..####..",
        ],
        7: [
            ".######.",
            "......#.",
            ".....#..",
            "....#...",
            "...#....",
            "...#....",
            "..#.....",
            "..#.....",
            # Variant 2: straight vertical stem 7
            ".######.",
            ".....#..",
            ".....#..",
            "....#...",
            "....#...",
            "...#....",
            "...#....",
            "...#....",
        ],
        8: [
            "..####..",
            ".#....#.",
            ".#....#.",
            "..####..",
            ".#....#.",
            ".#....#.",
            ".#....#.",
            "..####..",
        ],
        9: [
            "..####..",
            ".#....#.",
            ".#....#.",
            "..#####.",
            "......#.",
            "......#.",
            ".#....#.",
            "..####..",
        ],
    }

    imgs = []
    lbls = []
    for digit, rows in raw_templates.items():
        for start in range(0, len(rows), 8):
            grid = np.array(
                [[8 if ch == "#" else 0 for ch in r] for r in rows[start : start + 8]],
                dtype=np.int32,
            )
            imgs.append(grid)
            lbls.append(digit)

    base_imgs = np.stack(imgs, axis=0)
    base_lbls = np.array(lbls, dtype=np.int32)

    # Include horizontal and vertical shifts so off-center drawings classify cleanly
    shifted_imgs, shifted_lbls = shift_images(
        base_imgs,
        base_lbls,
        shifts=((0, -1), (0, 1), (0, 2), (-1, 0), (1, 0)),
    )
    all_imgs = np.concatenate([base_imgs, shifted_imgs], axis=0)
    all_lbls = np.concatenate([base_lbls, shifted_lbls], axis=0)

    return np.repeat(all_imgs, repeats, axis=0), np.repeat(all_lbls, repeats, axis=0)


# -----------------------------------------------------------------------------
# 2. Training & INT4 Quantization
# -----------------------------------------------------------------------------
def quantize_model(W_float, b_float):
    """Quantizes float weights (64x10) to unsigned INT4 [0..15] with zero-point."""
    w_min = min(float(W_float.min()), 0.0)
    w_max = max(float(W_float.max()), 0.0)
    scale = (w_max - w_min) / 15.0 if w_max > w_min else 1.0

    zp_w = int(np.clip(np.round(-w_min / scale), 0, 15))
    W_uint4 = np.clip(np.round(W_float / scale) + zp_w, 0, 15).astype(int)
    b_quant = np.round(b_float / scale).astype(int)
    return W_uint4, b_quant, zp_w


def quantized_predict(X_flat, W_uint4, b_quant, zp_w):
    """Exact mirror of the ASIC's INT4 dot product + host zero-point correction."""
    acc = X_flat @ W_uint4
    pixel_sum = X_flat.sum(axis=1, keepdims=True)
    scores = acc - (zp_w * pixel_sum) + b_quant
    return np.argmax(scores, axis=1)


def main():
    digits = load_digits()
    # Scale pixel intensity from 0..16 to 0..8 (guarantees 2-tap sum <= 240 < 255)
    X_all = np.rint(digits.data / 2.0).clip(0, 8).astype(np.int32)
    y_all = digits.target.astype(np.int32)

    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
        X_all, y_all, test_size=0.2, random_state=42, stratify=y_all
    )

    X_train_2d = X_train_raw.reshape(-1, 8, 8)
    X_test_2d = X_test_raw.reshape(-1, 8, 8)

    # Build augmented training set:
    # 1) Original soft digits + 1-px shifts
    X_orig_shift, y_orig_shift = shift_images(X_train_2d, y_train_raw)

    # 2) NMS-thinned 1-px skeletons + 1-px shifts
    X_thin = thin_to_1px(X_train_2d)
    X_thin_shift, y_thin_shift = shift_images(X_thin, y_train_raw)

    # 3) Canonical 1-px mouse templates
    X_canon, y_canon = build_canonical_mouse_templates(repeats=20)

    X_aug = np.concatenate(
        [
            X_train_2d,
            X_orig_shift,
            X_thin,
            X_thin_shift,
            X_canon,
        ],
        axis=0,
    ).reshape(-1, 64)
    y_aug = np.concatenate(
        [
            y_train_raw,
            y_orig_shift,
            y_train_raw,
            y_thin_shift,
            y_canon,
        ],
        axis=0,
    )

    clf = LogisticRegression(C=0.5, max_iter=3000, random_state=42)
    clf.fit(X_aug / 8.0, y_aug)

    # Rescale weights so integer pixels in 0..8 multiply directly without / 8.0
    W_float = clf.coef_.T / 8.0
    b_float = clf.intercept_

    W_uint4, b_quant, zp_w = quantize_model(W_float, b_float)

    # Evaluate on standard test set, thinned test set, and a 1-px vertical line in col 4
    acc_std = np.mean(
        quantized_predict(X_test_raw, W_uint4, b_quant, zp_w) == y_test_raw
    )
    X_test_thin = thin_to_1px(X_test_2d).reshape(-1, 64)
    acc_thin = np.mean(
        quantized_predict(X_test_thin, W_uint4, b_quant, zp_w) == y_test_raw
    )

    vertical_one_col4 = np.zeros((1, 8, 8), dtype=np.int32)
    vertical_one_col4[0, :, 4] = 8
    pred_col4 = quantized_predict(
        vertical_one_col4.reshape(1, 64), W_uint4, b_quant, zp_w
    )[0]

    print(f"Standard 8x8 INT4 test accuracy: {acc_std * 100:.2f}%")
    print(f"Thinned 1-px INT4 test accuracy: {acc_thin * 100:.2f}%")
    print(f"1-px vertical line in col 4 predicted as: {pred_col4} (expected: 1)")

    model_out = {
        "zero_point_w": zp_w,
        "b_quant": b_quant.tolist(),
        "W_uint4": W_uint4.tolist(),
    }
    with open("digit_model.json", "w") as f:
        json.dump(model_out, f, indent=2)
    print("Saved updated digit_model.json")


if __name__ == "__main__":
    main()