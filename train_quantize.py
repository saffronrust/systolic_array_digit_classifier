import json
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


def main():
    # 1. Load 8x8 digits (pixels 0..16) and scale to 0..8 so 2x2 MAC max <= 240
    digits = load_digits()
    X = np.round(digits.data / 2.0).astype(int)
    y = digits.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 2. Train linear classifier (64 inputs -> 10 digit classes)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)

    W_float = clf.coef_.T       # Shape: (64, 10)
    b_float = clf.intercept_    # Shape: (10,)

    # 3. Affine quantization of weights to uint4 (0..15)
    w_min, w_max = W_float.min(), W_float.max()
    scale = (w_max - w_min) / 15.0
    zero_point_w = int(round(-w_min / scale))

    W_uint4 = np.clip(np.round(W_float / scale) + zero_point_w, 0, 15).astype(int)
    b_quant = np.round(b_float / scale).astype(int)

    # 4. Verify quantized accuracy on test split
    row_sums = X_test.sum(axis=1, keepdims=True)
    scores = (X_test @ W_uint4) - (zero_point_w * row_sums) + b_quant
    acc = np.mean(np.argmax(scores, axis=1) == y_test)
    print(f"Quantized INT4 Test Accuracy: {acc * 100:.2f}%")

    # 5. Export weights and metadata to JSON
    model_data = {
        "zero_point_w": zero_point_w,
        "b_quant": b_quant.tolist(),
        "W_uint4": W_uint4.tolist(),
    }
    with open("digit_model.json", "w") as f:
        json.dump(model_data, f)
    print("Saved digit_model.json")


if __name__ == "__main__":
    main()