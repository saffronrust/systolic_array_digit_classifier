import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets


# -----------------------------------------------------------------------------
# 1. Per-Channel INT4 Quantization-Aware Linear Layer (STE)
# -----------------------------------------------------------------------------
class QATLinearINT4(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))

    def _quant_params(self):
        w_min = self.weight.detach().amin(dim=1, keepdim=True).clamp(max=0.0)
        w_max = self.weight.detach().amax(dim=1, keepdim=True).clamp(min=0.0)
        scale = ((w_max - w_min) / 15.0).clamp(min=1e-6)
        zp = torch.round(-w_min / scale).clamp(0.0, 15.0)
        return scale, zp

    def forward(self, x):
        scale, zp = self._quant_params()
        w_int = torch.round(self.weight / scale + zp).clamp(0.0, 15.0)
        w_q = (w_int - zp) * scale
        # Straight-Through Estimator: exact INT4 forward, float gradients backward
        w_ste = self.weight + (w_q - self.weight).detach()
        return F.linear(x, w_ste, self.bias)

    @torch.no_grad()
    def export_quantized(self):
        scale, zp = self._quant_params()
        w_int = torch.round(self.weight / scale + zp).clamp(0.0, 15.0).to(torch.int32)
        return {
            "W_uint4": w_int.cpu().tolist(),                 # [out_features][in_features]
            "zp": zp.squeeze(1).to(torch.int32).cpu().tolist(),
            "scale": scale.squeeze(1).cpu().tolist(),
            "bias": self.bias.cpu().tolist(),
        }


class SystolicMLP(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.fc1 = QATLinearINT4(64, hidden)
        self.fc2 = QATLinearINT4(hidden, 10)

    def forward(self, x):
        # Layer 1 -> ReLU -> Quantize to integer 0..8 (matches ASIC input range)
        h = F.relu(self.fc1(x)).clamp(0.0, 8.0)
        h_q = h + (torch.round(h) - h).detach()
        # Layer 2 -> 10 class logits
        return self.fc2(h_q)


# -----------------------------------------------------------------------------
# 2. Downsampled 8x8 MNIST Dataset (0..8 integer pixels)
# -----------------------------------------------------------------------------
def load_mnist_8x8(train=True):
    ds = datasets.MNIST(root="./data", train=train, download=True)
    # Crop 28x28 -> 24x24 (removes empty border), avg-pool 3x3 -> 8x8
    imgs = ds.data.float().unsqueeze(1)[:, :, 2:26, 2:26] / 255.0
    imgs_8x8 = F.avg_pool2d(imgs, kernel_size=3, stride=3).squeeze(1)
    # Normalize each image's peak to 8 and round to integers 0..8
    peaks = imgs_8x8.amax(dim=(1, 2), keepdim=True).clamp(min=1e-5)
    x_int = torch.round((imgs_8x8 / peaks) * 8.0).clamp(0.0, 8.0).reshape(-1, 64)
    y = ds.targets.long()
    return x_int, y


def exact_hardware_eval(model_dict, X_np, y_np):
    """Bit-exact check of the exported JSON using integer matmul + host post-proc."""
    l1, l2 = model_dict["layer1"], model_dict["layer2"]
    W1 = np.array(l1["W_uint4"], dtype=np.int32)       # (32, 64)
    zp1 = np.array(l1["zp"], dtype=np.int32)           # (32,)
    s1 = np.array(l1["scale"], dtype=np.float64)       # (32,)
    b1 = np.array(l1["bias"], dtype=np.float64)        # (32,)

    W2 = np.array(l2["W_uint4"], dtype=np.int32)       # (10, 32)
    zp2 = np.array(l2["zp"], dtype=np.int32)           # (10,)
    s2 = np.array(l2["scale"], dtype=np.float64)       # (10,)
    b2 = np.array(l2["bias"], dtype=np.float64)        # (10,)

    # Layer 1
    acc1 = X_np @ W1.T
    sum_x = X_np.sum(axis=1, keepdims=True)
    z1 = (acc1 - sum_x * zp1) * s1 + b1
    h_int = np.clip(np.rint(np.maximum(0.0, z1)), 0, 8).astype(np.int32)

    # Layer 2
    acc2 = h_int @ W2.T
    sum_h = h_int.sum(axis=1, keepdims=True)
    scores = (acc2 - sum_h * zp2) * s2 + b2
    preds = np.argmax(scores, axis=1)
    return float(np.mean(preds == y_np))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training 64->32->10 QAT MLP on {device}...")

    X_train, y_train = load_mnist_8x8(train=True)
    X_test, y_test = load_mnist_8x8(train=False)

    train_loader = DataLoader(
        TensorDataset(X_train, y_train), batch_size=256, shuffle=True
    )

    model = SystolicMLP(hidden=32).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=25)

    for epoch in range(1, 26):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            # Random +/- 1 pixel jitter during training for shift tolerance
            if np.random.rand() < 0.5:
                grid = xb.view(-1, 8, 8)
                dr = int(np.random.choice([-1, 0, 1]))
                dc = int(np.random.choice([-1, 0, 1]))
                grid = torch.roll(grid, shifts=(dr, dc), dims=(1, 2))
                xb = grid.reshape(-1, 64)

            optimizer.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

    model_dict = {
        "type": "mlp_2layer",
        "layer1": model.fc1.export_quantized(),
        "layer2": model.fc2.export_quantized(),
    }

    acc = exact_hardware_eval(
        model_dict, X_test.numpy().astype(np.int32), y_test.numpy()
    )
    print(f"Exact INT4 2-Layer MLP MNIST 8x8 test accuracy: {acc * 100:.2f}%")

    with open("digit_model.json", "w") as f:
        json.dump(model_dict, f)
    print("Saved 2-layer INT4 model to digit_model.json")


if __name__ == "__main__":
    main()