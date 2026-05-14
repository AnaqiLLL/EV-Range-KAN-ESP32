"""
verify_c_inference.py
=====================
Day 1 - Step 2b: Verify the C KAN inference logic in pure Python.

This script reimplements the EXACT same forward pass as kan_inference.c
using the SAME quantized INT8 weights, then compares with PyTorch outputs.

This validates the C implementation logic before porting to ESP32.

Usage:
  cd D:/BaiduSyncdisk/University/MUST/Studying/毕业设计/1Project/Exp
  python Embedded/esp32_kan_demo/scripts/verify_c_inference.py
"""

import os
import sys
import pickle
import numpy as np
import torch
import torch.nn as nn

# ---- Path setup ----
PROJ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, PROJ_ROOT)

sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

MODEL_PATH  = os.path.join(PROJ_ROOT, 'outputs', 'BiLSTM_KAN_best.pth')
SCALER_PATH = os.path.join(PROJ_ROOT, 'scaler.pkl')
DB_PATH     = os.path.join(PROJ_ROOT, 'ev_data.db')

# ---- Config ----
KAN_IN  = 128
KAN_OUT = 64
GRID_SIZE = 5
SPLINE_ORDER = 3
N_SPLINE_COEFFS = GRID_SIZE + SPLINE_ORDER  # 8
N_GRID_POINTS = GRID_SIZE + 2 * SPLINE_ORDER + 1  # 12
N_TEST = 100


def quantize_int8(arr):
    """Symmetric per-tensor INT8 quantization."""
    abs_max = np.max(np.abs(arr))
    if abs_max < 1e-10:
        return np.zeros_like(arr, dtype=np.int8), 1e-10
    scale = abs_max / 127.0
    q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
    return q, float(scale)


def silu(x):
    """SiLU activation."""
    return x / (1.0 + np.exp(-x))


def compute_bspline_basis(x, grid):
    """
    Cox-de Boor recursion for cubic B-spline.
    x: scalar float
    grid: 1D array of 12 knot points
    returns: array of 8 basis function values
    """
    g = grid
    n = len(g) - 1  # 11

    # Order 0: indicator functions
    bases = np.zeros(n, dtype=np.float32)
    for i in range(n):
        if x >= g[i] and x < g[i + 1]:
            bases[i] = 1.0

    # Orders 1, 2, 3
    for k in range(1, SPLINE_ORDER + 1):
        n_new = len(bases) - 1
        new_bases = np.zeros(n_new, dtype=np.float32)
        for i in range(n_new):
            left_denom = g[i + k] - g[i]
            right_denom = g[i + k + 1] - g[i + 1]
            left = 0.0
            right = 0.0
            if left_denom > 1e-7:
                left = (x - g[i]) / left_denom * bases[i]
            if right_denom > 1e-7:
                right = (g[i + k + 1] - x) / right_denom * bases[i + 1]
            new_bases[i] = left + right
        bases = new_bases

    return bases  # 8 values


def kan_forward_c_sim(input_128, base_weight_q, base_scale,
                      spline_weight_q, spline_scale,
                      linear_weight_q, linear_scale,
                      linear_bias, grid, skip_spline=False):
    """
    Simulate the C forward pass exactly:
    - INT8 dequantization on-the-fly
    - SiLU residual + B-spline spline
    - Linear output
    """
    # Step 1: SiLU
    silu_vals = silu(input_128)

    # Step 2: KAN layer - base path
    kan_out = np.zeros(KAN_OUT, dtype=np.float64)
    for j in range(KAN_OUT):
        s = 0.0
        for i in range(KAN_IN):
            s += float(base_weight_q[j, i]) * silu_vals[i]
        kan_out[j] = s * base_scale

    # Step 2b: KAN layer - spline path
    if not skip_spline:
        # Precompute all bases
        all_bases = np.zeros((KAN_IN, N_SPLINE_COEFFS), dtype=np.float32)
        for i in range(KAN_IN):
            all_bases[i] = compute_bspline_basis(input_128[i], grid)

        for j in range(KAN_OUT):
            spline_sum = 0.0
            for i in range(KAN_IN):
                for k in range(N_SPLINE_COEFFS):
                    spline_sum += float(spline_weight_q[j, i, k]) * all_bases[i, k]
            kan_out[j] += spline_sum * spline_scale

    # Step 3: Linear(64 -> 1)
    result = 0.0
    for j in range(KAN_OUT):
        result += float(linear_weight_q[0, j]) * kan_out[j]
    result = result * linear_scale + linear_bias[0]

    return float(result)


def main():
    print("=" * 60)
    print("C Inference Verification (Python simulation)")
    print("=" * 60)

    # Load model
    from efficient_kan import KAN as EfficientKAN

    class BiLSTM_KAN(nn.Module):
        def __init__(self):
            super().__init__()
            self.bilstm = nn.LSTM(13, 64, 2, batch_first=True, bidirectional=True, dropout=0.2)
            self.dropout = nn.Dropout(0.2)
            self.kan = EfficientKAN([128, 64], grid_size=5, spline_order=3)
            self.output = nn.Linear(64, 1)
        def forward(self, x):
            out, _ = self.bilstm(x)
            out = self.dropout(out[:, -1, :])
            out = self.kan(out)
            out = self.output(out)
            return out.squeeze(-1)

    model = BiLSTM_KAN()
    model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu', weights_only=False))
    model.eval()

    # Extract and quantize (same as export script)
    kan_layer = model.kan.layers[0]
    base_weight = kan_layer.base_weight.detach().numpy()
    spline_weight = kan_layer.spline_weight.detach().numpy()
    spline_scaler = kan_layer.spline_scaler.detach().numpy()
    grid = kan_layer.grid.detach().numpy()[0]  # Shared grid, 1 row
    scaled_spline = spline_weight * spline_scaler[:, :, np.newaxis]

    linear_weight = model.output.weight.detach().numpy()
    linear_bias = model.output.bias.detach().numpy()

    base_q, base_s = quantize_int8(base_weight)
    spline_q, spline_s = quantize_int8(scaled_spline)
    linear_q, linear_s = quantize_int8(linear_weight)

    # Load scaler
    with open(SCALER_PATH, 'rb') as f:
        scaler = pickle.load(f)
    target_min = scaler['target_min']
    target_range = scaler['target_range']

    # Load test data
    print("\nLoading test data...")
    from data_loader_5 import build_dataloaders
    _, _, test_loader, _, _, _, _ = build_dataloaders(DB_PATH)

    test_X, test_y = [], []
    for X_b, y_b in test_loader:
        test_X.append(X_b)
        test_y.append(y_b)
        if sum(x.shape[0] for x in test_X) >= N_TEST:
            break

    test_X = torch.cat(test_X)[:N_TEST]
    test_y = torch.cat(test_y)[:N_TEST]

    # Get BiLSTM outputs (same as export script)
    with torch.no_grad():
        bilstm_out, _ = model.bilstm(test_X)
        bilstm_last = bilstm_out[:, -1, :].numpy()

        # PyTorch full forward for reference
        kan_out_pt = model.kan(torch.from_numpy(bilstm_last))
        linear_out_pt = model.output(kan_out_pt).squeeze(-1).numpy()

    # ---- Run C simulation ----
    print(f"\nRunning C-simulated inference on {N_TEST} samples...")
    print("-" * 70)
    print(f"{'ID':>4}  {'C_sim(km)':>10}  {'PyTorch(km)':>12}  {'True(km)':>10}  {'Q_err(km)':>10}")
    print("-" * 70)

    c_preds = []
    quant_errors = []

    for i in range(N_TEST):
        # C simulation
        c_norm = kan_forward_c_sim(
            bilstm_last[i], base_q, base_s,
            spline_q, spline_s,
            linear_q, linear_s,
            linear_bias, grid, skip_spline=False
        )
        c_km = c_norm * target_range + target_min
        pt_km = linear_out_pt[i] * target_range + target_min
        true_km = test_y[i].item() * target_range + target_min

        q_err = c_km - pt_km
        c_preds.append(c_km)
        quant_errors.append(abs(q_err))

        if i < 10 or i >= N_TEST - 3:
            status = "PASS" if abs(q_err) < 1.0 else "FAIL"
            print(f"{i:4d}  {c_km:10.2f}  {pt_km:12.2f}  {true_km:10.2f}  {q_err:+10.4f}  {status}")
        elif i == 10:
            print("  ...")

    quant_errors = np.array(quant_errors)
    print("-" * 70)
    print(f"\nQUANTIZATION ERROR (C_sim vs PyTorch):")
    print(f"  Max:  {quant_errors.max():.4f} km")
    print(f"  Mean: {quant_errors.mean():.4f} km")
    print(f"  Std:  {quant_errors.std():.4f} km")
    print(f"  Pass: {np.sum(quant_errors < 1.0)} / {N_TEST} (threshold 1.0 km)")

    # Also test with SKIP_SPLINE
    print(f"\n--- SKIP_SPLINE mode ---")
    skip_errs = []
    for i in range(N_TEST):
        c_norm_skip = kan_forward_c_sim(
            bilstm_last[i], base_q, base_s,
            spline_q, spline_s,
            linear_q, linear_s,
            linear_bias, grid, skip_spline=True
        )
        c_km_skip = c_norm_skip * target_range + target_min
        pt_km = linear_out_pt[i] * target_range + target_min
        skip_errs.append(abs(c_km_skip - pt_km))

    skip_errs = np.array(skip_errs)
    print(f"  Max:  {skip_errs.max():.4f} km")
    print(f"  Mean: {skip_errs.mean():.4f} km")
    print(f"  Pass: {np.sum(skip_errs < 1.0)} / {N_TEST}")

    # Compare full vs skip
    diff = np.abs(np.array(c_preds) - [
        kan_forward_c_sim(bilstm_last[i], base_q, base_s, spline_q, spline_s,
                          linear_q, linear_s, linear_bias, grid, skip_spline=True)
        * target_range + target_min
        for i in range(N_TEST)
    ])
    print(f"\n  Full vs Skip difference:")
    print(f"    Max:  {diff.max():.6f} km")
    print(f"    Mean: {diff.mean():.6f} km")
    if diff.max() < 0.001:
        print(f"    --> B-spline path contributes < 0.001 km. SKIP_SPLINE is safe.")
    print("=" * 60)


if __name__ == '__main__':
    main()
