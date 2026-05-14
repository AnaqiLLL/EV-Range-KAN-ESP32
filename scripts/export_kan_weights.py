"""
export_kan_weights.py
=====================
Day 1 - Step 1: Extract KAN layer from trained BiLSTM-KAN, INT8 quantize, export to C header.

This script does NOT deploy the full BiLSTM-KAN model.
It extracts ONLY the KAN([128, 64]) + Linear(64, 1) layers, which form a
standalone "BiLSTM output -> range prediction" mapping.

For the ESP32 offline validation mode, we also export test vectors:
  - 100 samples of BiLSTM last-timestep output (128-dim, after dropout)
  - Corresponding KAN+Linear predictions (PyTorch ground truth)
  - Corresponding true observed_rdr values (km)

Workflow:
  1. Load BiLSTM_KAN_best.pth (trained model)
  2. Load scaler.pkl (for de-normalization)
  3. Run a forward pass on test data, intercept BiLSTM output (128-dim)
  4. Extract KAN layer weights: base_weight, spline_weight, spline_scaler, grid
  5. Extract Linear layer weights: weight, bias
  6. INT8 quantize all weight tensors (per-tensor symmetric)
  7. Export everything as C header files

Usage:
  cd D:/BaiduSyncdisk/University/MUST/Studying/毕业设计/1Project/Exp
  python Embedded/esp32_kan_demo/scripts/export_kan_weights.py

Prerequisites:
  - outputs/BiLSTM_KAN_best.pth exists
  - scaler.pkl exists
  - ev_data.db exists (for test vectors)
  - efficient-kan installed (pip install efficient-kan)
"""

import os
import sys

# Fix Windows GBK encoding issue (data_loader_5.py uses emoji)
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

import pickle
import numpy as np
import torch
import torch.nn as nn

# ---- Path setup ----
# This script should be run from the main Exp/ directory
PROJ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, PROJ_ROOT)

MODEL_PATH  = os.path.join(PROJ_ROOT, 'outputs', 'BiLSTM_KAN_best.pth')
SCALER_PATH = os.path.join(PROJ_ROOT, 'scaler.pkl')
DB_PATH     = os.path.join(PROJ_ROOT, 'ev_data.db')
OUTPUT_DIR  = os.path.join(os.path.dirname(__file__), '..', 'main')

# ---- Model config (must match 6_train.py) ----
N_FEATURES  = 13
HIDDEN_SIZE = 64
NUM_LAYERS  = 2
DROPOUT     = 0.2
GRID_SIZE   = 5
SPLINE_ORDER = 3
N_SPLINE_COEFFS = GRID_SIZE + SPLINE_ORDER  # 8
KAN_IN  = HIDDEN_SIZE * 2  # 128 (BiLSTM bidirectional)
KAN_OUT = 64
N_TEST_VECTORS = 100

# ---- Import model class ----
from efficient_kan import KAN as EfficientKAN


class BiLSTM_KAN(nn.Module):
    """Mirror of 6_train.py's BiLSTM_KAN class."""
    def __init__(self, n_features, hidden_size=HIDDEN_SIZE,
                 num_layers=NUM_LAYERS, dropout=DROPOUT):
        super().__init__()
        self.bilstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)
        self.kan = EfficientKAN(
            [hidden_size * 2, 64],
            grid_size=GRID_SIZE,
            spline_order=SPLINE_ORDER,
        )
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        out, _ = self.bilstm(x)
        out = self.dropout(out[:, -1, :])
        out = self.kan(out)
        out = self.output(out)
        return out.squeeze(-1)


# ===========================================================
# INT8 Symmetric Per-Tensor Quantization
# ===========================================================
def quantize_int8(tensor: np.ndarray):
    """
    Symmetric INT8 quantization: q = round(x / scale), scale = max(|x|) / 127.
    Returns (quantized_int8, scale_float32).
    """
    abs_max = np.max(np.abs(tensor))
    if abs_max < 1e-10:
        return np.zeros_like(tensor, dtype=np.int8), 1e-10
    scale = abs_max / 127.0
    quantized = np.clip(np.round(tensor / scale), -127, 127).astype(np.int8)
    return quantized, float(scale)


# ===========================================================
# C Header Generation Helpers
# ===========================================================
def format_c_array_int8(name: str, arr: np.ndarray, comment: str = "") -> str:
    """Generate a C int8_t array definition from numpy array."""
    flat = arr.flatten()
    lines = []
    if comment:
        lines.append(f"/* {comment} */")

    total = flat.size
    lines.append(f"static const int8_t {name}[{total}] = {{")

    # Format in rows of 16 values
    for i in range(0, len(flat), 16):
        chunk = flat[i:i+16]
        vals = ', '.join(f'{v:4d}' for v in chunk)
        comma = ',' if i + 16 < len(flat) else ''
        lines.append(f"    {vals}{comma}")

    lines.append("};")
    return '\n'.join(lines)


def format_c_array_float(name: str, arr: np.ndarray, comment: str = "") -> str:
    """Generate a C float array definition from numpy array."""
    flat = arr.flatten()
    lines = []
    if comment:
        lines.append(f"/* {comment} */")

    total = flat.size
    lines.append(f"static const float {name}[{total}] = {{")

    for i in range(0, len(flat), 8):
        chunk = flat[i:i+8]
        vals = ', '.join(f'{v:.8e}f' for v in chunk)
        comma = ',' if i + 8 < len(flat) else ''
        lines.append(f"    {vals}{comma}")

    lines.append("};")
    return '\n'.join(lines)


def format_c_scalar_float(name: str, value: float, comment: str = "") -> str:
    cmt = f"  /* {comment} */" if comment else ""
    return f"static const float {name} = {value:.10e}f;{cmt}"


# ===========================================================
# Main Export Logic
# ===========================================================
def main():
    print("=" * 60)
    print("KAN Weight Export: PyTorch -> INT8 C Header")
    print("=" * 60)

    # ---- 1. Load model ----
    print(f"\n[1/6] Loading model from {MODEL_PATH}")
    device = torch.device('cpu')  # Export on CPU
    model = BiLSTM_KAN(N_FEATURES)
    state = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    model.load_state_dict(state)
    model.eval()
    print("  OK - Model loaded")

    # Print all parameter names and shapes
    print("\n  Model parameters:")
    for name, param in model.named_parameters():
        print(f"    {name:45s} {str(list(param.shape)):20s} ({param.numel():,} params)")
    for name, buf in model.named_buffers():
        print(f"    {name:45s} {str(list(buf.shape)):20s} (buffer)")

    # ---- 2. Extract KAN weights ----
    print(f"\n[2/6] Extracting KAN layer weights")
    kan_layer = model.kan.layers[0]  # KANLinear(128, 64)

    base_weight    = kan_layer.base_weight.detach().numpy()      # [64, 128]
    spline_weight  = kan_layer.spline_weight.detach().numpy()    # [64, 128, 8]
    spline_scaler  = kan_layer.spline_scaler.detach().numpy()    # [64, 128]
    grid           = kan_layer.grid.detach().numpy()             # [128, 12]

    # Pre-compute scaled_spline_weight = spline_weight * spline_scaler[:,:,None]
    # This saves a multiply at inference time on ESP32
    scaled_spline_weight = spline_weight * spline_scaler[:, :, np.newaxis]  # [64, 128, 8]

    print(f"  base_weight:          {base_weight.shape}  range=[{base_weight.min():.4f}, {base_weight.max():.4f}]")
    print(f"  spline_weight:        {spline_weight.shape}  range=[{spline_weight.min():.4f}, {spline_weight.max():.4f}]")
    print(f"  spline_scaler:        {spline_scaler.shape}  range=[{spline_scaler.min():.4f}, {spline_scaler.max():.4f}]")
    print(f"  scaled_spline_weight: {scaled_spline_weight.shape}  range=[{scaled_spline_weight.min():.4f}, {scaled_spline_weight.max():.4f}]")
    print(f"  grid:                 {grid.shape}  range=[{grid.min():.4f}, {grid.max():.4f}]")

    # ---- 3. Extract Linear output layer ----
    print(f"\n[3/6] Extracting Linear output layer weights")
    linear_weight = model.output.weight.detach().numpy()  # [1, 64]
    linear_bias   = model.output.bias.detach().numpy()    # [1]
    print(f"  linear_weight: {linear_weight.shape}  range=[{linear_weight.min():.4f}, {linear_weight.max():.4f}]")
    print(f"  linear_bias:   {linear_bias.shape}  value={linear_bias[0]:.6f}")

    # ---- 4. INT8 quantize ----
    print(f"\n[4/6] INT8 quantization (symmetric per-tensor)")
    base_weight_q, base_weight_scale = quantize_int8(base_weight)
    scaled_spline_q, scaled_spline_scale = quantize_int8(scaled_spline_weight)
    linear_weight_q, linear_weight_scale = quantize_int8(linear_weight)

    # Quantization error analysis
    base_recon = base_weight_q.astype(np.float32) * base_weight_scale
    base_err = np.max(np.abs(base_weight - base_recon))
    spline_recon = scaled_spline_q.astype(np.float32) * scaled_spline_scale
    spline_err = np.max(np.abs(scaled_spline_weight - spline_recon))
    linear_recon = linear_weight_q.astype(np.float32) * linear_weight_scale
    linear_err = np.max(np.abs(linear_weight - linear_recon))

    print(f"  base_weight:          scale={base_weight_scale:.8f}  max_err={base_err:.6f}")
    print(f"  scaled_spline_weight: scale={scaled_spline_scale:.8f}  max_err={spline_err:.6f}")
    print(f"  linear_weight:        scale={linear_weight_scale:.8f}  max_err={linear_err:.6f}")

    # ---- 5. Load scaler for de-normalization ----
    print(f"\n[5/6] Loading scaler from {SCALER_PATH}")
    with open(SCALER_PATH, 'rb') as f:
        scaler = pickle.load(f)
    target_min = scaler['target_min']
    target_range = scaler['target_range']
    feat_min = scaler['min']      # [13]
    feat_range = scaler['range']  # [13]
    print(f"  target range: [{target_min:.1f}, {target_min + target_range:.1f}] km")
    print(f"  feature_cols: {scaler.get('feature_cols', 'N/A')}")

    # ---- 6. Generate test vectors via forward pass ----
    print(f"\n[6/6] Generating {N_TEST_VECTORS} test vectors")

    # We need to run the BiLSTM part and capture intermediate outputs
    # Hook into the model to get BiLSTM last-timestep output
    bilstm_outputs = []

    def hook_fn(module, input, output):
        # BiLSTM output: (output_seq, (h_n, c_n))
        # We want the same thing forward() does: dropout(output[:, -1, :])
        pass  # We'll just run forward manually

    # Load some test data
    from data_loader_5 import build_dataloaders
    print("  Loading test data...")
    _, _, test_loader, _, _, t_min, t_range = build_dataloaders(DB_PATH)

    # Collect test samples
    test_X_list = []
    test_y_list = []
    for X_batch, y_batch in test_loader:
        test_X_list.append(X_batch)
        test_y_list.append(y_batch)
        if sum(x.shape[0] for x in test_X_list) >= N_TEST_VECTORS:
            break

    test_X = torch.cat(test_X_list, dim=0)[:N_TEST_VECTORS]  # [100, 30, 13]
    test_y = torch.cat(test_y_list, dim=0)[:N_TEST_VECTORS]  # [100] (normalized)

    # Run full model forward pass
    with torch.no_grad():
        # Step-by-step to capture intermediate
        bilstm_out, _ = model.bilstm(test_X)             # [100, 30, 128]
        bilstm_last = bilstm_out[:, -1, :]               # [100, 128]
        # No dropout in eval mode (dropout is identity)
        kan_out = model.kan(bilstm_last)                  # [100, 64]
        linear_out = model.output(kan_out)                # [100, 1]
        pred_norm = linear_out.squeeze(-1)                # [100]

    # De-normalize to km
    pred_km = pred_norm.numpy() * target_range + target_min
    true_km = test_y.numpy() * target_range + target_min

    # The bilstm_last is what goes into KAN on ESP32 (offline validation mode)
    bilstm_last_np = bilstm_last.numpy()  # [100, 128] float32

    print(f"  BiLSTM output shape: {bilstm_last_np.shape}")
    print(f"  Pred range: [{pred_km.min():.1f}, {pred_km.max():.1f}] km")
    print(f"  True range: [{true_km.min():.1f}, {true_km.max():.1f}] km")
    mae = np.mean(np.abs(pred_km - true_km))
    print(f"  MAE on {N_TEST_VECTORS} samples: {mae:.2f} km")

    # ===========================================================
    # Write C header: kan_weights.h
    # ===========================================================
    print(f"\n{'='*60}")
    print("Generating C headers...")

    header_path = os.path.join(OUTPUT_DIR, 'kan_weights.h')
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    with open(header_path, 'w', encoding='utf-8') as f:
        f.write("""/**
 * kan_weights.h
 * =============
 * Auto-generated by export_kan_weights.py
 * INT8 quantized KAN([128,64]) + Linear(64,1) weights
 *
 * Architecture:
 *   Input:  128-dim (BiLSTM last timestep output)
 *   KAN:    128 -> 64 (B-spline activation, grid_size=5, spline_order=3)
 *   Linear: 64 -> 1   (predicted normalized observed_rdr)
 *
 * KAN forward pass:
 *   output[j] = sum_i( base_weight[j][i] * silu(x[i]) )        // residual path
 *             + sum_i( sum_k( scaled_spline_w[j][i][k] * B3(x[i], k) ) )  // spline path
 *
 * Quantization: symmetric per-tensor INT8
 *   real_value = int8_value * scale
 */

#ifndef KAN_WEIGHTS_H
#define KAN_WEIGHTS_H

#include <stdint.h>

""")
        # Model config constants
        f.write("/* ---- Model Configuration ---- */\n")
        f.write(f"#define KAN_IN_DIM       {KAN_IN}\n")
        f.write(f"#define KAN_OUT_DIM      {KAN_OUT}\n")
        f.write(f"#define LINEAR_OUT_DIM   1\n")
        f.write(f"#define GRID_SIZE        {GRID_SIZE}\n")
        f.write(f"#define SPLINE_ORDER     {SPLINE_ORDER}\n")
        f.write(f"#define N_SPLINE_COEFFS  {N_SPLINE_COEFFS}  /* grid_size + spline_order */\n")
        f.write(f"#define N_GRID_POINTS    {grid.shape[1]}  /* grid_size + 2*spline_order + 1 */\n")
        f.write("\n")

        # Quantization scales
        f.write("/* ---- Quantization Scales (real = int8 * scale) ---- */\n")
        f.write(format_c_scalar_float("BASE_WEIGHT_SCALE", base_weight_scale, "base_weight dequant scale") + "\n")
        f.write(format_c_scalar_float("SCALED_SPLINE_WEIGHT_SCALE", scaled_spline_scale, "scaled_spline_weight dequant scale") + "\n")
        f.write(format_c_scalar_float("LINEAR_WEIGHT_SCALE", linear_weight_scale, "linear weight dequant scale") + "\n")
        f.write("\n")

        # De-normalization constants
        f.write("/* ---- Target De-normalization: rdr_km = normalized * TARGET_RANGE + TARGET_MIN ---- */\n")
        f.write(format_c_scalar_float("TARGET_MIN", target_min, "min observed_rdr in training set (km)") + "\n")
        f.write(format_c_scalar_float("TARGET_RANGE", target_range, "range of observed_rdr in training set (km)") + "\n")
        f.write("\n")

        # Grid (float, not quantized - small and needed for B-spline computation)
        f.write("/* ---- B-spline Knot Grid [KAN_IN_DIM][N_GRID_POINTS] (float) ---- */\n")
        # Check if all rows are identical (common for fixed grid)
        grid_rows_same = np.all(grid == grid[0:1, :])
        if grid_rows_same:
            f.write("/* NOTE: All input dimensions share the same grid. Storing only 1 row. */\n")
            f.write(format_c_array_float("GRID", grid[0], f"Shared grid, logical [1][{grid.shape[1]}] -> flat [{grid.shape[1]}]") + "\n")
            f.write("#define GRID_SHARED 1\n")
        else:
            f.write(format_c_array_float("GRID", grid, f"Grid [{grid.shape[0]}][{grid.shape[1]}]") + "\n")
            f.write("#define GRID_SHARED 0\n")
        f.write("\n")

        # base_weight [64, 128] INT8
        f.write("/* ---- KAN Base Weight (SiLU residual path) [KAN_OUT_DIM][KAN_IN_DIM] INT8 ---- */\n")
        f.write(format_c_array_int8("BASE_WEIGHT", base_weight_q,
                                     f"shape=[{KAN_OUT}, {KAN_IN}], scale={base_weight_scale:.8f}") + "\n\n")

        # scaled_spline_weight [64, 128, 8] INT8
        f.write("/* ---- KAN Scaled Spline Weight [KAN_OUT_DIM][KAN_IN_DIM][N_SPLINE_COEFFS] INT8 ---- */\n")
        f.write(format_c_array_int8("SCALED_SPLINE_WEIGHT", scaled_spline_q,
                                     f"shape=[{KAN_OUT}, {KAN_IN}, {N_SPLINE_COEFFS}], scale={scaled_spline_scale:.8f}") + "\n\n")

        # linear_weight [1, 64] INT8
        f.write("/* ---- Linear Output Layer Weight [1][KAN_OUT_DIM] INT8 ---- */\n")
        f.write(format_c_array_int8("LINEAR_WEIGHT", linear_weight_q,
                                     f"shape=[1, {KAN_OUT}], scale={linear_weight_scale:.8f}") + "\n\n")

        # linear_bias [1] float
        f.write("/* ---- Linear Output Layer Bias [1] float ---- */\n")
        f.write(format_c_array_float("LINEAR_BIAS", linear_bias, "shape=[1]") + "\n\n")

        f.write("#endif /* KAN_WEIGHTS_H */\n")

    header_size = os.path.getsize(header_path)
    print(f"  --> {header_path}")
    print(f"      Size: {header_size:,} bytes")

    # ===========================================================
    # Write C header: test_vectors.h
    # ===========================================================
    tv_path = os.path.join(OUTPUT_DIR, 'test_vectors.h')

    with open(tv_path, 'w', encoding='utf-8') as f:
        f.write(f"""/**
 * test_vectors.h
 * ==============
 * Auto-generated by export_kan_weights.py
 * {N_TEST_VECTORS} test vectors for offline validation on ESP32.
 *
 * Each test vector contains:
 *   - input:    128-dim float (BiLSTM last-timestep output, the KAN input)
 *   - pred_km:  PyTorch KAN+Linear prediction (km) - ground truth for consistency check
 *   - true_km:  actual observed_rdr (km) - for accuracy comparison
 *
 * Usage on ESP32:
 *   for (int i = 0; i < N_TEST_VECTORS; i++) {{
 *       float esp_pred = kan_forward(&TEST_INPUT[i * {KAN_IN}]);  // normalized
 *       float esp_km   = esp_pred * TARGET_RANGE + TARGET_MIN;
 *       float err      = esp_km - TEST_PRED_KM[i];   // vs PyTorch
 *       // If |err| < 0.5 km, quantization is acceptable
 *   }}
 */

#ifndef TEST_VECTORS_H
#define TEST_VECTORS_H

#define N_TEST_VECTORS {N_TEST_VECTORS}

""")

        # Test inputs [100, 128] float32 — stored as flat 1D array
        f.write(f"/* Test inputs: BiLSTM output [{N_TEST_VECTORS}][{KAN_IN}] stored flat as [{N_TEST_VECTORS * KAN_IN}] */\n")
        f.write(f"static const float TEST_INPUT[{N_TEST_VECTORS} * {KAN_IN}] = {{\n")
        for i in range(N_TEST_VECTORS):
            vals = ', '.join(f'{v:.6e}f' for v in bilstm_last_np[i])
            comma = ',' if i < N_TEST_VECTORS - 1 else ''
            f.write(f"    {vals}{comma}\n")
        f.write("};\n\n")

        # PyTorch predictions [100] float (km)
        f.write(f"/* PyTorch KAN+Linear predictions (km) [{N_TEST_VECTORS}] */\n")
        f.write(f"static const float TEST_PRED_KM[{N_TEST_VECTORS}] = {{\n")
        for i in range(0, N_TEST_VECTORS, 10):
            chunk = pred_km[i:i+10]
            vals = ', '.join(f'{v:.4f}f' for v in chunk)
            comma = ',' if i + 10 < N_TEST_VECTORS else ''
            f.write(f"    {vals}{comma}\n")
        f.write("};\n\n")

        # True values [100] float (km)
        f.write(f"/* True observed_rdr (km) [{N_TEST_VECTORS}] */\n")
        f.write(f"static const float TEST_TRUE_KM[{N_TEST_VECTORS}] = {{\n")
        for i in range(0, N_TEST_VECTORS, 10):
            chunk = true_km[i:i+10]
            vals = ', '.join(f'{v:.4f}f' for v in chunk)
            comma = ',' if i + 10 < N_TEST_VECTORS else ''
            f.write(f"    {vals}{comma}\n")
        f.write("};\n\n")

        f.write("#endif /* TEST_VECTORS_H */\n")

    tv_size = os.path.getsize(tv_path)
    print(f"  --> {tv_path}")
    print(f"      Size: {tv_size:,} bytes")

    # ===========================================================
    # Summary
    # ===========================================================
    total_int8_params = base_weight_q.size + scaled_spline_q.size + linear_weight_q.size
    total_float_params = linear_bias.size + grid[0].size  # bias + 1 row of grid
    total_bytes = total_int8_params * 1 + total_float_params * 4

    print(f"\n{'='*60}")
    print("EXPORT SUMMARY")
    print(f"{'='*60}")
    print(f"  KAN layer:       {KAN_IN} -> {KAN_OUT}")
    print(f"  Linear layer:    {KAN_OUT} -> 1")
    print(f"  Spline config:   grid_size={GRID_SIZE}, order={SPLINE_ORDER}")
    print(f"")
    print(f"  INT8 parameters: {total_int8_params:,} ({total_int8_params} bytes)")
    print(f"    base_weight:          {base_weight_q.size:>8,} ({base_weight_q.shape})")
    print(f"    scaled_spline_weight: {scaled_spline_q.size:>8,} ({scaled_spline_q.shape})")
    print(f"    linear_weight:        {linear_weight_q.size:>8,} ({linear_weight_q.shape})")
    print(f"")
    print(f"  Float parameters: {total_float_params} ({total_float_params * 4} bytes)")
    print(f"    linear_bias:          1")
    print(f"    grid (1 shared row):  {grid[0].size}")
    print(f"")
    print(f"  Total model size: {total_bytes:,} bytes ({total_bytes/1024:.1f} KB)")
    print(f"  Test vectors:     {N_TEST_VECTORS} samples")
    print(f"")
    print(f"  Output files:")
    print(f"    {header_path}")
    print(f"    {tv_path}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
