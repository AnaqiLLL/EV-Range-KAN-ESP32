# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

ESP32-S3 edge deployment demo of a KAN (Kolmogorov-Arnold Network) inference layer extracted from a BiLSTM-KAN model for EV range prediction. The KAN+Linear layers are INT8-quantized and run as a pure C forward pass on the MCU — no ML framework involved.

Only the KAN+Linear portion runs on the ESP32. BiLSTM outputs are pre-captured as test vectors for offline validation. The full BiLSTM-KAN training pipeline lives in the parent project (`D:\BaiduSyncdisk\...\Exp\`).

## Build & Flash

Requires **ESP-IDF 5.4** (installed at `D:\Program\frameworks\esp-idf-v5.4.4`).

**From ESP-IDF 5.4 CMD** (Start Menu shortcut):

```bat
cd D:\Embedded\ESP32\esp32_kan_demo
idf.py set-target esp32s3      # only needed once
idf.py build
idf.py -p COM5 flash monitor   # adjust COM port
```

**From a non-IDF shell** (e.g. Git Bash where `MSYSTEM` is set): use the wrapper `build_idf.bat`, or call `idf.py` via Python with `MSYSTEM` unset — ESP-IDF 5.4 refuses to run if `MSYSTEM` env var exists. The reliable pattern:

```python
env = os.environ.copy()
for k in ['MSYSTEM','MSYSTEM_CARCH','MINGW_PREFIX','SHELL','TERM']:
    env.pop(k, None)
subprocess.run([IDF_PYTHON, IDF_PY, 'build'], env=env, cwd=PROJECT_DIR)
```

**Target board**: ESP32-S3-DevKitC-1 (N8R8) — 8MB Flash QIO, 8MB Octal PSRAM, USB-Serial/JTAG on COM8.

## Architecture

### Inference Pipeline (what runs on ESP32)

```
float input[128]  (BiLSTM output, pre-captured in test_vectors.h)
       │
       ▼
  KANLinear(128 → 64):
    Path A: Σᵢ BASE_WEIGHT[j*128+i] * silu(x[i])              ← residual
    Path B: Σᵢ Σₖ SCALED_SPLINE_WEIGHT[(j*128+i)*8+k] * B3(x[i],k)  ← B-spline (≈0)
       │
       ▼
  Linear(64 → 1):  Σⱼ LINEAR_WEIGHT[j] * kan_out[j] + LINEAR_BIAS
       │
       ▼
  De-normalize:  km = normalized × 500.0
```

**KAN_SKIP_SPLINE=1**: Safe compile flag that disables the B-spline path entirely. The spline weights are ~zero (scale=1e-10), so this saves ~60% compute with negligible accuracy impact (< 0.001 km difference).

### Quantization

Symmetric per-tensor INT8: `real_value = int8_value × scale`. Three separate scales for base_weight, scaled_spline_weight, and linear_weight. Dequantization happens on-the-fly during forward pass.

### Three-Phase Demo (`main.c`)

| Phase       | Description                                                                                                                          |
| ----------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| **Phase 1** | Offline KAN validation: runs 100 test vectors, measures timing (~10.7 ms/inference), prints quantization error table. Always runs.   |
| **Phase 2** | Hardware test: reads MPU6050 at 10 Hz for 5 seconds, displays live accelerometer data on OLED. Skipped if I2C devices not connected. |
| **Phase 3** | Infinite demo loop: alternates between KAN prediction screen and live sensor screen every 5 seconds.                                 |

Hardware failures are **non-fatal** — the program degrades to inference-only mode.

### I2C Bus

Single bus on **GPIO1 (SDA) / GPIO2 (SCL)**, 400 kHz, internal pull-ups enabled. Two devices:

- MPU6050 at `0x68` (AD0=GND)
- SSD1315 OLED at `0x3C`

Uses ESP-IDF ≥5.2 new I2C master API (`i2c_new_master_bus`, `i2c_master_bus_add_device`).

## Weight Generation (scripts/)

Run from the **parent training project** directory (where `outputs/BiLSTM_KAN_best.pth` and `scaler.pkl` exist):

```bash
python scripts/export_kan_weights.py     # → main/kan_weights.h + main/test_vectors.h
python scripts/verify_c_inference.py     # optional: validates C logic in Python
```

`export_kan_weights.py` extracts KAN+Linear weights from the PyTorch model, fuses `spline_weight × spline_scaler`, INT8-quantizes, and generates C headers. `verify_c_inference.py` reimplements the exact C forward pass in Python to validate before flashing.

**All arrays in generated headers are 1D flat** (not multi-dimensional) to avoid `-Werror=missing-braces` with ESP-IDF's gcc. Access pattern: `BASE_WEIGHT[j * KAN_IN_DIM + i]`, `SCALED_SPLINE_WEIGHT[(j * KAN_IN_DIM + i) * N_SPLINE_COEFFS + k]`.

## Key Constants

```c
#define KAN_IN_DIM       128   // BiLSTM output size (64 hidden × 2 directions)
#define KAN_OUT_DIM      64
#define GRID_SIZE        5     // B-spline grid size
#define SPLINE_ORDER     3     // cubic B-splines
#define N_SPLINE_COEFFS  8     // grid_size + spline_order
#define N_GRID_POINTS    12    // grid_size + 2*spline_order + 1
```

Model size in Flash: **73,844 bytes (72.1 KB)**. Stack during inference: ~5 KB (with spline) or ~1 KB (without).

## Validated Performance

- **Quantization error**: max 0.035 km, mean 0.034 km (100/100 PASS)
- **Inference time**: 10.7 ms per sample on ESP32-S3 @ 160 MHz
- **Free heap**: 8.7 MB (with 8MB PSRAM)

## PC-Side Compilation

`kan_inference.c` can be compiled standalone for host validation:

```bash
gcc -O2 -o kan_test kan_inference.c -lm -DKAN_PC_TEST
./kan_test
```
