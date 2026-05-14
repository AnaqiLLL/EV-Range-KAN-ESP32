# ESP32-S3 KAN Inference Demo

[中文版](#中文说明) | [English](#english)

---

<a id="english"></a>

## English

### What is this?

A real-time neural network inference demo running on an ESP32-S3 microcontroller. A **KAN (Kolmogorov-Arnold Network)** layer extracted from a BiLSTM-KAN model is INT8-quantized and deployed as a pure C forward pass — no ML framework needed.

The original model predicts **EV (Electric Vehicle) driving range** in kilometers. Only the KAN + Linear layers run on the MCU; BiLSTM outputs are pre-captured as test vectors for offline validation.

### Demo

The program runs three phases:

| Phase       | What it does                                                                                           |
| ----------- | ------------------------------------------------------------------------------------------------------ |
| **Phase 1** | Offline validation — runs 100 test vectors, measures inference timing, prints quantization error table |
| **Phase 2** | Hardware test — reads MPU6050 accelerometer for 5 seconds, displays live data on OLED                  |
| **Phase 3** | Infinite demo loop — alternates between KAN prediction screen and live sensor screen every 5 seconds   |

Hardware failures are non-fatal. If OLED or MPU6050 are not connected, the program degrades to inference-only mode.

<details>
<summary><b>Sample Serial Output (click to expand)</b></summary>

```
PHASE 1: Offline KAN Validation
Timing single inference...
Inference timing (100 runs):
  Average: 10693.8 us (10.694 ms)
  Total:   1069381 us

============================================================
  KAN Offline Validation (100 test vectors)
============================================================
  Mode: FULL (B-spline path enabled)
  Threshold: 1.00 km
------------------------------------------------------------
    ID   ESP32(km)  PyTorch(km)    True(km)     Err(km)
------------------------------------------------------------
     0      240.11      240.08      254.80     +0.0351 PASS
     1      239.98      239.94      254.70     +0.0351 PASS
     2      240.08      240.05      254.50     +0.0351 PASS
     3      240.20      240.17      254.20     +0.0352 PASS
     4      240.28      240.25      254.00     +0.0352 PASS
     5      240.14      240.10      253.70     +0.0351 PASS
     6      240.02      239.98      253.70     +0.0351 PASS
     7      239.90      239.86      253.70     +0.0351 PASS
     8      239.74      239.71      253.70     +0.0350 PASS
     9      239.63      239.60      253.60     +0.0350 PASS
   ... (showing first 10 and last 5) ...
    95      230.17      230.13      238.70     +0.0328 PASS
    96      230.17      230.13      238.50     +0.0328 PASS
    97      229.96      229.93      238.30     +0.0327 PASS
    98      229.67      229.64      238.20     +0.0326 PASS
    99      229.56      229.53      238.00     +0.0326 PASS
------------------------------------------------------------
  QUANTIZATION ERROR (ESP32 vs PyTorch):
    Max:    0.0352 km
    Mean:   0.0340 km
    Std:    0.0007 km
    Pass: 100 / 100 (threshold 1.00 km)

  PREDICTION ERROR (ESP32 vs True):
    Max MAE:     15.15 km
    Mean MAE:    11.93 km

  MODEL SIZE:
    Weights in Flash: 73844 bytes (72.1 KB)
    Stack (approx):   ~4908 bytes (with spline bases)
============================================================
Validation result: 100 / 100 PASS
Free heap:  8723828 bytes

PHASE 2: Hardware Test
Reading MPU6050 for 5 seconds...
Accel: [-0.25, -1.14, -0.15] g  Gyro: [+7.7, +23.1, +46.5] deg/s
Accel: [-0.71, -0.18, +0.62] g  Gyro: [-37.9, +61.7, -41.0] deg/s
Accel: [-0.95, +0.05, +0.67] g  Gyro: [-16.8, -37.2, +2.2] deg/s
Hardware test complete

PHASE 3: Demo Loop (Ctrl+] to exit)
```

</details>

### Performance

| Metric                          | Value                                   |
| ------------------------------- | --------------------------------------- |
| Inference time                  | **10.7 ms** per sample @ 160 MHz        |
| Quantization error (vs PyTorch) | max 0.035 km, mean 0.034 km             |
| Validation                      | **100/100 PASS** (threshold: 1.0 km)    |
| Model size in Flash             | **72.1 KB** (73,844 bytes)              |
| Stack usage                     | ~5 KB (with B-spline) / ~1 KB (without) |
| Free heap                       | 8.7 MB (with 8MB PSRAM)                 |

### Hardware

- **Board**: ESP32-S3-DevKitC-1 v1.1 (N8R8 — 8MB Flash, 8MB PSRAM)
- **OLED**: SSD1315/SSD1306 128×64, I2C address `0x3C`
- **IMU**: MPU6050 6-axis, I2C address `0x68` (AD0 → GND)
- **I2C Bus**: GPIO1 (SDA), GPIO2 (SCL), 400 kHz, internal pull-ups

#### Wiring

![Wiring Diagram](esp32_kan.png)

```
ESP32-S3       OLED          MPU6050
─────────────────────────────────────
3.3V    ──────  VCC    ──────  VCC
GND     ──────  GND    ──────  GND
GPIO1   ──────  SDA    ──────  SDA
GPIO2   ──────  SCL    ──────  SCL
                       ──────  AD0 → GND
```

### Inference Pipeline

```
float input[128]  (BiLSTM output, pre-captured)
       │
       ▼
  KANLinear(128 → 64):
    Path A: Σ BASE_WEIGHT * SiLU(x)           ← residual path
    Path B: Σ SPLINE_WEIGHT * B-spline(x)     ← spline path (≈0, skippable)
       │
       ▼
  Linear(64 → 1) + bias
       │
       ▼
  De-normalize: km = output × 500.0
```

All weights are INT8 symmetric per-tensor quantized. Dequantization happens on-the-fly during forward pass.

The B-spline path contributes < 0.001 km difference and can be disabled at compile time with `KAN_SKIP_SPLINE=1`, saving ~60% compute.

### Build & Flash

**Requirements**: [ESP-IDF 5.4](https://docs.espressif.com/projects/esp-idf/en/v5.4.4/esp32s3/get-started/)

**Step 1**: Generate weight headers (requires the trained PyTorch model):

```bash
# Run from the training project directory (where BiLSTM_KAN_best.pth exists)
python scripts/export_kan_weights.py    # → main/kan_weights.h + main/test_vectors.h
python scripts/verify_c_inference.py    # optional: validate C logic in Python
```

**Step 2**: Build and flash (from ESP-IDF 5.4 CMD):

```bash
cd esp32_kan_demo
idf.py set-target esp32s3      # first time only
idf.py build
idf.py -p COM10 flash monitor  # adjust COM port
```

### PC-Side Validation

The inference engine can be compiled standalone on a PC:

```bash
gcc -O2 -o kan_test main/kan_inference.c -lm -DKAN_PC_TEST
./kan_test
```

### Project Structure

```
esp32_kan_demo/
├── main/
│   ├── main.c              # App entry, 3-phase demo, I2C bus init + scan
│   ├── kan_inference.c/h   # KAN + Linear forward pass (pure C, no dependencies)
│   ├── kan_weights.h       # [generated] INT8 weights, grid, scales
│   ├── test_vectors.h      # [generated] 100 test inputs + expected outputs
│   ├── mpu6050.c/h         # MPU6050 I2C driver (ESP-IDF 5.x new master API)
│   ├── oled_ssd1315.c/h    # SSD1315/SSD1306 OLED I2C driver (128×64, 5×7 font)
│   └── CMakeLists.txt
├── scripts/
│   ├── export_kan_weights.py    # PyTorch → INT8 C headers pipeline
│   └── verify_c_inference.py    # Python reimplementation of C forward pass
├── CMakeLists.txt
├── sdkconfig.defaults
└── build_idf.bat           # Build wrapper for non-IDF shells
```

> `kan_weights.h` and `test_vectors.h` are gitignored (large generated files). Regenerate them with `export_kan_weights.py`.

### License

This project is provided as-is for educational and research purposes.

---

<a id="中文说明"></a>

## 中文说明

### 这是什么？

一个在 ESP32-S3 微控制器上运行的实时神经网络推理演示。从 BiLSTM-KAN 模型中提取 **KAN（Kolmogorov-Arnold 网络）** 层，进行 INT8 量化后部署为纯 C 前向传播——不依赖任何 ML 框架。

原始模型用于预测**电动汽车续航里程**（公里）。只有 KAN + Linear 层在 MCU 上运行；BiLSTM 的输出作为测试向量预先采集，用于离线验证。

### 演示流程

程序分三个阶段运行：

| 阶段        | 功能                                                          |
| ----------- | ------------------------------------------------------------- |
| **Phase 1** | 离线验证 — 运行 100 组测试向量，测量推理耗时，打印量化误差表  |
| **Phase 2** | 硬件测试 — 读取 MPU6050 加速度计 5 秒，在 OLED 上实时显示数据 |
| **Phase 3** | 无限演示循环 — 每 5 秒交替显示 KAN 预测画面和传感器实时画面   |

硬件故障不会导致程序终止。如果 OLED 或 MPU6050 未连接，程序自动降级为纯推理模式。

<details>
<summary><b>串口输出示例（点击展开）</b></summary>

```
PHASE 1: Offline KAN Validation
Timing single inference...
Inference timing (100 runs):
  Average: 10693.8 us (10.694 ms)
  Total:   1069381 us

============================================================
  KAN Offline Validation (100 test vectors)
============================================================
  Mode: FULL (B-spline path enabled)
  Threshold: 1.00 km
------------------------------------------------------------
    ID   ESP32(km)  PyTorch(km)    True(km)     Err(km)
------------------------------------------------------------
     0      240.11      240.08      254.80     +0.0351 PASS
     1      239.98      239.94      254.70     +0.0351 PASS
     2      240.08      240.05      254.50     +0.0351 PASS
     3      240.20      240.17      254.20     +0.0352 PASS
     4      240.28      240.25      254.00     +0.0352 PASS
   ... (100 vectors total, all PASS) ...
    99      229.56      229.53      238.00     +0.0326 PASS
------------------------------------------------------------
  QUANTIZATION ERROR (ESP32 vs PyTorch):
    Max:    0.0352 km
    Mean:   0.0340 km
    Pass: 100 / 100 (threshold 1.00 km)

  MODEL SIZE:
    Weights in Flash: 73844 bytes (72.1 KB)
============================================================
Validation result: 100 / 100 PASS
Free heap:  8723828 bytes

PHASE 2: Hardware Test
Reading MPU6050 for 5 seconds...
Accel: [-0.25, -1.14, -0.15] g  Gyro: [+7.7, +23.1, +46.5] deg/s
Hardware test complete

PHASE 3: Demo Loop (Ctrl+] to exit)
```

</details>

### 性能指标

| 指标                     | 数值                              |
| ------------------------ | --------------------------------- |
| 推理时间                 | **10.7 ms** / 样本 @ 160 MHz      |
| 量化误差（对比 PyTorch） | 最大 0.035 km，均值 0.034 km      |
| 验证结果                 | **100/100 通过**（阈值 1.0 km）   |
| 模型占用 Flash           | **72.1 KB**（73,844 字节）        |
| 栈占用                   | ~5 KB（含 B 样条）/ ~1 KB（不含） |
| 剩余堆内存               | 8.7 MB（含 8MB PSRAM）            |

### 硬件

- **开发板**：ESP32-S3-DevKitC-1 v1.1（N8R8 — 8MB Flash, 8MB PSRAM）
- **OLED**：SSD1315/SSD1306 128×64，I2C 地址 `0x3C`
- **惯性传感器**：MPU6050 六轴，I2C 地址 `0x68`（AD0 接地）
- **I2C 总线**：GPIO1（SDA），GPIO2（SCL），400 kHz，内部上拉

#### 接线

![接线图](esp32_kan.png)

```
ESP32-S3       OLED          MPU6050
─────────────────────────────────────
3.3V    ──────  VCC    ──────  VCC
GND     ──────  GND    ──────  GND
GPIO1   ──────  SDA    ──────  SDA
GPIO2   ──────  SCL    ──────  SCL
                       ──────  AD0 → GND
```

### 推理流程

```
float input[128]（BiLSTM 输出，预先采集）
       │
       ▼
  KANLinear(128 → 64):
    路径 A: Σ BASE_WEIGHT * SiLU(x)           ← 残差路径
    路径 B: Σ SPLINE_WEIGHT * B样条(x)         ← 样条路径（≈0，可跳过）
       │
       ▼
  Linear(64 → 1) + 偏置
       │
       ▼
  反归一化: km = output × 500.0
```

所有权重采用 INT8 对称逐张量量化，前向传播时实时反量化。

B 样条路径贡献 < 0.001 km 差异，可通过编译选项 `KAN_SKIP_SPLINE=1` 禁用，节省约 60% 计算量。

### 编译烧录

**环境要求**：[ESP-IDF 5.4](https://docs.espressif.com/projects/esp-idf/en/v5.4.4/esp32s3/get-started/)

**第一步**：生成权重头文件（需要训练好的 PyTorch 模型）：

```bash
# 在训练项目目录下运行（BiLSTM_KAN_best.pth 所在目录）
python scripts/export_kan_weights.py    # → main/kan_weights.h + main/test_vectors.h
python scripts/verify_c_inference.py    # 可选：在 Python 中验证 C 推理逻辑
```

**第二步**：编译烧录（在 ESP-IDF 5.4 CMD 中）：

```bash
cd esp32_kan_demo
idf.py set-target esp32s3      # 仅首次需要
idf.py build
idf.py -p COM10 flash monitor  # 根据实际调整 COM 口
```

### PC 端验证

推理引擎可以在 PC 上独立编译运行：

```bash
gcc -O2 -o kan_test main/kan_inference.c -lm -DKAN_PC_TEST
./kan_test
```

### 项目结构

```
esp32_kan_demo/
├── main/
│   ├── main.c              # 程序入口，三阶段演示，I2C 总线初始化 + 扫描
│   ├── kan_inference.c/h   # KAN + Linear 前向传播（纯 C，无外部依赖）
│   ├── kan_weights.h       # [自动生成] INT8 权重、网格、缩放因子
│   ├── test_vectors.h      # [自动生成] 100 组测试输入 + 预期输出
│   ├── mpu6050.c/h         # MPU6050 I2C 驱动（ESP-IDF 5.x 新版 master API）
│   ├── oled_ssd1315.c/h    # SSD1315/SSD1306 OLED I2C 驱动（128×64，5×7 字体）
│   └── CMakeLists.txt
├── scripts/
│   ├── export_kan_weights.py    # PyTorch → INT8 C 头文件生成流水线
│   └── verify_c_inference.py    # C 前向传播的 Python 复现验证
├── CMakeLists.txt
├── sdkconfig.defaults
└── build_idf.bat           # 非 IDF 终端的编译包装脚本
```

> `kan_weights.h` 和 `test_vectors.h` 已加入 gitignore（大文件）。使用 `export_kan_weights.py` 重新生成。

### 许可证

本项目仅供教育和研究用途。
