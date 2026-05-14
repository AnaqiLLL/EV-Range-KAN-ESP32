/**
 * kan_inference.h
 * ===============
 * Pure C KAN inference engine for ESP32-S3.
 *
 * Implements KAN([128, 64]) + Linear(64, 1) forward pass:
 *   - B-spline basis computation (Cox-de Boor, order 3, grid_size 5)
 *   - SiLU residual path + Spline path
 *   - INT8 dequantization on-the-fly
 *   - Target de-normalization to km
 *
 * Compile flags:
 *   KAN_SKIP_SPLINE  - Skip B-spline path (spline weights ~0 in this model)
 *                      Reduces inference time ~60%, negligible accuracy impact.
 *
 * Stack usage: ~5 KB (with spline), ~1 KB (without spline)
 */

#ifndef KAN_INFERENCE_H
#define KAN_INFERENCE_H

#include <stdint.h>

/**
 * Initialize the KAN inference engine.
 * Currently a no-op, reserved for future use (e.g., PSRAM weight loading).
 */
void kan_init(void);

/**
 * Run KAN + Linear forward pass.
 *
 * @param input   128-dim float array (BiLSTM last-timestep output)
 * @return        Normalized prediction in [0, 1] range
 */
float kan_forward(const float input[128]);

/**
 * Run KAN forward pass and de-normalize to km.
 *
 * @param input   128-dim float array (BiLSTM last-timestep output)
 * @return        Predicted remaining driving range in km
 */
float kan_predict_km(const float input[128]);

/**
 * Offline validation: run all test vectors, compare with PyTorch outputs.
 * Prints detailed results to stdout (UART on ESP32).
 *
 * @return  Number of test vectors where |ESP32 - PyTorch| < threshold_km
 */
int kan_validate_offline(void);

/**
 * Compute cubic B-spline basis functions for a single input value.
 * Uses Cox-de Boor recursion with the model's fixed grid.
 *
 * @param x           Input value
 * @param basis_out   Output array of 8 basis function values (N_SPLINE_COEFFS)
 */
void kan_compute_bspline(float x, float basis_out[8]);

#endif /* KAN_INFERENCE_H */
