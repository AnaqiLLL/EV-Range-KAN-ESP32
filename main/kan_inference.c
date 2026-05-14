/**
 * kan_inference.c
 * ===============
 * Pure C KAN inference engine — no ML framework dependency.
 *
 * Faithfully reproduces the EfficientKAN forward pass:
 *   output[j] = SUM_i( base_weight[j][i] * silu(x[i]) )           // residual
 *             + SUM_i( SUM_k( scaled_spline_w[j][i][k] * B3(x[i],k) ) )  // spline
 *
 * Then: Linear(64->1) + de-normalization -> km.
 *
 * Quantization: symmetric per-tensor INT8.
 *   real_value = (float)int8_value * scale
 *
 * B-spline: Cox-de Boor recursion, order 3, 12 knot points (shared grid).
 *
 * Build for PC validation:
 *   gcc -O2 -o kan_test kan_inference.c -lm -DKAN_PC_TEST
 *
 * Build for ESP32 (via ESP-IDF CMake):
 *   Included automatically by main/CMakeLists.txt
 */

#include "kan_inference.h"
#include "kan_weights.h"
#include "test_vectors.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

/* ================================================================
 * Configuration
 * ================================================================ */

/* Set to 1 to skip B-spline path (weights are ~0 in this model).
 * Reduces computation by ~60% with negligible accuracy impact.
 * Set to 0 for full faithful reproduction of PyTorch forward pass. */
#ifndef KAN_SKIP_SPLINE
#define KAN_SKIP_SPLINE 0
#endif

/* Threshold for offline validation: if |ESP32 - PyTorch| < this, it's a pass */
#define VALIDATION_THRESHOLD_KM  1.0f

/* ================================================================
 * Math helpers
 * ================================================================ */

/**
 * SiLU activation: silu(x) = x * sigmoid(x) = x / (1 + exp(-x))
 */
static inline float silu_f(float x)
{
    return x / (1.0f + expf(-x));
}

/**
 * Absolute value (avoid pulling in fabs for embedded).
 */
static inline float absf(float x)
{
    return x >= 0.0f ? x : -x;
}

/* ================================================================
 * B-Spline Basis Computation
 * ================================================================
 *
 * Implements the Cox-de Boor recursion for cubic B-splines (order 3).
 *
 * Grid: 12 knot points (shared across all 128 input dimensions).
 *   [-2.2, -1.8, -1.4, -1.0, -0.6, -0.2, 0.2, 0.6, 1.0, 1.4, 1.8, 2.2]
 *
 * Recursion:
 *   N_{i,0}(x) = 1  if grid[i] <= x < grid[i+1],  else 0
 *   N_{i,p}(x) = (x - grid[i]) / (grid[i+p] - grid[i]) * N_{i,p-1}(x)
 *              + (grid[i+p+1] - x) / (grid[i+p+1] - grid[i+1]) * N_{i+1,p-1}(x)
 *
 * With the convention that 0/0 = 0 (handled by checking denominator).
 *
 * Steps:
 *   order 0 -> 11 basis functions  (from 12 grid intervals)
 *   order 1 -> 10 basis functions
 *   order 2 ->  9 basis functions
 *   order 3 ->  8 basis functions  = N_SPLINE_COEFFS
 */
void kan_compute_bspline(float x, float basis_out[N_SPLINE_COEFFS])
{
    /* Grid knot points (shared across all input dims) */
    const float *g = GRID;

    /* Working buffers: alternate between buf_a and buf_b.
     * Max size = 11 (order-0 basis functions). */
    float buf_a[11];
    float buf_b[11];
    float *cur_buf  = buf_a;
    float *next_buf = buf_b;

    /* --- Order 0: 11 indicator functions --- */
    int n = N_GRID_POINTS - 1;  /* 11 */
    for (int i = 0; i < n; i++) {
        cur_buf[i] = (x >= g[i] && x < g[i + 1]) ? 1.0f : 0.0f;
    }

    /* --- Orders 1, 2, 3 (Cox-de Boor recursion) --- */
    for (int k = 1; k <= SPLINE_ORDER; k++) {
        int n_new = n - 1;

        for (int i = 0; i < n_new; i++) {
            float left_denom  = g[i + k] - g[i];
            float right_denom = g[i + k + 1] - g[i + 1];

            float left  = 0.0f;
            float right = 0.0f;

            if (left_denom > 1e-7f) {
                left = (x - g[i]) / left_denom * cur_buf[i];
            }
            if (right_denom > 1e-7f) {
                right = (g[i + k + 1] - x) / right_denom * cur_buf[i + 1];
            }

            next_buf[i] = left + right;
        }

        /* Swap buffers */
        float *tmp = cur_buf;
        cur_buf  = next_buf;
        next_buf = tmp;
        n = n_new;
    }

    /* Copy final 8 basis values to output */
    for (int i = 0; i < N_SPLINE_COEFFS; i++) {
        basis_out[i] = cur_buf[i];
    }
}

/* ================================================================
 * KAN Initialization
 * ================================================================ */
void kan_init(void)
{
    /* Currently no-op. Weights are compiled into Flash as static const.
     * Future use: load weights from PSRAM, initialize lookup tables, etc. */
}

/* ================================================================
 * KAN + Linear Forward Pass
 * ================================================================
 *
 * Architecture (matching PyTorch exactly):
 *
 *   input[128]
 *       |
 *       v
 *   KANLinear(128 -> 64):
 *     Path A (residual): out[j] = SUM_i( base_weight[j][i] * silu(input[i]) )
 *     Path B (spline):   out[j] += SUM_i( SUM_k( scaled_spline_w[j][i][k] * B3(input[i], k) ) )
 *       |
 *       v
 *   kan_out[64]
 *       |
 *       v
 *   Linear(64 -> 1):
 *     result = SUM_j( linear_weight[0][j] * kan_out[j] ) + linear_bias[0]
 *       |
 *       v
 *   normalized prediction (float, in [0, 1] range)
 */
float kan_forward(const float input[KAN_IN_DIM])
{
    /* ---- Step 1: Compute SiLU activations ---- */
    float silu_vals[KAN_IN_DIM];
    for (int i = 0; i < KAN_IN_DIM; i++) {
        silu_vals[i] = silu_f(input[i]);
    }

    /* ---- Step 2: KAN layer ---- */
    float kan_out[KAN_OUT_DIM];

    /* Path A: Residual (SiLU + base_weight linear) */
    for (int j = 0; j < KAN_OUT_DIM; j++) {
        float sum = 0.0f;
        for (int i = 0; i < KAN_IN_DIM; i++) {
            sum += (float)BASE_WEIGHT[j * KAN_IN_DIM + i] * silu_vals[i];
        }
        kan_out[j] = sum * BASE_WEIGHT_SCALE;
    }

#if !KAN_SKIP_SPLINE
    /* Path B: B-spline activation */
    {
        /* Precompute all B-spline bases: [128][8] */
        float all_bases[KAN_IN_DIM][N_SPLINE_COEFFS];
        for (int i = 0; i < KAN_IN_DIM; i++) {
            kan_compute_bspline(input[i], all_bases[i]);
        }

        /* Accumulate spline contributions */
        for (int j = 0; j < KAN_OUT_DIM; j++) {
            float spline_sum = 0.0f;
            for (int i = 0; i < KAN_IN_DIM; i++) {
                for (int k = 0; k < N_SPLINE_COEFFS; k++) {
                    spline_sum += (float)SCALED_SPLINE_WEIGHT[(j * KAN_IN_DIM + i) * N_SPLINE_COEFFS + k]
                                  * all_bases[i][k];
                }
            }
            kan_out[j] += spline_sum * SCALED_SPLINE_WEIGHT_SCALE;
        }
    }
#endif /* !KAN_SKIP_SPLINE */

    /* ---- Step 3: Linear output layer (64 -> 1) ---- */
    float result = 0.0f;
    for (int j = 0; j < KAN_OUT_DIM; j++) {
        result += (float)LINEAR_WEIGHT[j] * kan_out[j];
    }
    result = result * LINEAR_WEIGHT_SCALE + LINEAR_BIAS[0];

    return result;
}

/* ================================================================
 * KAN Predict (de-normalized to km)
 * ================================================================ */
float kan_predict_km(const float input[KAN_IN_DIM])
{
    float norm_pred = kan_forward(input);
    return norm_pred * TARGET_RANGE + TARGET_MIN;
}

/* ================================================================
 * Offline Validation Against PyTorch
 * ================================================================
 *
 * Runs N_TEST_VECTORS test samples through the C inference engine
 * and compares with PyTorch predictions stored in test_vectors.h.
 *
 * Reports:
 *   - Per-sample: ESP32 pred vs PyTorch pred vs True value (km)
 *   - Aggregate: max/mean/std quantization error, pass rate
 */
int kan_validate_offline(void)
{
    printf("\n");
    printf("============================================================\n");
    printf("  KAN Offline Validation (%d test vectors)\n", N_TEST_VECTORS);
    printf("============================================================\n");
#if KAN_SKIP_SPLINE
    printf("  Mode: SKIP_SPLINE (B-spline path disabled)\n");
#else
    printf("  Mode: FULL (B-spline path enabled)\n");
#endif
    printf("  Threshold: %.2f km\n", VALIDATION_THRESHOLD_KM);
    printf("------------------------------------------------------------\n");
    printf("  %4s  %10s  %10s  %10s  %10s\n",
           "ID", "ESP32(km)", "PyTorch(km)", "True(km)", "Err(km)");
    printf("------------------------------------------------------------\n");

    int pass_count = 0;
    float max_err = 0.0f;
    float sum_err = 0.0f;
    float sum_err_sq = 0.0f;

    /* Also track error vs true value */
    float max_err_vs_true = 0.0f;
    float sum_err_vs_true = 0.0f;

    for (int i = 0; i < N_TEST_VECTORS; i++) {
        /* Run C inference */
        float esp_km = kan_predict_km(&TEST_INPUT[i * KAN_IN_DIM]);

        /* Quantization error (vs PyTorch) */
        float err = esp_km - TEST_PRED_KM[i];
        float abs_err = absf(err);

        /* Prediction error (vs true value) */
        float err_vs_true = esp_km - TEST_TRUE_KM[i];

        /* Statistics */
        if (abs_err > max_err) max_err = abs_err;
        sum_err += abs_err;
        sum_err_sq += abs_err * abs_err;

        float abs_err_true = absf(err_vs_true);
        if (abs_err_true > max_err_vs_true) max_err_vs_true = abs_err_true;
        sum_err_vs_true += abs_err_true;

        if (abs_err < VALIDATION_THRESHOLD_KM) {
            pass_count++;
        }

        /* Print first 10, last 5, and any failures */
        if (i < 10 || i >= N_TEST_VECTORS - 5 || abs_err >= VALIDATION_THRESHOLD_KM) {
            printf("  %4d  %10.2f  %10.2f  %10.2f  %+10.4f %s\n",
                   i, esp_km, TEST_PRED_KM[i], TEST_TRUE_KM[i], err,
                   (abs_err < VALIDATION_THRESHOLD_KM) ? "PASS" : "FAIL");
        } else if (i == 10) {
            printf("   ... (showing first 10 and last 5) ...\n");
        }
    }

    /* Aggregate stats */
    float mean_err = sum_err / N_TEST_VECTORS;
    float mean_err_sq = sum_err_sq / N_TEST_VECTORS;
    float std_err = sqrtf(mean_err_sq - mean_err * mean_err);

    float mean_err_true = sum_err_vs_true / N_TEST_VECTORS;

    printf("------------------------------------------------------------\n");
    printf("  QUANTIZATION ERROR (ESP32 vs PyTorch):\n");
    printf("    Max:  %8.4f km\n", max_err);
    printf("    Mean: %8.4f km\n", mean_err);
    printf("    Std:  %8.4f km\n", std_err);
    printf("    Pass: %d / %d (threshold %.2f km)\n",
           pass_count, N_TEST_VECTORS, VALIDATION_THRESHOLD_KM);
    printf("\n");
    printf("  PREDICTION ERROR (ESP32 vs True):\n");
    printf("    Max MAE:  %8.2f km\n", max_err_vs_true);
    printf("    Mean MAE: %8.2f km\n", mean_err_true);
    printf("\n");

    /* Memory usage estimate */
    int weight_bytes = sizeof(BASE_WEIGHT)
                     + sizeof(SCALED_SPLINE_WEIGHT)
                     + sizeof(LINEAR_WEIGHT)
                     + sizeof(LINEAR_BIAS)
                     + sizeof(GRID);
    printf("  MODEL SIZE:\n");
    printf("    Weights in Flash: %d bytes (%.1f KB)\n",
           weight_bytes, weight_bytes / 1024.0f);
#if KAN_SKIP_SPLINE
    printf("    Stack (approx):   ~%d bytes (spline skipped)\n",
           (int)(sizeof(float) * (KAN_IN_DIM + KAN_OUT_DIM + 1)));
#else
    printf("    Stack (approx):   ~%d bytes (with spline bases)\n",
           (int)(sizeof(float) * (KAN_IN_DIM + KAN_OUT_DIM + KAN_IN_DIM * N_SPLINE_COEFFS + 11)));
#endif

    printf("============================================================\n");

    return pass_count;
}


/* ================================================================
 * PC Test Main (compile with -DKAN_PC_TEST)
 * ================================================================
 *
 * Build:  gcc -O2 -o kan_test kan_inference.c -lm -DKAN_PC_TEST
 * Run:    ./kan_test
 */
#ifdef KAN_PC_TEST
int main(void)
{
    printf("KAN Inference Engine - PC Validation\n");
    printf("====================================\n");
    printf("Model: KAN([%d, %d]) + Linear(%d, 1)\n",
           KAN_IN_DIM, KAN_OUT_DIM, KAN_OUT_DIM);
    printf("Spline: grid_size=%d, order=%d, coeffs=%d\n",
           GRID_SIZE, SPLINE_ORDER, N_SPLINE_COEFFS);
    printf("Grid: %d points, shared=%d\n", N_GRID_POINTS, GRID_SHARED);

    /* Print grid values */
    printf("\nGrid knots: [");
    for (int i = 0; i < N_GRID_POINTS; i++) {
        printf("%.2f%s", GRID[i], i < N_GRID_POINTS - 1 ? ", " : "");
    }
    printf("]\n");

    /* Quick sanity check: B-spline basis for x = 0.0 */
    printf("\nB-spline basis at x=0.0:\n  ");
    float basis[N_SPLINE_COEFFS];
    kan_compute_bspline(0.0f, basis);
    float basis_sum = 0;
    for (int k = 0; k < N_SPLINE_COEFFS; k++) {
        printf("B_%d=%.4f  ", k, basis[k]);
        basis_sum += basis[k];
    }
    printf("\n  Sum = %.6f (should be ~1.0)\n", basis_sum);

    /* B-spline at boundary */
    printf("\nB-spline basis at x=-1.0 (grid point):\n  ");
    kan_compute_bspline(-1.0f, basis);
    basis_sum = 0;
    for (int k = 0; k < N_SPLINE_COEFFS; k++) {
        printf("B_%d=%.4f  ", k, basis[k]);
        basis_sum += basis[k];
    }
    printf("\n  Sum = %.6f (should be ~1.0)\n", basis_sum);

    /* Single sample test */
    printf("\nSingle sample inference test:\n");
    float pred = kan_predict_km(&TEST_INPUT[0]);
    printf("  ESP32:   %.2f km\n", pred);
    printf("  PyTorch: %.2f km\n", TEST_PRED_KM[0]);
    printf("  True:    %.2f km\n", TEST_TRUE_KM[0]);
    printf("  Quant error: %.4f km\n", pred - TEST_PRED_KM[0]);

    /* Full validation */
    kan_validate_offline();

    return 0;
}
#endif /* KAN_PC_TEST */
