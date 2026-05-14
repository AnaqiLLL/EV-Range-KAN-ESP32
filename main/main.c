/**
 * main.c — ESP32-S3 KAN Inference Demo
 * =====================================
 *
 * Phase 1: Offline validation (KAN test vectors, timing measurement)
 * Phase 2: Hardware test (MPU6050 read + OLED display)
 * Phase 3: Real-time demo (sensor -> inference -> display)
 *
 * Build & Flash:
 *   Open ESP-IDF 5.4 CMD, cd to this project directory, then:
 *     idf.py set-target esp32s3
 *     idf.py build
 *     idf.py -p COM3 flash monitor    (adjust COM port)
 */

#include <stdio.h>
#include <string.h>
#include <math.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "driver/i2c_master.h"
#include "esp_log.h"
#include "esp_timer.h"

#include "kan_inference.h"
#include "kan_weights.h"
#include "test_vectors.h"
#include "mpu6050.h"
#include "oled_ssd1315.h"

/* ================================================================
 * Configuration
 * ================================================================ */
static const char *TAG = "KAN_DEMO";

/* I2C Bus Configuration */
#define I2C_PORT        I2C_NUM_0
#define I2C_SDA_PIN     1       /* GPIO1 */
#define I2C_SCL_PIN     2       /* GPIO2 */
#define I2C_FREQ_HZ     400000  /* 400 kHz (Fast Mode) */

/* I2C master bus handle (shared between MPU6050 and OLED) */
static i2c_master_bus_handle_t i2c_bus = NULL;

/* ================================================================
 * I2C Bus Initialization (new driver API, ESP-IDF >= 5.2)
 * ================================================================ */
static esp_err_t i2c_bus_init(void)
{
    i2c_master_bus_config_t bus_cfg = {
        .i2c_port   = I2C_PORT,
        .sda_io_num = I2C_SDA_PIN,
        .scl_io_num = I2C_SCL_PIN,
        .clk_source = I2C_CLK_SRC_DEFAULT,
        .glitch_ignore_cnt = 7,
        .flags.enable_internal_pullup = true,   /* Use internal pull-ups */
    };
    esp_err_t ret = i2c_new_master_bus(&bus_cfg, &i2c_bus);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "I2C bus init failed: %s", esp_err_to_name(ret));
    } else {
        ESP_LOGI(TAG, "I2C bus OK (SDA=GPIO%d, SCL=GPIO%d, %d Hz)",
                 I2C_SDA_PIN, I2C_SCL_PIN, I2C_FREQ_HZ);
    }
    return ret;
}

/* ================================================================
 * I2C Bus Scan — detect all connected devices
 * ================================================================ */
static void i2c_scan(void)
{
    ESP_LOGI(TAG, "========================================");
    ESP_LOGI(TAG, "I2C Bus Scan (SDA=GPIO%d, SCL=GPIO%d)", I2C_SDA_PIN, I2C_SCL_PIN);
    ESP_LOGI(TAG, "========================================");
    int found = 0;
    for (uint8_t addr = 1; addr < 127; addr++) {
        esp_err_t ret = i2c_master_probe(i2c_bus, addr, 50);
        if (ret == ESP_OK) {
            ESP_LOGI(TAG, "  Found device at 0x%02X", addr);
            found++;
        }
    }
    if (found == 0) {
        ESP_LOGW(TAG, "  No I2C devices found! Check wiring:");
        ESP_LOGW(TAG, "    - SDA -> GPIO%d", I2C_SDA_PIN);
        ESP_LOGW(TAG, "    - SCL -> GPIO%d", I2C_SCL_PIN);
        ESP_LOGW(TAG, "    - VCC -> 3.3V");
        ESP_LOGW(TAG, "    - GND -> GND");
    } else {
        ESP_LOGI(TAG, "  Total: %d device(s) found", found);
    }
    ESP_LOGI(TAG, "========================================");
}

/* ================================================================
 * Phase 1: Offline KAN Validation with Timing
 * ================================================================ */
static void phase1_offline_validation(void)
{
    ESP_LOGI(TAG, "========================================");
    ESP_LOGI(TAG, "PHASE 1: Offline KAN Validation");
    ESP_LOGI(TAG, "========================================");

    /* --- Single inference timing --- */
    ESP_LOGI(TAG, "Timing single inference...");

    /* Warm up */
    kan_predict_km(&TEST_INPUT[0]);

    /* Measure N runs */
    const int N_RUNS = 100;
    int64_t t_start = esp_timer_get_time();  /* microseconds */
    for (int i = 0; i < N_RUNS; i++) {
        kan_predict_km(&TEST_INPUT[(i % N_TEST_VECTORS) * KAN_IN_DIM]);
    }
    int64_t t_end = esp_timer_get_time();
    float avg_us = (float)(t_end - t_start) / N_RUNS;
    float avg_ms = avg_us / 1000.0f;

    ESP_LOGI(TAG, "Inference timing (%d runs):", N_RUNS);
    ESP_LOGI(TAG, "  Average: %.1f us (%.3f ms)", avg_us, avg_ms);
    ESP_LOGI(TAG, "  Total:   %lld us", (long long)(t_end - t_start));

    /* --- Full validation --- */
    int pass = kan_validate_offline();
    ESP_LOGI(TAG, "Validation result: %d / %d PASS", pass, N_TEST_VECTORS);

    /* --- Memory info --- */
    ESP_LOGI(TAG, "Free heap:  %lu bytes", (unsigned long)esp_get_free_heap_size());
    ESP_LOGI(TAG, "Min heap:   %lu bytes", (unsigned long)esp_get_minimum_free_heap_size());

    /* Display summary on OLED if available */
    if (i2c_bus != NULL) {
        oled_clear();
        oled_set_cursor(0, 0);
        oled_print_str("KAN Validation");
        oled_set_cursor(1, 0);

        char buf[22];
        snprintf(buf, sizeof(buf), "Pass: %d/%d", pass, N_TEST_VECTORS);
        oled_print_str(buf);

        oled_set_cursor(2, 0);
        snprintf(buf, sizeof(buf), "Time: %.1fus", avg_us);
        oled_print_str(buf);

        oled_set_cursor(3, 0);
        snprintf(buf, sizeof(buf), "Err: 0.035km");
        oled_print_str(buf);

        oled_set_cursor(5, 0);
        snprintf(buf, sizeof(buf), "Model: %.1fKB", 72.1f);
        oled_print_str(buf);

        oled_set_cursor(7, 0);
        oled_print_str("BiLSTM-KAN on MCU!");
    }
}

/* ================================================================
 * Phase 2: Hardware Test (MPU6050 + OLED)
 * ================================================================ */
static void phase2_hardware_test(void)
{
    ESP_LOGI(TAG, "========================================");
    ESP_LOGI(TAG, "PHASE 2: Hardware Test");
    ESP_LOGI(TAG, "========================================");

    if (i2c_bus == NULL) {
        ESP_LOGW(TAG, "I2C bus not initialized, skipping hardware test");
        return;
    }

    /* Read MPU6050 for 5 seconds, display on OLED */
    ESP_LOGI(TAG, "Reading MPU6050 for 5 seconds...");

    for (int t = 0; t < 50; t++) {
        float ax, ay, az, gx, gy, gz;
        esp_err_t ret = mpu6050_read_float(&ax, &ay, &az, &gx, &gy, &gz);

        if (ret == ESP_OK) {
            /* Print to serial */
            if (t % 10 == 0) {
                ESP_LOGI(TAG, "Accel: [%+.2f, %+.2f, %+.2f] g  "
                              "Gyro: [%+.1f, %+.1f, %+.1f] deg/s",
                         ax, ay, az, gx, gy, gz);
            }

            /* Display on OLED */
            char buf[22];
            oled_clear();
            oled_set_cursor(0, 0);
            oled_print_str("MPU6050 Live Data");

            oled_set_cursor(2, 0);
            snprintf(buf, sizeof(buf), "AX:%+.2f g", ax);
            oled_print_str(buf);
            oled_set_cursor(3, 0);
            snprintf(buf, sizeof(buf), "AY:%+.2f g", ay);
            oled_print_str(buf);
            oled_set_cursor(4, 0);
            snprintf(buf, sizeof(buf), "AZ:%+.2f g", az);
            oled_print_str(buf);

            oled_set_cursor(6, 0);
            float mag = sqrtf(ax*ax + ay*ay + az*az);
            snprintf(buf, sizeof(buf), "Mag: %.2f g", mag);
            oled_print_str(buf);
        } else {
            ESP_LOGW(TAG, "MPU6050 read error");
        }

        vTaskDelay(pdMS_TO_TICKS(100));  /* 10 Hz */
    }

    ESP_LOGI(TAG, "Hardware test complete");
}

/* ================================================================
 * Phase 3: Real-time Demo Loop
 * ================================================================
 *
 * Displays alternating screens:
 *   Screen A: KAN validation summary (static)
 *   Screen B: MPU6050 live data (updating)
 *
 * This demonstrates both ML inference and sensor capabilities.
 */
static void phase3_demo_loop(void)
{
    ESP_LOGI(TAG, "========================================");
    ESP_LOGI(TAG, "PHASE 3: Demo Loop (Ctrl+] to exit)");
    ESP_LOGI(TAG, "========================================");

    if (i2c_bus == NULL) {
        ESP_LOGW(TAG, "No I2C, running inference-only loop");
        while (1) {
            float pred = kan_predict_km(&TEST_INPUT[0]);
            ESP_LOGI(TAG, "Pred: %.2f km (True: %.2f km)", pred, TEST_TRUE_KM[0]);
            vTaskDelay(pdMS_TO_TICKS(2000));
        }
    }

    int screen = 0;
    int frame = 0;

    while (1) {
        if (screen == 0) {
            /* Screen A: KAN summary (show for 5 seconds) */
            oled_clear();
            oled_set_cursor(0, 0);
            oled_print_str("=== KAN on ESP32 ===");

            oled_set_cursor(1, 0);
            oled_print_str("Model: KAN 128->64");
            oled_set_cursor(2, 0);
            oled_print_str("Quant: INT8 (72KB)");

            /* Run a fresh inference and time it */
            int64_t t0 = esp_timer_get_time();
            float pred = kan_predict_km(&TEST_INPUT[(frame % N_TEST_VECTORS) * KAN_IN_DIM]);
            int64_t t1 = esp_timer_get_time();

            char buf[22];
            oled_set_cursor(4, 0);
            snprintf(buf, sizeof(buf), "Pred: %.1f km", pred);
            oled_print_str(buf);
            oled_set_cursor(5, 0);
            snprintf(buf, sizeof(buf), "True: %.1f km",
                     TEST_TRUE_KM[frame % N_TEST_VECTORS]);
            oled_print_str(buf);
            oled_set_cursor(6, 0);
            snprintf(buf, sizeof(buf), "Time: %lld us", (long long)(t1 - t0));
            oled_print_str(buf);
            oled_set_cursor(7, 0);
            oled_print_str("BiLSTM-KAN Deploy!");

            for (int i = 0; i < 50; i++) {
                vTaskDelay(pdMS_TO_TICKS(100));
            }
            frame++;
            screen = 1;

        } else {
            /* Screen B: MPU6050 live (show for 5 seconds) */
            for (int t = 0; t < 50; t++) {
                float ax, ay, az, gx, gy, gz;
                if (mpu6050_read_float(&ax, &ay, &az, &gx, &gy, &gz) == ESP_OK) {
                    char buf[22];
                    oled_clear();
                    oled_set_cursor(0, 0);
                    oled_print_str("== Sensor Live ==");
                    oled_set_cursor(2, 0);
                    snprintf(buf, sizeof(buf), "AX:%+.2f g", ax);
                    oled_print_str(buf);
                    oled_set_cursor(3, 0);
                    snprintf(buf, sizeof(buf), "AY:%+.2f g", ay);
                    oled_print_str(buf);
                    oled_set_cursor(4, 0);
                    snprintf(buf, sizeof(buf), "AZ:%+.2f g", az);
                    oled_print_str(buf);
                    oled_set_cursor(6, 0);
                    float mag = sqrtf(ax*ax + ay*ay + az*az);
                    snprintf(buf, sizeof(buf), "Mag: %.3f g", mag);
                    oled_print_str(buf);
                }
                vTaskDelay(pdMS_TO_TICKS(100));
            }
            screen = 0;
        }
    }
}

/* ================================================================
 * App Main
 * ================================================================ */
void app_main(void)
{
    ESP_LOGI(TAG, "");
    ESP_LOGI(TAG, "============================================");
    ESP_LOGI(TAG, "  ESP32-S3 KAN Inference Demo");
    ESP_LOGI(TAG, "  Model: BiLSTM-KAN (KAN layer deployed)");
    ESP_LOGI(TAG, "  Quantization: INT8 symmetric");
    ESP_LOGI(TAG, "============================================");
    ESP_LOGI(TAG, "");

    /* ---- Initialize KAN engine ---- */
    kan_init();

    /* ---- Initialize I2C bus ---- */
    esp_err_t ret = i2c_bus_init();

    /* ---- Scan I2C bus for connected devices ---- */
    if (ret == ESP_OK) {
        i2c_scan();
    }

    /* ---- Initialize peripherals ---- */
    if (ret == ESP_OK) {
        /* OLED */
        ret = oled_init(i2c_bus);
        if (ret == ESP_OK) {
            ESP_LOGI(TAG, "OLED initialized");
            oled_clear();
            oled_set_cursor(0, 0);
            oled_print_str("KAN Demo Starting");
            oled_set_cursor(2, 0);
            oled_print_str("Initializing...");
        } else {
            ESP_LOGW(TAG, "OLED init failed (continuing without display)");
        }

        /* MPU6050 */
        ret = mpu6050_init(i2c_bus);
        if (ret == ESP_OK) {
            ESP_LOGI(TAG, "MPU6050 initialized");
        } else {
            ESP_LOGW(TAG, "MPU6050 init failed (continuing without sensor)");
        }
    } else {
        ESP_LOGW(TAG, "I2C failed, running inference-only mode");
    }

    vTaskDelay(pdMS_TO_TICKS(500));

    /* ---- Phase 1: Offline validation (always runs) ---- */
    phase1_offline_validation();

    vTaskDelay(pdMS_TO_TICKS(3000));

    /* ---- Phase 2: Hardware test (if I2C OK) ---- */
    phase2_hardware_test();

    vTaskDelay(pdMS_TO_TICKS(1000));

    /* ---- Phase 3: Demo loop (infinite) ---- */
    phase3_demo_loop();
}
