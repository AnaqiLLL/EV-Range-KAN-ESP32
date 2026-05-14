/**
 * mpu6050.c — Minimal MPU6050 I2C driver for ESP-IDF 5.x (new I2C master API)
 */

#include "mpu6050.h"
#include "esp_log.h"
#include <string.h>

static const char *TAG = "MPU6050";

/* MPU6050 Register Map */
#define REG_PWR_MGMT_1      0x6B
#define REG_SMPLRT_DIV       0x19
#define REG_CONFIG           0x1A
#define REG_GYRO_CONFIG      0x1B
#define REG_ACCEL_CONFIG     0x1C
#define REG_ACCEL_XOUT_H     0x3B
#define REG_WHO_AM_I         0x75

/* Sensitivity scale factors */
#define ACCEL_SCALE_2G       16384.0f   /* LSB/g for +-2g range */
#define GYRO_SCALE_250       131.0f     /* LSB/(deg/s) for +-250 range */

/* I2C device handle */
static i2c_master_dev_handle_t mpu_dev = NULL;

/* ---- Low-level I2C helpers ---- */

static esp_err_t mpu_write_reg(uint8_t reg, uint8_t val)
{
    uint8_t buf[2] = {reg, val};
    return i2c_master_transmit(mpu_dev, buf, 2, 100);
}

static esp_err_t mpu_read_reg(uint8_t reg, uint8_t *data, size_t len)
{
    return i2c_master_transmit_receive(mpu_dev, &reg, 1, data, len, 100);
}

/* ---- Public API ---- */

esp_err_t mpu6050_init(i2c_master_bus_handle_t bus)
{
    /* Add MPU6050 as device on the I2C bus */
    i2c_device_config_t dev_cfg = {
        .dev_addr_length = I2C_ADDR_BIT_LEN_7,
        .device_address  = MPU6050_ADDR,
        .scl_speed_hz    = 400000,
    };
    esp_err_t ret = i2c_master_bus_add_device(bus, &dev_cfg, &mpu_dev);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Failed to add MPU6050 device: %s", esp_err_to_name(ret));
        return ret;
    }

    /* Check WHO_AM_I (should be 0x68) */
    uint8_t who = 0;
    ret = mpu_read_reg(REG_WHO_AM_I, &who, 1);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "WHO_AM_I read failed");
        return ret;
    }
    ESP_LOGI(TAG, "WHO_AM_I = 0x%02X (expect 0x68)", who);
    if (who != 0x68) {
        ESP_LOGW(TAG, "Unexpected WHO_AM_I value!");
    }

    /* Wake up (clear sleep bit) */
    ret = mpu_write_reg(REG_PWR_MGMT_1, 0x00);
    if (ret != ESP_OK) return ret;

    /* Sample rate = 1kHz / (1 + SMPLRT_DIV) = 100 Hz */
    ret = mpu_write_reg(REG_SMPLRT_DIV, 9);
    if (ret != ESP_OK) return ret;

    /* DLPF config = 3 (44Hz accel, 42Hz gyro bandwidth) */
    ret = mpu_write_reg(REG_CONFIG, 3);
    if (ret != ESP_OK) return ret;

    /* Accel range = +-2g (AFS_SEL=0) */
    ret = mpu_write_reg(REG_ACCEL_CONFIG, 0x00);
    if (ret != ESP_OK) return ret;

    /* Gyro range = +-250 deg/s (FS_SEL=0) */
    ret = mpu_write_reg(REG_GYRO_CONFIG, 0x00);
    if (ret != ESP_OK) return ret;

    ESP_LOGI(TAG, "MPU6050 initialized (Accel +-2g, Gyro +-250dps, 100Hz)");
    return ESP_OK;
}

esp_err_t mpu6050_read_raw(int16_t *ax, int16_t *ay, int16_t *az,
                           int16_t *gx, int16_t *gy, int16_t *gz)
{
    /* Read 14 bytes starting from ACCEL_XOUT_H:
     * [AXH, AXL, AYH, AYL, AZH, AZL, TH, TL, GXH, GXL, GYH, GYL, GZH, GZL] */
    uint8_t buf[14];
    esp_err_t ret = mpu_read_reg(REG_ACCEL_XOUT_H, buf, 14);
    if (ret != ESP_OK) return ret;

    *ax = (int16_t)((buf[0]  << 8) | buf[1]);
    *ay = (int16_t)((buf[2]  << 8) | buf[3]);
    *az = (int16_t)((buf[4]  << 8) | buf[5]);
    /* buf[6..7] = temperature (skip) */
    *gx = (int16_t)((buf[8]  << 8) | buf[9]);
    *gy = (int16_t)((buf[10] << 8) | buf[11]);
    *gz = (int16_t)((buf[12] << 8) | buf[13]);

    return ESP_OK;
}

esp_err_t mpu6050_read_float(float *ax, float *ay, float *az,
                             float *gx, float *gy, float *gz)
{
    int16_t rax, ray, raz, rgx, rgy, rgz;
    esp_err_t ret = mpu6050_read_raw(&rax, &ray, &raz, &rgx, &rgy, &rgz);
    if (ret != ESP_OK) return ret;

    *ax = (float)rax / ACCEL_SCALE_2G;
    *ay = (float)ray / ACCEL_SCALE_2G;
    *az = (float)raz / ACCEL_SCALE_2G;
    *gx = (float)rgx / GYRO_SCALE_250;
    *gy = (float)rgy / GYRO_SCALE_250;
    *gz = (float)rgz / GYRO_SCALE_250;

    return ESP_OK;
}
