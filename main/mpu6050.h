/**
 * mpu6050.h — Minimal MPU6050 I2C driver for ESP-IDF 5.x
 */

#ifndef MPU6050_H
#define MPU6050_H

#include "driver/i2c_master.h"
#include "esp_err.h"

/* MPU6050 I2C address (AD0 = GND) */
#define MPU6050_ADDR    0x68

/**
 * Initialize MPU6050 sensor.
 * Wakes up device, sets accel +-2g, gyro +-250 deg/s.
 *
 * @param bus   I2C master bus handle (shared with OLED)
 * @return      ESP_OK on success
 */
esp_err_t mpu6050_init(i2c_master_bus_handle_t bus);

/**
 * Read raw 16-bit sensor values.
 *
 * @param ax,ay,az  Accelerometer raw values
 * @param gx,gy,gz  Gyroscope raw values
 * @return          ESP_OK on success
 */
esp_err_t mpu6050_read_raw(int16_t *ax, int16_t *ay, int16_t *az,
                           int16_t *gx, int16_t *gy, int16_t *gz);

/**
 * Read sensor values in physical units.
 *
 * @param ax,ay,az  Accelerometer in g
 * @param gx,gy,gz  Gyroscope in deg/s
 * @return          ESP_OK on success
 */
esp_err_t mpu6050_read_float(float *ax, float *ay, float *az,
                             float *gx, float *gy, float *gz);

#endif /* MPU6050_H */
