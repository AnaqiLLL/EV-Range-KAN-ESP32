/**
 * oled_ssd1315.h — Minimal SSD1315/SSD1306 OLED I2C driver for ESP-IDF 5.x
 *
 * Supports: 128x64 I2C OLED, text display with built-in 6x8 font.
 * SSD1315 is SSD1306-compatible for I2C mode.
 */

#ifndef OLED_SSD1315_H
#define OLED_SSD1315_H

#include "driver/i2c_master.h"
#include "esp_err.h"

/* SSD1315/SSD1306 I2C address (SA0=0, typical) */
#define OLED_ADDR   0x3C

/**
 * Initialize the OLED display.
 * @param bus   I2C master bus handle (shared with MPU6050)
 * @return      ESP_OK on success
 */
esp_err_t oled_init(i2c_master_bus_handle_t bus);

/**
 * Clear the entire display (all pixels off).
 */
void oled_clear(void);

/**
 * Set text cursor position.
 * @param row   Row 0-7 (each row is 8 pixels tall)
 * @param col   Column 0-20 (each character is 6 pixels wide)
 */
void oled_set_cursor(uint8_t row, uint8_t col);

/**
 * Print a null-terminated string at current cursor position.
 * Wraps to next line automatically.
 */
void oled_print_str(const char *str);

/**
 * Display a full-screen buffer (1024 bytes = 128x64/8).
 * Low-level function for custom graphics.
 */
void oled_display_buffer(const uint8_t *buf);

#endif /* OLED_SSD1315_H */
