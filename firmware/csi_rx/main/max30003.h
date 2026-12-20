#pragma once
#include <stdint.h>
#include "esp_err.h"
/* Returns ESP_OK if a MAX30003 answers on SPI, configured for 512 sps, 40 V/V. */
esp_err_t max30003_init(void);
/* Reads up to max samples (18-bit, sign-extended). Returns count, or -1 on overflow. */
int max30003_read_fifo(int32_t *out, int max);
