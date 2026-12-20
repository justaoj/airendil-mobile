/* Minimal MAX30003 driver (register values follow the datasheet and the
 * ProtoCentral reference driver). 512 sps, gain 40 V/V, HPF 0.5 Hz, LPF 40 Hz. */
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "driver/spi_master.h"
#include "esp_log.h"
#include "max30003.h"

#define PIN_SCLK 7
#define PIN_MISO 8
#define PIN_MOSI 9
#define PIN_CS   4

#define REG_STATUS    0x01
#define REG_MNGR_INT  0x04
#define REG_SW_RST    0x08
#define REG_SYNCH     0x09
#define REG_FIFO_RST  0x0A
#define REG_INFO      0x0F
#define REG_CNFG_GEN  0x10
#define REG_CNFG_CAL  0x12
#define REG_CNFG_EMUX 0x14
#define REG_CNFG_ECG  0x15
#define REG_ECG_FIFO  0x21

static spi_device_handle_t s_dev;

static void wr(uint8_t reg, uint32_t v)
{
    uint8_t tx[4] = {(uint8_t)(reg << 1), (uint8_t)(v >> 16), (uint8_t)(v >> 8), (uint8_t)v};
    spi_transaction_t t = {.length = 32, .tx_buffer = tx};
    spi_device_polling_transmit(s_dev, &t);
}

static uint32_t rd(uint8_t reg)
{
    uint8_t tx[4] = {(uint8_t)((reg << 1) | 1), 0, 0, 0}, rx[4] = {0};
    spi_transaction_t t = {.length = 32, .tx_buffer = tx, .rx_buffer = rx};
    spi_device_polling_transmit(s_dev, &t);
    return ((uint32_t)rx[1] << 16) | ((uint32_t)rx[2] << 8) | rx[3];
}

esp_err_t max30003_init(void)
{
    spi_bus_config_t bc = {.sclk_io_num = PIN_SCLK, .miso_io_num = PIN_MISO, .mosi_io_num = PIN_MOSI,
                           .quadwp_io_num = -1, .quadhd_io_num = -1, .max_transfer_sz = 16};
    if (spi_bus_initialize(SPI2_HOST, &bc, SPI_DMA_DISABLED) != ESP_OK) return ESP_FAIL;
    spi_device_interface_config_t dc = {.clock_speed_hz = 4000000, .mode = 0,
                                        .spics_io_num = PIN_CS, .queue_size = 2};
    if (spi_bus_add_device(SPI2_HOST, &dc, &s_dev) != ESP_OK) return ESP_FAIL;

    wr(REG_SW_RST, 0);
    vTaskDelay(pdMS_TO_TICKS(100));
    uint32_t info = rd(REG_INFO);
    if (((info >> 20) & 0xF) != 0x5) {
        ESP_LOGW("max30003", "INFO=0x%06lx, no device", (unsigned long)info);
        return ESP_ERR_NOT_FOUND;
    }
    wr(REG_CNFG_GEN, 0x081007);
    vTaskDelay(pdMS_TO_TICKS(10));
    wr(REG_CNFG_CAL, 0x720000);
    wr(REG_CNFG_EMUX, 0x0B0000);
    wr(REG_CNFG_ECG, 0x015000);   /* RATE=00 (512 sps), GAIN=40 V/V, DHPF=0.5 Hz, DLPF=40 Hz */
    wr(REG_MNGR_INT, 0x000004);
    wr(REG_SYNCH, 0);
    vTaskDelay(pdMS_TO_TICKS(10));
    wr(REG_FIFO_RST, 0);
    return ESP_OK;
}

int max30003_read_fifo(int32_t *out, int max)
{
    int n = 0;
    while (n < max) {
        uint32_t w = rd(REG_ECG_FIFO);
        uint32_t etag = (w >> 3) & 0x7;
        if (etag == 0x6) break;                       /* FIFO empty */
        if (etag == 0x7) { wr(REG_FIFO_RST, 0); return -1; }
        int32_t v = (int32_t)(w >> 6);                /* 18-bit two's complement */
        if (v & 0x20000) v -= 0x40000;
        out[n++] = v;
    }
    return n;
}
