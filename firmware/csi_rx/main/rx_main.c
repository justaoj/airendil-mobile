/*
 * AIRENDIL Mobile - CSI receiver (ESP32-S3-DevKitC-1U; XIAO ESP32-S3 via board.h).
 * Captures CSI of the TX board's ESP-NOW frames and streams binary frames
 * (see ../../common/airendil_proto.h) over the native USB port (DevKitC: the port
 * labelled "USB", not "UART") to the phone
 * or laptop. Ground truth comes from an Apple Watch (see the guide), so nothing
 * else is wired to this board. Optional, off by default: MAX30003 ECG on SPI
 * (set AIRENDIL_ECG to 1) and a SYNC input pin (D0/GPIO1, 3.3 V logic).
 *
 * LED: green while CSI arrives (> 50 packets/s), red otherwise.
 * Pins if AIRENDIL_ECG=1 (XIAO pin names; on the DevKitC use the same GPIO numbers):
 *   MAX30003  SCLK D8/GPIO7, MISO D9/GPIO8, MOSI D10/GPIO9, CSB D3/GPIO4, 3V3, GND
 *   Debug log UART0 TX = D6/GPIO43 (115200), not needed in normal use
 */
#include <string.h>
#include <stdio.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "esp_wifi.h"
#include "esp_now.h"
#include "esp_event.h"
#include "esp_timer.h"
#include "esp_log.h"
#include "nvs_flash.h"
#include "driver/gpio.h"
#include "driver/usb_serial_jtag.h"
#include "airendil_proto.h"
#include "max30003.h"
#include "board.h"
#include "esp_csi_gain_ctrl.h"

#ifndef AIRENDIL_ECG
#define AIRENDIL_ECG 0        /* 1 = probe a MAX30003 on SPI at boot */
#endif

#ifndef AIR_FORCE_GAIN
#define AIR_FORCE_GAIN 0      /* 1 = also force the gain (caused packet loss and a USB drop on DevKitC-1U); 0 = compensate per packet */
#endif

/* ---- settings: must match csi_tx ---- */
#define WIFI_CHANNEL  6
#define SYNC_GPIO     1
static const uint8_t TX_MAC[6] = {0x1a, 0x00, 0x00, 0x00, 0x00, 0x01};

#define CSI_MAX 384
typedef struct {
    air_csi_hdr_t h;
    int8_t buf[CSI_MAX];
} csi_item_t;

static const char *TAG __attribute__((unused)) = "air_rx";
static QueueHandle_t s_csi_q, s_sync_q;
static SemaphoreHandle_t s_tx_lock;
static volatile uint32_t s_csi_cnt, s_ecg_cnt, s_dropped, s_qfull, s_edge_idx;
static bool s_ecg_ok;
static uint32_t s_gain_n;
static volatile bool s_gain_locked, s_gain_logged;
static uint8_t s_agc_base;
static int8_t s_fft_base;

/* ---------- framing ---------- */
static void send_frame(uint8_t type, const void *a, uint16_t na, const void *b, uint16_t nb)
{
    uint8_t head[5] = {AIR_MAGIC0, AIR_MAGIC1, type, 0, 0};
    uint16_t len = na + nb;
    head[3] = len & 0xff;
    head[4] = len >> 8;
    uint16_t crc = air_crc16(head + 2, 3, 0xFFFF);
    if (na) crc = air_crc16(a, na, crc);
    if (nb) crc = air_crc16(b, nb, crc);
    uint8_t tail[2] = {crc & 0xff, crc >> 8};

    xSemaphoreTake(s_tx_lock, portMAX_DELAY);
    int w = usb_serial_jtag_write_bytes(head, 5, pdMS_TO_TICKS(2));
    if (w == 5) {
        if (na) w = usb_serial_jtag_write_bytes(a, na, pdMS_TO_TICKS(5));
        if (nb) w = usb_serial_jtag_write_bytes(b, nb, pdMS_TO_TICKS(5));
        usb_serial_jtag_write_bytes(tail, 2, pdMS_TO_TICKS(2));
    } else {
        s_dropped++;          /* host not reading: frame skipped */
    }
    xSemaphoreGive(s_tx_lock);
}

static void send_log(const char *s) { send_frame(AIR_T_LOG, s, strlen(s), NULL, 0); }

/* ---------- CSI ---------- */
static void csi_cb(void *ctx, wifi_csi_info_t *info)
{
    if (!info || !info->buf || memcmp(info->mac, TX_MAC, 6) != 0) return;
    csi_item_t it;
    it.h.t_us = esp_timer_get_time();
    it.h.rx_ts = info->rx_ctrl.timestamp;
    it.h.rssi = info->rx_ctrl.rssi;
    it.h.noise_floor = info->rx_ctrl.noise_floor;
    it.h.channel = info->rx_ctrl.channel;
    it.h.flags = (info->first_word_invalid ? 1 : 0) | (info->rx_ctrl.sig_mode ? 2 : 0);
    it.h.seq = info->rx_seq;
    /* prefer the TX's own sequence number carried after "AIRD" */
    if (info->payload && info->payload_len >= 8) {
        for (int i = 0; i + 8 <= info->payload_len; i++) {
            if (memcmp(info->payload + i, "AIRD", 4) == 0) {
                uint32_t s;
                memcpy(&s, info->payload + i + 4, 4);
                it.h.seq = (uint16_t)s;
                break;
            }
        }
    }
    uint16_t n = info->len > CSI_MAX ? CSI_MAX : info->len;
    it.h.n = n;
    memcpy(it.buf, info->buf, n);

    /* Receiver gain: the ESP32 AGC changes gain packet by packet, which scales the
     * whole CSI vector and buries small chest motion. Record 100 packets, lock the
     * gain at their baseline (esp_csi_gain_ctrl), and compensate any packet whose
     * gain still differs. */
    uint8_t agc = 0;
    int8_t fft = 0;
    esp_csi_gain_ctrl_get_rx_gain(&info->rx_ctrl, &agc, &fft);
    if (s_gain_n < 100) {
        esp_csi_gain_ctrl_record_rx_gain(agc, fft);
        s_gain_n++;
    } else if (!s_gain_locked) {
        if (esp_csi_gain_ctrl_get_rx_gain_baseline(&s_agc_base, &s_fft_base) == ESP_OK) {
#if AIR_FORCE_GAIN
            esp_csi_gain_ctrl_set_rx_force_gain(s_agc_base, s_fft_base);
#endif
            s_gain_locked = true;
        }
    }
    float comp = 1.0f;
    if (s_gain_locked)
        esp_csi_gain_ctrl_compensate_rx_gain(it.buf, n, false, &comp, agc, fft);
    it.h.flags |= s_gain_locked ? 4 : 0;          /* bit2: gain locked/compensated */
    if (xQueueSend(s_csi_q, &it, 0) != pdTRUE) s_qfull++;
}

static void csi_task(void *arg)
{
    csi_item_t it;
    for (;;) {
        if (xQueueReceive(s_csi_q, &it, portMAX_DELAY) == pdTRUE) {
            send_frame(AIR_T_CSI, &it.h, sizeof it.h, it.buf, it.h.n);
            s_csi_cnt++;
        }
    }
}

/* ---------- ECG ---------- */
static void ecg_task(void *arg)
{
    int32_t s[32];
    uint32_t idx = 0;
    for (;;) {
        vTaskDelay(pdMS_TO_TICKS(10));
        int n = max30003_read_fifo(s, 32);
        if (n < 0) { send_log("ECG FIFO overflow -> reset"); continue; }
        if (n == 0) continue;
        air_ecg_hdr_t h = {.t_us = esp_timer_get_time(), .first_idx = idx, .count = (uint8_t)n};
        send_frame(AIR_T_ECG, &h, sizeof h, s, n * 4);
        idx += n;
        s_ecg_cnt += n;
    }
}

/* ---------- SYNC pin (Pi rig fallback) ---------- */
static void IRAM_ATTR sync_isr(void *arg)
{
    air_sync_t e = {.t_us = esp_timer_get_time(), .edge_idx = s_edge_idx++,
                    .level = (uint8_t)gpio_get_level(SYNC_GPIO)};
    BaseType_t hp = pdFALSE;
    xQueueSendFromISR(s_sync_q, &e, &hp);
    if (hp) portYIELD_FROM_ISR();
}

static void status_task(void *arg)
{
    uint32_t lc = 0, le = 0, tick = 0;
    air_sync_t e;
    for (;;) {
        while (xQueueReceive(s_sync_q, &e, pdMS_TO_TICKS(50)) == pdTRUE)
            send_frame(AIR_T_SYNC, &e, sizeof e, NULL, 0);
        if (s_gain_locked && !s_gain_logged) {
            char m[64];
            snprintf(m, sizeof m, "RX gain locked: agc=%u fft=%d", s_agc_base, s_fft_base);
            send_log(m);
            s_gain_logged = true;
        }
        if (++tick % 20) continue;                       /* ~1 s */
        uint32_t c = s_csi_cnt, g = s_ecg_cnt;
        air_hello_t h = {.role = 1, .fw = AIR_FW_VERSION, .channel = WIFI_CHANNEL,
                         .ecg_present = s_ecg_ok, .csi_rate = (uint16_t)(c - lc),
                         .ecg_rate = (uint16_t)(g - le), .dropped = s_dropped + s_qfull};
        send_frame(AIR_T_HELLO, &h, sizeof h, NULL, 0);
        if ((c - lc) > 50) board_led_set(0, 24, 0); else board_led_set(24, 0, 0);
        lc = c; le = g;
    }
}

void app_main(void)
{
    esp_err_t r = nvs_flash_init();
    if (r == ESP_ERR_NVS_NO_FREE_PAGES || r == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        nvs_flash_erase();
        nvs_flash_init();
    }
    board_led_init();
    board_led_set(24, 0, 0);

    usb_serial_jtag_driver_config_t uc = {.tx_buffer_size = 16384, .rx_buffer_size = 256};
    ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&uc));
    s_tx_lock = xSemaphoreCreateMutex();
    s_csi_q = xQueueCreate(64, sizeof(csi_item_t));
    s_sync_q = xQueueCreate(32, sizeof(air_sync_t));

#if AIRENDIL_ECG
    s_ecg_ok = max30003_init() == ESP_OK;
    ESP_LOGI(TAG, "MAX30003 %s", s_ecg_ok ? "found" : "not found");
#else
    s_ecg_ok = false;
#endif

    gpio_config_t sc = {.pin_bit_mask = 1ULL << SYNC_GPIO, .mode = GPIO_MODE_INPUT,
                        .pull_down_en = GPIO_PULLDOWN_ENABLE, .intr_type = GPIO_INTR_ANYEDGE};
    gpio_config(&sc);
    gpio_install_isr_service(0);
    gpio_isr_handler_add(SYNC_GPIO, sync_isr, NULL);

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW_HT20));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    ESP_ERROR_CHECK(esp_wifi_set_channel(WIFI_CHANNEL, WIFI_SECOND_CHAN_NONE));
    ESP_ERROR_CHECK(esp_now_init());

    wifi_promiscuous_filter_t pf = {.filter_mask = WIFI_PROMIS_FILTER_MASK_MGMT | WIFI_PROMIS_FILTER_MASK_DATA};
    esp_wifi_set_promiscuous_filter(&pf);
    esp_wifi_set_promiscuous(true);

    wifi_csi_config_t cc = {
        .lltf_en = true, .htltf_en = true, .stbc_htltf2_en = false, .ltf_merge_en = false,
        .channel_filter_en = false,   /* no smoothing across subcarriers */
        .manu_scale = false, .shift = 0,
    };
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&cc));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(csi_cb, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));

    xTaskCreatePinnedToCore(csi_task, "csi", 6144, NULL, 10, NULL, 1);
    xTaskCreatePinnedToCore(status_task, "stat", 4096, NULL, 5, NULL, 1);
    if (s_ecg_ok) xTaskCreatePinnedToCore(ecg_task, "ecg", 4096, NULL, 9, NULL, 1);
    send_log(s_ecg_ok ? "AIRENDIL RX up, ECG on" : "AIRENDIL RX up");
}
