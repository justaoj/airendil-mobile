/*
 * AIRENDIL Mobile - CSI transmitter (ESP32-S3-DevKitC-1U; XIAO ESP32-S3 via board.h).
 * Sends ESP-NOW broadcast frames at TX_RATE_HZ on a fixed 2.4 GHz channel.
 * Power it from any USB charger or power bank; no host needed.
 * Status text is printed on the USB serial port once per second (DevKitC: port "USB").
 * LED: green blink once per second while sending.
 */
#include <string.h>
#include <stdio.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_wifi.h"
#include "esp_now.h"
#include "esp_mac.h"
#include "esp_event.h"
#include "esp_timer.h"
#include "esp_log.h"
#include "nvs_flash.h"
#include "driver/gpio.h"
#include "board.h"

/* ---- settings: must match csi_rx ---- */
#define WIFI_CHANNEL   6           /* pick the quietest of 1/6/11 (see guide, test T3) */
#define TX_RATE_HZ     100
#define TX_POWER_QDBM  8           /* 2 dBm */
static const uint8_t TX_MAC[6] = {0x1a, 0x00, 0x00, 0x00, 0x00, 0x01};
static const uint8_t BCAST[6]  = {0xff, 0xff, 0xff, 0xff, 0xff, 0xff};

static const char *TAG = "air_tx";
static volatile uint32_t s_seq, s_ok, s_fail;

static void send_cb(const uint8_t *mac, esp_now_send_status_t st)
{
    if (st == ESP_NOW_SEND_SUCCESS) s_ok++; else s_fail++;
}

static void tick(void *arg)
{
    /* payload: "AIRD" + u32 seq + u64 t_us + padding (RX searches for "AIRD") */
    uint8_t p[32] = {'A', 'I', 'R', 'D'};
    uint32_t seq = s_seq++;
    uint64_t t = esp_timer_get_time();
    memcpy(p + 4, &seq, 4);
    memcpy(p + 8, &t, 8);
    esp_now_send(BCAST, p, sizeof p);
}

void app_main(void)
{
    esp_err_t r = nvs_flash_init();
    if (r == ESP_ERR_NVS_NO_FREE_PAGES || r == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        nvs_flash_erase();
        nvs_flash_init();
    }
    board_led_init();
    board_led_set(16, 0, 0);          /* red until the radio is up */

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW_HT20));
    ESP_ERROR_CHECK(esp_wifi_set_mac(WIFI_IF_STA, TX_MAC));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    ESP_ERROR_CHECK(esp_wifi_set_channel(WIFI_CHANNEL, WIFI_SECOND_CHAN_NONE));
    /* units of 0.25 dBm, range 8..84. 8 = 2 dBm: at 60 cm, 20 dBm gave RSSI -21 dBm,
     * which saturates the receiver. Target RSSI -60..-40 dBm (devtest link). */
    ESP_ERROR_CHECK(esp_wifi_set_max_tx_power(TX_POWER_QDBM));

    ESP_ERROR_CHECK(esp_now_init());
    ESP_ERROR_CHECK(esp_now_register_send_cb(send_cb));
    esp_now_peer_info_t peer = {0};
    memcpy(peer.peer_addr, BCAST, 6);
    peer.channel = WIFI_CHANNEL;
    peer.ifidx = WIFI_IF_STA;
    peer.encrypt = false;
    ESP_ERROR_CHECK(esp_now_add_peer(&peer));
    /* HT20 MCS0: the receiver then gets both L-LTF and HT-LTF CSI */
    esp_now_rate_config_t rc = {.phymode = WIFI_PHY_MODE_HT20, .rate = WIFI_PHY_RATE_MCS0_LGI,
                                .ersu = false, .dcm = false};
    if (esp_now_set_peer_rate_config(BCAST, &rc) != ESP_OK)
        ESP_LOGW(TAG, "rate config failed; frames go out at 1 Mbps (L-LTF only)");

    const esp_timer_create_args_t ta = {.callback = tick, .name = "tx", .dispatch_method = ESP_TIMER_TASK};
    esp_timer_handle_t th;
    ESP_ERROR_CHECK(esp_timer_create(&ta, &th));
    ESP_ERROR_CHECK(esp_timer_start_periodic(th, 1000000 / TX_RATE_HZ));

    uint32_t last = 0, n = 0;
    for (;;) {
        board_led_set(0, (n++ & 1) ? 0 : 24, 0);   /* green blink, 1 Hz */
        vTaskDelay(pdMS_TO_TICKS(1000));
        uint32_t s = s_seq;
        printf("AIRENDIL TX ch=%d rate=%lu/s ok=%lu fail=%lu\n", WIFI_CHANNEL,
               (unsigned long)(s - last), (unsigned long)s_ok, (unsigned long)s_fail);
        last = s;
    }
}
