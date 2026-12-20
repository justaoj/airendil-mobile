/*
 * AIRENDIL Mobile - binary frame protocol (RX ESP32-S3 -> host over USB).
 * Same definition is mirrored in python/airendil/proto.py and
 * android/app/src/main/java/kr/snu/airendil/usb/Proto.kt. Keep the three in sync.
 *
 * Frame (little-endian):
 *   0xA5 0x5A | type u8 | len u16 | payload[len] | crc16 u16
 *   crc16 = CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over type, len, payload.
 */
#pragma once
#include <stdint.h>
#include <stddef.h>

#define AIR_MAGIC0 0xA5
#define AIR_MAGIC1 0x5A
#define AIR_FW_VERSION 0x0100

enum {
    AIR_T_CSI   = 0x01,  /* one CSI packet                                  */
    AIR_T_ECG   = 0x02,  /* a burst of MAX30003 samples                       */
    AIR_T_SYNC  = 0x03,  /* edge on the SYNC input pin (Pi rig fallback)      */
    AIR_T_LOG   = 0x04,  /* ASCII text                                        */
    AIR_T_HELLO = 0x05,  /* sent once per second: role, config, counters      */
};

/* CSI payload: fixed header then int8 I/Q buffer exactly as esp_wifi gives it
 * (pairs of [imag, real] per subcarrier). */
typedef struct __attribute__((packed)) {
    uint64_t t_us;        /* esp_timer_get_time() in the CSI callback         */
    uint32_t rx_ts;       /* rx_ctrl.timestamp (radio clock, us, wraps)       */
    int8_t   rssi;
    int8_t   noise_floor;
    uint8_t  channel;
    uint8_t  flags;       /* bit0 first_word_invalid, bit1 HT, bit2 gain locked */
    uint16_t seq;         /* sender's sequence number (from ESP-NOW payload)  */
    uint16_t n;           /* number of int8 values that follow                */
} air_csi_hdr_t;

typedef struct __attribute__((packed)) {
    uint64_t t_us;        /* time the FIFO was read                           */
    uint32_t first_idx;   /* running index of the first sample in this burst  */
    uint8_t  count;       /* samples that follow (int32 each)                 */
} air_ecg_hdr_t;

typedef struct __attribute__((packed)) {
    uint64_t t_us;
    uint32_t edge_idx;
    uint8_t  level;
} air_sync_t;

typedef struct __attribute__((packed)) {
    uint8_t  role;        /* 1 = RX                                           */
    uint16_t fw;
    uint8_t  channel;
    uint8_t  ecg_present;
    uint16_t csi_rate;    /* CSI packets counted in the last second           */
    uint16_t ecg_rate;    /* ECG samples counted in the last second           */
    uint32_t dropped;     /* frames dropped because USB host was not reading  */
} air_hello_t;

static inline uint16_t air_crc16(const uint8_t *d, size_t n, uint16_t crc)
{
    for (size_t i = 0; i < n; i++) {
        crc ^= (uint16_t)d[i] << 8;
        for (int b = 0; b < 8; b++)
            crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
    }
    return crc;
}
