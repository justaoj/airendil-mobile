# Hardware tests (2026-12-06/07)

## Breathing visibility

Breathing band (0.1-0.6 Hz) vs noise (3.5-8 Hz), power per Hz, median over subcarriers.

| Recording | Setup | Segment | dB |
|---|---|---|---|
| day0_s3 | 90 cm, no gain comp | still | -1.0 |
| day0_s3 | 90 cm, no gain comp | deep breaths | 4.0 |
| day0_s3 | 90 cm, no gain comp | leaning | 4.5 |
| day0_s2 | 90 cm, no gain comp | normal | 1.0 |
| day0_s2 | 90 cm, no gain comp | hold | 0.7 |
| day0_s2 | 90 cm, no gain comp | normal | 2.2 |
| day0_s4 | 60 cm, antennas lowered, no gain comp | normal | -0.3 |
| day0_s4 | 60 cm, antennas lowered, no gain comp | hold | -0.0 |
| day0_s4 | 60 cm, antennas lowered, no gain comp | normal | 1.0 |
| day0_s5 | 30 cm, before gain compensation | normal breathing | 0.5 |
| day0_s8 | 30 cm, after gain compensation | normal breathing | 11.3 |
| day0_s9 | 30 cm, gain comp | paced 12/min | 17.2 (peak 11.7/min) |
| day0_s9 | 30 cm, gain comp | hold | 8.6 |

## Heartbeat go/no-go (CSI averaged at Apple Watch beat times vs 300 shifted surrogates)

| Recording | Setup | Beats | Watch HR | z | p | Result | Packet loss % |
|---|---|---|---|---|---|---|---|
| day0_s12 | line 5 cm in front of sternum | 375 | 81.1 | 0.2 | 0.346 | FAIL | 0.11 |
| day0_s13 | RX 5-10 cm from lower-left chest | 395 | 83.3 | 17.6 | 0.003 | PASS | 0.01 |
| day1_s1 | day 1 session 1 (same as s13) | 751 | 81.1 | 14.9 | 0.003 | PASS | 0.02 |
| day1_s2 | day 1 session 2 (same plan) | 730 | 78.9 | 0.4 | 0.299 | FAIL | 0.01 |
