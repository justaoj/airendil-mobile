# AIRENDIL Mobile

Contact-free heart-rate sensing on an Android phone, using two low-cost ESP32-S3 WiFi boards and a small on-device neural network.

Built as a two-person team project for Mobile Computing (Fall 2026) at Seoul National University. I worked on the ESP32 firmware, the signal-processing pipeline and the full and pruned models; my teammate built the Android USB streaming, app interface and on-phone benchmarks.

## The idea

Breathing moves the chest 4–12 mm and a heartbeat only 0.2–0.5 mm, so in WiFi channel state information (CSI) the heartbeat is buried under breathing. Most WiFi vital-sign work filters breathing out as noise. AIRENDIL keeps it instead: breathing phase and signal quality are fed to the model as an "anchor" that tells it when the next beat should come and how visible it will be.

## How it works

1. **Calibrate up close.** The receiver sits 5–10 cm from the chest. Apple Watch beat times are joined to the CSI stream by clock stamps and used as training labels.
2. **Train on a laptop.** A causal temporal convolutional network (TCN, about 50k parameters) predicts a per-sample beat probability from 8 s of cardiac-band CSI. Breathing features modulate every residual block through FiLM.
3. **Deploy at the desk.** Both boards sit under the desk front edge, 35 cm apart. The receiver streams CSI to a Galaxy S22 over USB-OTG, and the app estimates heart rate once per second from the rhythm (autocorrelation) of the beat probability.

## Results (held-out session, 38 × 30 s windows, vs Apple Watch PPG)

| Method | Mean error | Within 5 bpm |
|---|---|---|
| Signal processing only (no ML) | 8.6 bpm | 50% |
| TCN | 3.5 bpm | 74% |
| TCN + breathing anchor | 2.9 bpm | 78% |

Structured pruning (L1, 50% of channels) plus int8 quantization makes the model 2.9× smaller (229 KB → 78 KB) with error staying around 3.5–3.7 bpm. On the phone the model takes about 1.5 ms per update; signal processing (about 58 ms) is the bottleneck.

## Repository contents

- `firmware/`: ESP-IDF firmware for the two ESP32-S3 boards (`csi_tx` sends packets, `csi_rx` captures CSI and streams it over USB), with prebuilt binaries in `firmware/prebuilt/`
- `python/airendil/`: signal processing, dataset building, TCN model, training, pruning and LiteRT export; `python/analysis/` and `python/tests/` hold the evaluation scripts and parity tests
- `android/`: the Kotlin app (USB CSI streaming, on-device front end, beat model and heart-rate estimator)
- `results/`: tables, logs and figures behind the numbers above
- `docs/AIRENDIL_Mobile_Setup_Guide.pdf` (source: `docs/guide.tex`): hardware and app setup guide
- `docs/AIRENDIL_Mobile_paper.pdf`: project proposal paper (design, implementation and evaluation plan)
- `docs/AIRENDIL_Mobile_presentation.pdf`: final presentation slides with results
- `docs/README.md`: a slide-by-slide guide to the presentation
- `release/AIRENDIL_Mobile.apk`: Android app build (arm64). It bundles the full, pruned and int8 models and a synthetic demo session for replay mode.

## Stack

ESP32-S3 with ESP-IDF and esp-csi, PyTorch, Torch-Pruning, LiteRT (TFLite) with AI Edge Quantizer, Kotlin and Jetpack Compose.

## Limitations

One participant, three tuning sessions, at rest. The deployed under-desk position was not measured against the watch. The app reports heart rate, not individual beat times.
