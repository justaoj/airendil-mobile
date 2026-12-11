# AIRENDIL Mobile: documents

Two documents describe the project: the proposal paper written before the build, and the final presentation with results.

## `AIRENDIL_Mobile_paper.pdf`: proposal

The plan as written at the start of the project. It sets the question (do breathing features improve WiFi heart-rate estimation, and does that hold after pruning?), the hardware, the model, the data collection protocol and the evaluation plan. Some details changed during the build; the presentation has what was actually done.

## `AIRENDIL_Mobile_presentation.pdf`: final presentation

| Slide | Topic | What it shows |
|---|---|---|
| 1 | Title | AIRENDIL Mobile: heart and breathing sensing on a phone with two ESP32 WiFi boards and an on-device model |
| 2 | Motivation | Heart rate normally needs something worn. In WiFi CSI the heartbeat is 18–36 dB weaker than breathing, so most work filters breathing out. AIRENDIL keeps breathing as an anchor for the model. |
| 3 | Why the desk | Heart rate rises with mental load. Target users are students and desk workers: lab work, evening study, exam periods. |
| 4 | Related work | Three fields: WiFi vital signs, heart–breath coupling, on-phone ML. AIRENDIL combines breathing as a model input, noisy WiFi data and on-phone inference. |
| 5 | System overview | Three stages: calibrate up close with Apple Watch beat times as labels, train and compress on a laptop, deploy under the desk with live heart rate in the app. |
| 6 | Setup and data | Calibration with the receiver 5–10 cm from the chest at 100 packets/s, then the deployed under-desk setup. 3 tuning sessions, 1,938 labeled beats, at most 5.4% packet loss. |
| 7 | Why up close first | At 30–90 cm only breathing was detectable. Up close, averaging CSI at each watch beat showed a clear heartbeat pattern (z = 14.9–24.9 against 300 random timings). |
| 8 | ML model | A causal TCN (6 residual blocks, about 50k parameters, 229 KB) predicts beat probability over 8 s. Breathing phase, level, visibility and confidence modulate every block through FiLM. |
| 9 | Beat probability to heart rate | Every second, autocorrelation of the beat probability gives heart rate (40–150 bpm), averaged over 30 windows. Latency on a Galaxy S22: 58 ms signal processing, 1.4 ms model. |
| 10 | Accuracy | On a held-out session against Apple Watch PPG: signal processing only 8.6 bpm mean error, TCN 3.5 bpm, TCN with breathing anchor 2.9 bpm (78% within 5 bpm). |
| 11 | Optimization | Structured pruning plus int8 quantization: 2.9× smaller (229 → 78 KB), 2.6× faster on a laptop, error 3.5–3.7 bpm. At 25% kept channels with int8 the error rises to 4.7 bpm. |
| 12 | Challenges and next steps | Gain jumps, no ECG ground truth and setup drift, with the fix for each. Limits: one person at rest, deployed position not measured, heart rate rather than beat timing, and signal processing as the phone bottleneck. |
| 13 | One more thing | OutLoud, a presentation-rehearsal Android app from a separate team project (SWPP 2026, team 07), on ONE store. |
