# AIRENDIL Mobile results (for the presentation)

## Hardware tests (real recordings, 2026-12-06/07)
- tables/hardware_tests.md: breathing visibility per setup; heartbeat go/no-go per recording
- figures/F2_sensitivity_90cm.png: 90 cm, no gain compensation. Leaning shows, normal breathing does not
- figures/F4_gain_compensation.png: 30 cm before/after AGC/FFT gain compensation (0.5 dB -> 11.3 dB)
- figures/F5_paced_breathing.png: paced 12/min breathing, then breath-hold; spectrum peak 11.7/min
- figures/F6_heartbeat_gonogo.png: CSI averaged at Apple Watch beats. Sternum line fails (z 0.2); RX near heart passes (z 17.6, 14.9)
- Regenerate: cd python && python3 analysis/hardware_tests.py --raw ../data/raw --out ../results

## ML and optimization (real recordings)
- tables/ml_results.md: heart-rate error per method (B0, B1, B2, fixed-guess control)
- tables/optimization_real.csv/.json: size, CPU latency, HR error for dense / pruned / dyn8 / int8, both folds
- figures/F7_optimization_real.png: before/after chart (slide 12)
- figures/thesis_draft_p1.png: thesis draft page 1 (slide 05)
- models/real/: all exported .tflite + .json (+ .pt); models/checkpoints/: B1/B2 fold models
- logs/: training and optimization logs
- Regenerate: cd python && python3 analysis/optimize_real.py --data <dir> --ckpts ../models/checkpoints --out ../results --models ../models/real
- synthetic_demo/: pipeline check on synthetic data only, not for slides
- Phone latency: push models/real/B2_day9_* to the phone, run Bench, screenshot (slide 13 placeholder)
