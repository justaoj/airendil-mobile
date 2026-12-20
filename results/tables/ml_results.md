# ML results (real recordings, 2026-12-07)

Data: day 0 (s12 sternum line, s13 RX near heart) and day 1 (s1, s2), Apple Watch Breathe beats.
In code the day-0 sessions are renamed day9_s12/day9_s13 (load_dir skips day 0 as test runs).
Test: train on one day, test on the other. Heart rate per 30 s segment vs 60/median watch IBI. 49 segments.

| Method | HR error (bpm) | within 5 bpm |
|---|---|---|
| B0 DSP (autocorrelation of 8 cardiac-band subcarriers) | 10.9 | 49% |
| B1 TCN | 5.8 | 47% |
| B2 TCN + breathing anchor | 5.9 | 41% |
| Control: fixed guess = median training-day HR (80-82 bpm) | 3.2 | 80% |

Good-setup sessions only (s13, day1_s1): B2 3.5 bpm, fixed guess 3.1 bpm.
Beat timing: F1 about 0.15 (too weak on one antenna), so the app reports heart rate.
At rest HR stayed within about +-5 bpm, so the model does not yet beat a fixed guess.
Next: sessions with HR changes (e.g. after light exercise).

Optimization (B2, mean of 2 folds, CPU 1 thread): see optimization_real.csv and figures/F7_optimization_real.png.
Dense fp32 229 KB 1.29 ms 5.9 bpm -> structured 25% + int8 62 KB 0.48 ms 6.0 bpm.
