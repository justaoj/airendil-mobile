# Tuning-session results (2026-12-09)

Sessions kept (pass the coherent beat-locked heartbeat test, ±450 ms, 300 shifted surrogates):

| Label | Recording | Beats | z | p |
|---|---|---|---|---|
| Tuning session 1 | day0_s13 (used as day9_s13) | 395 | 17.6 | 0.003 |
| Tuning session 2 | day1_s1 | 751 | 14.9 | 0.003 |
| Tuning session 3 | day2_s2 | 792 | 24.9 | 0.003 |

Excluded (fail the test): day0_s12 (sternum line, z 0.2), day1_s2 (shifted setup, z 0.4), day2_s1 (receiver too far / cable on hand, z 1.2).

## Heart-rate error, leave-one-session-out, 38 segments of 30 s

| Method | MAE bpm | within 5 bpm | per session (1, 2, 3) |
|---|---|---|---|
| B0 DSP | 8.6 | 50% | 8.8, 7.5, 9.9 |
| B1 TCN | 3.5 | 74% | 2.8, 4.6, 2.6 |
| B2 TCN + anchor | 3.5 | 68% | 2.3, 5.0, 2.5 |
| Fixed guess (82–84 bpm) | 3.1 | 71% | 2.3, 3.4, 3.2 |

## Optimization (B2, pooled over the 3 folds)

| Model | KB | laptop ms | Galaxy S22 ms (Bench) | HR MAE |
|---|---|---|---|---|
| Dense fp32 | 229 | 1.58 | 1.74 | 3.5 |
| Dense int8 | 108 | 0.75 | 1.81 | 3.5 |
| Unstructured 50% fp32 | 229 | 1.68 | – | 3.5 |
| Structured 50% fp32 | 134 | 0.95 | – | 3.8 |
| Structured 50% int8 | 78 | 0.60 | 1.54 | 3.7 |
| Structured 25% fp32 | 86 | 0.68 | – | 3.6 |
| Structured 25% int8 | 62 | 0.55 | 1.43 | 4.7 |

Phone live (Galaxy S22, deployed position, B2_day9_s25_int8): frontend p50 58 ms, inference p50 1.7 ms, frame→screen p50 65 ms.
