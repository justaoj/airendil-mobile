# Optimization: test days [4], 2 sessions

Latency: median per 8 s window, CPU, 1 thread, host computer. Ratios vs demo_B2_keep100.

| Model | Pruning | Quant | Nonzero params | MMAC | Size KB | Size × | Latency ms | Speed-up | F1 | HR err bpm |
|---|---|---|---|---|---|---|---|---|---|---|
| demo_B1_keep100 | none | fp32 | 37761 | 29.7 | 173 | 1.3 | 0.88 | 1.4 | 0.931 | 0.5 |
| demo_B1_keep100_dyn8 | none | dyn8 | 37761 | 29.7 | 69 | 3.3 | 0.58 | 2.1 | 0.928 | 0.6 |
| demo_B1_keep100_int8 | none | int8 | 37761 | 29.7 | 77 | 3.0 | 0.39 | 3.2 | 0.929 | 0.6 |
| demo_B2_keep100 | none | fp32 | 49281 | 39.7 | 229 | 1.0 | 1.24 | 1.0 | 0.921 | 0.5 |
| demo_B2_keep100_dyn8 | none | dyn8 | 49281 | 39.7 | 93 | 2.5 | 1.22 | 1.0 | 0.920 | 0.5 |
| demo_B2_keep100_int8 | none | int8 | 49281 | 39.7 | 108 | 2.1 | 0.63 | 2.0 | 0.919 | 0.6 |
| demo_B2_keep25_struct | structured 25% kept | fp32 | 12849 | 10.2 | 86 | 2.7 | 0.54 | 2.3 | 0.925 | 0.6 |
| demo_B2_keep25_struct_dyn8 | structured 25% kept | dyn8 | 12849 | 10.2 | 53 | 4.4 | 0.76 | 1.6 | 0.927 | 0.6 |
| demo_B2_keep25_struct_int8 | structured 25% kept | int8 | 12849 | 10.2 | 62 | 3.7 | 0.49 | 2.5 | 0.923 | 0.6 |
| demo_B2_keep50_struct | structured 50% kept | fp32 | 24993 | 20.0 | 134 | 1.7 | 0.74 | 1.7 | 0.913 | 1.5 |
| demo_B2_keep50_struct_dyn8 | structured 50% kept | dyn8 | 24993 | 20.0 | 67 | 3.4 | 0.79 | 1.6 | 0.934 | 0.5 |
| demo_B2_keep50_struct_int8 | structured 50% kept | int8 | 24993 | 20.0 | 78 | 3.0 | 0.69 | 1.8 | 0.928 | 0.6 |
| demo_B2_keep50_unstru | unstructured 50% kept | fp32 | 30849 | 39.7 | 229 | 1.0 | 1.25 | 1.0 | 0.934 | 0.6 |
| demo_B2_keep50_unstru_dyn8 | unstructured 50% kept | dyn8 | 30849 | 39.7 | 93 | 2.5 | 1.05 | 1.2 | 0.934 | 0.6 |
| demo_B2_keep50_unstru_int8 | unstructured 50% kept | int8 | 30849 | 39.7 | 108 | 2.1 | 0.74 | 1.7 | 0.940 | 0.6 |
| demo_B2_keep75_struct | structured 75% kept | fp32 | 37137 | 29.8 | 183 | 1.3 | 1.16 | 1.1 | 0.840 | 4.7 |
| demo_B2_keep75_struct_dyn8 | structured 75% kept | dyn8 | 37137 | 29.8 | 81 | 2.8 | 1.27 | 1.0 | 0.937 | 0.6 |
| demo_B2_keep75_struct_int8 | structured 75% kept | int8 | 37137 | 29.8 | 94 | 2.5 | 0.63 | 2.0 | 0.937 | 0.5 |
