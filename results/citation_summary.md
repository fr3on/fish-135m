All numbers are percent, 200 questions per language (standard error about 2.5 points). XQuAD was never trained on; TyDi dev is the same kind of data as training.

| run | XQuAD right ar | XQuAD right en | XQuAD said not-found though present ar/en | XQuAD right passage ar/en | TyDi dev easy right ar/en | TyDi dev hard right ar/en | held-out right ar/en |
|---|---|---|---|---|---|---|---|
| t1_tydi (first run, 7.2k ex) | 5.5 | 17.5 | 9.0 / 14.5 | 51.0 / 54.5 | 31.5 / 26.0 | 27.0 / 20.5 | 23.7 / 14.9 |
| t2 full TyDi (17.7k ex) | 6.0 | 10.5 | 11.5 / 24.0 | 45.5 / 44.0 | 35.5 / 18.5 | 30.5 / 15.5 | 28.0 / 17.6 |
| t3 Fish, common subset | 6.5 | 16.5 | 7.0 / 10.0 | 37.0 / 55.5 | 28.0 / 28.5 | 21.0 / 21.0 | 21.0 / 18.9 |
| ctl3 Qwen3-0.6B | 40.0 | 67.5 | 0.0 / 0.0 | 86.5 / 95.5 | 73.5 / 77.5 | 68.5 / 75.0 | 57.1 / 64.9 |
| ctl3 SmolLM2-135M | 5.0 | 38.5 | 0.0 / 5.0 | 0.0 / 85.0 | 22.5 / 61.5 | 16.5 / 55.0 | 12.5 / 44.6 |
| ctl3 Pythia-160M | 0.0 | 0.5 | 0.0 / 26.5 | 0.0 / 7.0 | 0.0 / 6.0 | 0.0 / 2.5 | 0.0 / 0.0 |
| t4 full TyDi, seed 1 | 8.5 | 17.0 | 8.5 / 12.5 | 44.0 / 55.0 | 41.0 / 26.5 | 31.5 / 18.5 | 31.8 / 8.3 |
| t5 TyDi + 6k synthetic | 8.0 | 15.0 | 19.0 / 25.5 | 44.0 / 51.0 | 40.0 / 20.5 | 29.5 / 16.5 | 23.6 / 17.1 |
| t6 full TyDi, 6 epochs | 11.5 | 13.0 | 9.5 / 12.5 | 54.0 / 49.5 | 39.5 / 23.5 | 33.0 / 21.0 | 32.1 / 21.6 |
| ctl4 Qwen3-0.6B, all data | 35.0 | 61.5 | 0.0 / 0.0 | 88.0 / 96.0 | 76.0 / 76.0 | 74.0 / 77.0 | 69.1 / 59.5 |
| t7 full TyDi, lr 5e-5 | 13.0 | 18.0 | 10.5 / 6.5 | 54.0 / 56.0 | 42.0 / 33.5 | 35.5 / 22.0 | 34.7 / 16.2 |
| t8 full TyDi, seed 2 | 10.5 | 12.0 | 9.5 / 23.5 | 50.5 / 52.0 | 43.5 / 22.5 | 30.5 / 15.5 | 29.9 / 15.5 |
| t9 full TyDi, lr 3e-4 | 1.0 | 0.5 | 10.5 / 85.0 | 18.5 / 2.0 | 10.5 / 1.0 | 4.0 / 1.5 | 5.5 / 0.0 |
