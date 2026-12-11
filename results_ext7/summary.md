# Extension R: REINFORCE with a learned value baseline vs PPO (feedforward) — EXPLORATORY

Plan 6's reserved interpolation bank (64 profiles) was already used, so nothing here is confirmatory. Seeds 6100-6109 are matched across algorithms (same initial weights and environment seeds). Power is the uncapped transmitted-force power; dB values relative to the passive mount unless stated.

## 1. Pooled force power relative to passive [dB] (lower is better)

| | 0 ms | 0.5 ms | 1 ms | 1.5 ms | 2 ms | 2.5 ms | 3 ms | 4 ms |
|---|---|---|---|---|---|---|---|---|
| PPO, nominal (F0) | -10.35 | -9.76 | -8.73 | -3.41 | +8.64 | +13.73 | +17.17 | +19.83 |
| REINFORCE, nominal (RE0) | -13.19 | -13.15 | -12.90 | -4.12 | +9.26 | +14.85 | +17.62 | +20.30 |
| PPO, randomised (FR) | -12.93 | -13.24 | -13.80 | -13.78 | -13.20 | -5.85 | +3.02 | +14.17 |
| REINFORCE, randomised (RER) | -12.79 | -12.92 | -12.96 | -12.95 | -12.83 | -3.20 | +8.40 | +17.52 |

Pooled RMS transmitted force [N]:

| | 0 ms | 0.5 ms | 1 ms | 1.5 ms | 2 ms | 2.5 ms | 3 ms | 4 ms |
|---|---|---|---|---|---|---|---|---|
| PPO, nominal (F0) | 6.83 | 7.31 | 8.22 | 15.17 | 60.74 | 109.23 | 162.31 | 220.43 |
| REINFORCE, nominal (RE0) | 4.92 | 4.94 | 5.09 | 13.98 | 65.22 | 124.16 | 170.89 | 232.51 |
| PPO, randomised (FR) | 5.07 | 4.89 | 4.59 | 4.60 | 4.92 | 11.46 | 31.80 | 114.91 |
| REINFORCE, randomised (RER) | 5.16 | 5.08 | 5.05 | 5.06 | 5.13 | 15.54 | 59.09 | 168.95 |
| passive mount | 22.47 | 22.47 | 22.47 | 22.47 | 22.47 | 22.47 | 22.47 | 22.47 |

## 2. Failures: policies above passive (of 10) / share of episodes above passive [%]

| | 0 ms | 0.5 ms | 1 ms | 1.5 ms | 2 ms | 2.5 ms | 3 ms | 4 ms |
|---|---|---|---|---|---|---|---|---|
| PPO, nominal (F0) | 0 / 0 | 0 / 0 | 0 / 2 | 1 / 14 | 8 / 30 | 9 / 48 | 10 / 68 | 10 / 83 |
| REINFORCE, nominal (RE0) | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 5 | 6 / 23 | 9 / 50 | 10 / 63 | 10 / 85 |
| PPO, randomised (FR) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 1 | 2 / 5 | 7 / 44 |
| REINFORCE, randomised (RER) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 4 | 7 / 18 | 10 / 55 |

## 3. Capped cost J / uncapped cost Ju [dB of the mean]

| | 0 ms | 0.5 ms | 1 ms | 1.5 ms | 2 ms | 2.5 ms | 3 ms | 4 ms |
|---|---|---|---|---|---|---|---|---|
| PPO, nominal (F0) | -13.48 / -12.79 | -13.27 / -12.49 | -10.64 / -9.21 | -6.68 / +1.75 | -3.30 / +15.25 | -1.17 / +19.68 | 0.60 / +22.83 | 1.69 / +25.33 |
| REINFORCE, nominal (RE0) | -12.29 / -12.02 | -12.20 / -11.93 | -11.63 / -11.28 | -8.75 / +1.87 | -4.31 / +15.89 | -0.93 / +21.06 | 0.26 / +23.70 | 1.91 / +25.89 |
| PPO, randomised (FR) | -13.57 / -13.11 | -13.83 / -13.37 | -13.91 / -13.50 | -13.79 / -13.38 | -13.39 / -13.00 | -12.08 / +0.69 | -8.68 / +10.00 | -1.17 / +19.85 |
| REINFORCE, randomised (RER) | -11.95 / -11.69 | -12.02 / -11.76 | -12.03 / -11.77 | -11.97 / -11.72 | -11.65 / -11.40 | -9.75 / +4.18 | -5.03 / +15.04 | -0.19 / +23.62 |
| passive mount | -0.44 / +0.00 | -0.44 / +0.00 | -0.44 / +0.00 | -0.44 / +0.00 | -0.44 / +0.00 | -0.44 / +0.00 | -0.44 / +0.00 | -0.44 / +0.00 |

## 4. Variability across the 10 seeds at 0 ms and 2 ms: per-seed power relative to passive [dB]

| arm | delay | median | IQR | min | max | SD | IQM |
|---|---|---|---|---|---|---|---|
| PPO, nominal (F0) | 0 ms | -14.37 | 4.39 | -15.82 | -3.16 | 4.01 | -13.99 |
| REINFORCE, nominal (RE0) | 0 ms | -13.34 | 0.71 | -14.20 | -12.18 | 0.62 | -13.34 |
| PPO, randomised (FR) | 0 ms | -15.30 | 4.37 | -16.22 | -9.42 | 2.67 | -14.55 |
| REINFORCE, randomised (RER) | 0 ms | -13.03 | 0.78 | -13.75 | -11.61 | 0.75 | -12.97 |
| PPO, nominal (F0) | 2 ms | +4.19 | 8.47 | -14.28 | +15.21 | 9.64 | +4.25 |
| REINFORCE, nominal (RE0) | 2 ms | +3.64 | 15.45 | -11.58 | +15.64 | 9.47 | +3.31 |
| PPO, randomised (FR) | 2 ms | -15.56 | 1.84 | -16.29 | -8.22 | 2.74 | -15.26 |
| REINFORCE, randomised (RER) | 2 ms | -13.11 | 0.65 | -13.60 | -11.44 | 0.64 | -13.05 |

Per-seed values [dB] (seeds 6100-6109 in order):

- PPO, nominal (F0), 0 ms: -13.8, -9.8, -3.2, -14.7, -15.3, -9.7, -15.8, -15.6, -14.1, -14.9
- REINFORCE, nominal (RE0), 0 ms: -13.6, -12.8, -14.2, -12.2, -13.2, -13.5, -13.6, -13.6, -13.2, -12.4
- PPO, randomised (FR), 0 ms: -15.6, -15.8, -16.2, -15.2, -9.4, -13.5, -10.2, -15.6, -10.5, -15.4
- REINFORCE, randomised (RER), 0 ms: -13.1, -11.7, -13.7, -11.6, -12.6, -13.0, -13.6, -13.4, -13.2, -12.5
- PPO, nominal (F0), 2 ms: +5.1, +0.9, +3.6, -12.1, +11.1, +1.9, +12.0, -14.3, +15.2, +4.8
- REINFORCE, nominal (RE0), 2 ms: -11.6, +9.8, +13.4, +3.6, +15.6, +10.1, -7.5, -2.4, -6.4, +3.7
- PPO, randomised (FR), 2 ms: -15.7, -15.9, -16.3, -14.8, -15.8, -13.7, -8.2, -15.5, -10.3, -15.6
- REINFORCE, randomised (RER), 2 ms: -13.2, -12.4, -13.6, -11.4, -13.1, -13.4, -13.2, -13.0, -13.2, -12.3

## 5. REINFORCE minus PPO, matched seeds (exploratory; no multiplicity correction; negative favours REINFORCE)

Power and J: difference in dB with a 95 % paired-seed crossed bootstrap (20,000 resamples). Seeds: mean of the matched per-seed differences, exact sign-flip p, and how many seeds REINFORCE has lower power. Failures: seeds failing only under REINFORCE / only under PPO, exact McNemar p.

| contrast | delay | power [dB] | capped J [dB] | per-seed mean diff [dB] | sign-flip p | seeds lower | failures only RE / only PPO | McNemar p |
|---|---|---|---|---|---|---|---|---|
| RE0 − F0 (nominal training) | 0 ms | -2.84 [-7.75, +2.17] | +1.19 [-0.15, +2.67] | -0.54 | 0.795 | 3/10 | 0 / 0 | 1.000 |
| RE0 − F0 (nominal training) | 0.5 ms | -3.39 [-8.62, +2.18] | +1.07 [-0.37, +2.66] | -0.64 | 0.783 | 3/10 | 0 / 0 | 1.000 |
| RE0 − F0 (nominal training) | 1 ms | -4.17 [-9.30, +1.52] | -1.00 [-3.10, +1.95] | -1.36 | 0.465 | 5/10 | 0 / 0 | 1.000 |
| RE0 − F0 (nominal training) | 1.5 ms | -0.71 [-9.34, +6.92] | -2.06 [-4.59, +2.49] | -0.37 | 0.885 | 5/10 | 1 / 1 | 1.000 |
| RE0 − F0 (nominal training) | 2 ms | +0.62 [-6.55, +6.70] | -1.01 [-3.93, +2.61] | +0.04 | 0.990 | 4/10 | 1 / 3 | 0.625 |
| RE0 − F0 (nominal training) | 2.5 ms | +1.11 [-1.76, +3.79] | +0.24 [-2.07, +2.62] | +2.03 | 0.531 | 4/10 | 1 / 1 | 1.000 |
| RE0 − F0 (nominal training) | 3 ms | +0.45 [-0.79, +1.91] | -0.34 [-1.68, +0.93] | +0.58 | 0.764 | 4/10 | 0 / 0 | 1.000 |
| RE0 − F0 (nominal training) | 4 ms | +0.46 [-0.64, +1.81] | +0.22 [-0.48, +0.96] | +0.96 | 0.689 | 4/10 | 0 / 0 | 1.000 |
| RER − FR (randomised training) | 0 ms | +0.14 [-2.40, +2.87] | +1.62 [+0.19, +3.15] | +0.89 | 0.361 | 3/10 | 0 / 0 | 1.000 |
| RER − FR (randomised training) | 0.5 ms | +0.33 [-2.00, +2.87] | +1.81 [+0.45, +3.22] | +0.99 | 0.254 | 3/10 | 0 / 0 | 1.000 |
| RER − FR (randomised training) | 1 ms | +0.84 [-1.01, +2.91] | +1.88 [+0.52, +3.26] | +1.35 | 0.100 | 2/10 | 0 / 0 | 1.000 |
| RER − FR (randomised training) | 1.5 ms | +0.82 [-1.14, +2.95] | +1.81 [+0.31, +3.30] | +1.43 | 0.115 | 2/10 | 0 / 0 | 1.000 |
| RER − FR (randomised training) | 2 ms | +0.36 [-2.20, +3.02] | +1.74 [-0.15, +3.57] | +1.30 | 0.168 | 2/10 | 0 / 0 | 1.000 |
| RER − FR (randomised training) | 2.5 ms | +2.65 [-4.54, +9.32] | +2.33 [-0.05, +4.62] | +2.05 | 0.400 | 3/10 | 0 / 0 | 1.000 |
| RER − FR (randomised training) | 3 ms | +5.38 [-1.70, +17.29] | +3.65 [+1.47, +5.92] | +8.83 | 0.029 | 2/10 | 5 / 0 | 0.062 |
| RER − FR (randomised training) | 4 ms | +3.35 [+0.60, +7.90] | +0.98 [-0.42, +2.60] | +6.32 | 0.078 | 3/10 | 3 / 0 | 0.250 |

## 6. Cost of learning

| arm | learning rate | interactions per run | wall time per run [min], mean (range) | actor gradient steps | value gradient steps |
|---|---|---|---|---|---|
| PPO, nominal (F0) | 0.001 | 3,000,000 | 7.6 (7.0–8.7) | 55,000 | 55,000 |
| REINFORCE, nominal (RE0) | 0.0003 | 3,000,000 | 7.2 (6.8–7.6) | 500 | 55,000 |
| PPO, randomised (FR) | 0.001 | 3,000,000 | 7.7 (7.2–8.5) | 55,000 | 55,000 |
| REINFORCE, randomised (RER) | 0.0003 | 3,000,000 | 7.4 (6.9–7.7) | 500 | 55,000 |

Wall times: two runs at a time on a two-core machine for both methods (PPO from the Plan 6 records); machine load can differ between the two studies.

REINFORCE diagnostics (never used for decisions): RE0: actor gradient clipped in 100 % of steps, baseline explained variance 0.37 (last 50 batches), final action std 0.0199; RER: actor gradient clipped in 100 % of steps, baseline explained variance 0.37 (last 50 batches), final action std 0.0199

Tuning effort:

- REINFORCE RE0: 12 runs, 12,024,000 interactions, 0.50 h; selected learning rate 0.0003 (validation -11.31 dB)
- REINFORCE RER: 12 runs, 12,024,000 interactions, 0.52 h; selected learning rate 0.0003 (validation -11.77 dB)
- PPO, Plan 3, nominal feedforward model-free (setting used by F0 and FR): 12 runs, 12,024,000 interactions, 0.61 h
- PPO, Plan 5, randomised feedforward: 12 runs, 12,024,000 interactions, 0.61 h
- Plan 6 trained F0 and FR with the Plan 3 setting (learning rate 1e-3, std 0.02); nothing was tuned in Plan 6.
