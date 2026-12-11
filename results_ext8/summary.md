# Extension L: learning curves under a fixed 3M training schedule — FR (PPO) vs RER (REINFORCE), EXPLORATORY

Deterministic checkpoints (exploration noise off) of the same 10 seeds, on Plan 6's already-used interpolation bank (64 profiles). The learning rate decays to zero at 3M, so a checkpoint is not equivalent to an independent run with that budget. Frozen Plan 6 PPO setting versus newly tuned REINFORCE setting; actor-update counts are not equalised (PPO 110 actor steps per 6,000-interaction batch, REINFORCE 1).

Reruns reproduced the stored final policies: {'FR': True, 'RER': True}. Check of the 3M checkpoints against the stored evaluations: {'FR|d0': '14 arrays identical', 'FR|d4': '14 arrays identical', 'RER|d0': '14 arrays identical', 'RER|d4': '14 arrays identical'}.

## Elapsed training time at each checkpoint [min], mean (range)

| arm | 0.102M | 0.252M | 0.504M | 1.002M | 2.004M | 3M |
|---|---|---|---|---|---|---|
| PPO (FR) | 0.3 (0.3–0.3) | 0.7 (0.6–0.7) | 1.4 (1.3–1.4) | 2.7 (2.6–2.8) | 5.4 (5.2–5.5) | 8.0 (7.6–8.4) |
| REINFORCE (RER) | 0.2 (0.2–0.2) | 0.6 (0.5–0.6) | 1.1 (1.1–1.2) | 2.3 (2.2–2.4) | 4.6 (4.5–4.7) | 6.9 (6.7–7.1) |

Two runs at a time on two cores, both methods rerun under the same conditions.

## 0 ms

| measure | arm | 0.102M | 0.252M | 0.504M | 1.002M | 2.004M | 3M |
|---|---|---|---|---|---|---|---|
| pooled power vs passive [dB] | PPO (FR) | +14.40 | +14.20 | +6.33 | -0.93 | -7.88 | -12.93 |
| pooled power vs passive [dB] | REINFORCE (RER) | -8.98 | -9.86 | -0.54 | +0.36 | -11.52 | -12.79 |
| pooled RMS force [N] | PPO (FR) | 117.90 | 115.23 | 46.55 | 20.19 | 9.07 | 5.07 |
| pooled RMS force [N] | REINFORCE (RER) | 7.99 | 7.22 | 21.13 | 23.42 | 5.97 | 5.16 |
| policies worse than passive (of 10) | PPO (FR) | 8 | 5 | 2 | 1 | 0 | 0 |
| policies worse than passive (of 10) | REINFORCE (RER) | 0 | 0 | 2 | 1 | 0 | 0 |
| policies ≤ −6 dB (of 10) | PPO (FR) | 1 | 2 | 3 | 8 | 8 | 10 |
| policies ≤ −6 dB (of 10) | REINFORCE (RER) | 10 | 10 | 7 | 9 | 10 | 10 |
| capped J [dB] | PPO (FR) | 0.45 | -1.20 | -3.74 | -7.10 | -11.23 | -13.57 |
| capped J [dB] | REINFORCE (RER) | -8.26 | -9.17 | -9.90 | -10.53 | -11.55 | -11.95 |
| median per-seed ratio [dB] | PPO (FR) | +6.66 | +0.59 | -4.08 | -11.42 | -12.70 | -15.30 |
| median per-seed ratio [dB] | REINFORCE (RER) | -9.18 | -10.30 | -10.63 | -11.06 | -12.48 | -13.03 |
| IQR of per-seed ratios [dB] | PPO (FR) | 12.27 | 16.93 | 7.75 | 5.10 | 5.87 | 4.37 |
| IQR of per-seed ratios [dB] | REINFORCE (RER) | 1.53 | 3.24 | 7.55 | 3.78 | 0.51 | 0.78 |

RER − FR (negative favours REINFORCE; 95 % paired-seed crossed bootstrap; exact McNemar on worse-than-passive):

| checkpoint | power [dB] | capped J [dB] | worse only RER / only FR | McNemar p |
|---|---|---|---|---|
| 0.102M (early) | -23.38 [-27.21, -15.17] | -8.72 [-10.09, -7.11] | 0 / 8 | 0.008 |
| 0.252M (early) | -24.06 [-28.44, -12.95] | -7.97 [-9.87, -5.59] | 0 / 5 | 0.062 |
| 0.504M | -6.86 [-19.82, +7.11] | -6.16 [-8.18, -3.60] | 2 / 2 | 1.000 |
| 1.002M | +1.29 [-14.06, +15.44] | -3.43 [-5.69, +0.03] | 1 / 1 | 1.000 |
| 2.004M | -3.64 [-8.88, +2.66] | -0.32 [-2.17, +1.98] | 0 / 0 | 1.000 |
| 3M | +0.14 [-2.35, +2.84] | +1.62 [+0.20, +3.16] | 0 / 0 | 1.000 |

- PPO (FR): all 10 policies ≤ −6 dB first at 3M (3,000,000 interactions); held at every later checkpoint
- REINFORCE (RER): all 10 policies ≤ −6 dB first at 0.102M (102,000 interactions); NOT held at every later checkpoint

## 2 ms

| measure | arm | 0.102M | 0.252M | 0.504M | 1.002M | 2.004M | 3M |
|---|---|---|---|---|---|---|---|
| pooled power vs passive [dB] | PPO (FR) | +12.13 | +12.46 | +11.42 | -0.75 | -6.82 | -13.20 |
| pooled power vs passive [dB] | REINFORCE (RER) | -9.23 | -10.42 | -3.08 | +0.10 | -12.41 | -12.83 |
| pooled RMS force [N] | PPO (FR) | 90.79 | 94.37 | 83.71 | 20.61 | 10.25 | 4.92 |
| pooled RMS force [N] | REINFORCE (RER) | 7.76 | 6.77 | 15.76 | 22.72 | 5.38 | 5.13 |
| policies worse than passive (of 10) | PPO (FR) | 7 | 5 | 4 | 1 | 0 | 0 |
| policies worse than passive (of 10) | REINFORCE (RER) | 0 | 0 | 1 | 1 | 0 | 0 |
| policies ≤ −6 dB (of 10) | PPO (FR) | 1 | 3 | 5 | 8 | 8 | 10 |
| policies ≤ −6 dB (of 10) | REINFORCE (RER) | 10 | 10 | 9 | 9 | 10 | 10 |
| capped J [dB] | PPO (FR) | -0.52 | -2.38 | -4.19 | -6.45 | -11.53 | -13.39 |
| capped J [dB] | REINFORCE (RER) | -8.11 | -9.21 | -10.22 | -10.47 | -11.34 | -11.65 |
| median per-seed ratio [dB] | PPO (FR) | +7.69 | -1.14 | -5.71 | -11.80 | -12.73 | -15.56 |
| median per-seed ratio [dB] | REINFORCE (RER) | -9.59 | -10.90 | -10.98 | -11.88 | -12.37 | -13.11 |
| IQR of per-seed ratios [dB] | PPO (FR) | 10.53 | 14.30 | 13.90 | 5.47 | 7.04 | 1.84 |
| IQR of per-seed ratios [dB] | REINFORCE (RER) | 0.79 | 2.40 | 1.31 | 2.51 | 0.90 | 0.65 |

RER − FR (negative favours REINFORCE; 95 % paired-seed crossed bootstrap; exact McNemar on worse-than-passive):

| checkpoint | power [dB] | capped J [dB] | worse only RER / only FR | McNemar p |
|---|---|---|---|---|
| 0.102M (early) | -21.36 [-25.75, -13.81] | -7.59 [-9.30, -5.73] | 0 / 7 | 0.016 |
| 0.252M (early) | -22.89 [-26.84, -7.22] | -6.83 [-9.03, -4.23] | 0 / 5 | 0.062 |
| 0.504M | -14.50 [-27.64, +2.73] | -6.03 [-8.66, -3.09] | 1 / 4 | 0.375 |
| 1.002M | +0.84 [-15.07, +15.55] | -4.02 [-6.84, +0.44] | 1 / 1 | 1.000 |
| 2.004M | -5.59 [-10.22, +1.43] | +0.19 [-1.58, +2.26] | 0 / 0 | 1.000 |
| 3M | +0.36 [-2.15, +3.02] | +1.74 [-0.13, +3.59] | 0 / 0 | 1.000 |

- PPO (FR): all 10 policies ≤ −6 dB first at 3M (3,000,000 interactions); held at every later checkpoint
- REINFORCE (RER): all 10 policies ≤ −6 dB first at 0.102M (102,000 interactions); NOT held at every later checkpoint

## 3 ms (stress test, outside the training range)

| measure | arm | 0.102M | 0.252M | 0.504M | 1.002M | 2.004M | 3M |
|---|---|---|---|---|---|---|---|
| pooled power vs passive [dB] | PPO (FR) | +13.27 | +12.47 | +12.79 | +2.05 | -0.23 | +3.02 |
| pooled power vs passive [dB] | REINFORCE (RER) | -3.00 | -1.43 | -0.97 | +9.68 | +11.27 | +8.40 |
| pooled RMS force [N] | PPO (FR) | 103.60 | 94.48 | 98.03 | 28.46 | 21.89 | 31.80 |
| pooled RMS force [N] | REINFORCE (RER) | 15.92 | 19.06 | 20.09 | 68.52 | 82.27 | 59.09 |
| policies worse than passive (of 10) | PPO (FR) | 8 | 5 | 4 | 3 | 1 | 2 |
| policies worse than passive (of 10) | REINFORCE (RER) | 2 | 1 | 3 | 4 | 6 | 7 |
| policies ≤ −6 dB (of 10) | PPO (FR) | 0 | 2 | 5 | 5 | 8 | 7 |
| policies ≤ −6 dB (of 10) | REINFORCE (RER) | 8 | 8 | 7 | 3 | 3 | 3 |
| capped J [dB] | PPO (FR) | -0.31 | -1.77 | -3.13 | -4.55 | -8.45 | -8.68 |
| capped J [dB] | REINFORCE (RER) | -5.29 | -6.85 | -7.53 | -5.09 | -4.33 | -5.03 |
| median per-seed ratio [dB] | PPO (FR) | +7.65 | -1.98 | -5.05 | -7.35 | -9.72 | -9.46 |
| median per-seed ratio [dB] | REINFORCE (RER) | -8.69 | -10.04 | -10.97 | -2.61 | +4.64 | +5.32 |
| IQR of per-seed ratios [dB] | PPO (FR) | 13.04 | 16.41 | 14.86 | 12.18 | 5.19 | 7.85 |
| IQR of per-seed ratios [dB] | REINFORCE (RER) | 2.23 | 3.65 | 10.37 | 15.68 | 17.10 | 15.80 |

RER − FR (negative favours REINFORCE; 95 % paired-seed crossed bootstrap; exact McNemar on worse-than-passive):

| checkpoint | power [dB] | capped J [dB] | worse only RER / only FR | McNemar p |
|---|---|---|---|---|
| 0.102M (early) | -16.27 [-24.42, -7.83] | -4.97 [-8.19, -2.09] | 0 / 6 | 0.031 |
| 0.252M (early) | -13.90 [-25.05, -2.56] | -5.08 [-8.04, -2.14] | 1 / 5 | 0.219 |
| 0.504M | -13.77 [-24.61, +2.70] | -4.40 [-7.81, -1.09] | 3 / 4 | 1.000 |
| 1.002M | +7.63 [-3.65, +17.64] | -0.54 [-4.45, +3.71] | 3 / 2 | 1.000 |
| 2.004M | +11.50 [+7.38, +22.76] | +4.12 [+1.20, +6.40] | 5 / 0 | 0.062 |
| 3M | +5.38 [-1.56, +17.30] | +3.65 [+1.49, +5.95] | 5 / 0 | 0.062 |

- PPO (FR): all 10 policies ≤ −6 dB first at no checkpoint
- REINFORCE (RER): all 10 policies ≤ −6 dB first at no checkpoint
