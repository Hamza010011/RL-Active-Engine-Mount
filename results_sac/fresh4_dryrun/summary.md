# Confirmatory evaluation (ANALYSIS_PLAN_4.md) — DRY RUN, scratch bank

Plan SHA-256 dry-run; code 47c466c91ea7e27dea4a7bf8f88ef889127fb35e2139692147802cd8a6dd3bb6; bank seed 990201; per-hypothesis alpha 0.00833 (99.17 % intervals); non-inferiority margin 1.00 dB. All primary observations present and finite.

| ID | A vs B | test | overall cost J, interpolation [dB] | Monte Carlo error of endpoints [dB] | verdict |
|---|---|---|---|---|---|
| R1 | SAC model-free, 504k vs PPO model-free, 504k | two-sided | +9.76 [+7.57, +12.55] | 0.014 / 0.029 | ppo05 better |
| R2 | TD3 model-free, 504k vs PPO model-free, 504k | two-sided | +10.03 [+7.88, +12.85] | 0.014 / 0.036 | ppo05 better |
| C1 | SAC model-free, 504k vs FxLMS, best fixed step | noninferiority | +11.32 [+7.71, +17.03] | 0.022 / 0.032 | not shown to be competitive |
| C2 | TD3 model-free, 504k vs FxLMS, best fixed step | noninferiority | +11.59 [+7.69, +17.36] | 0.022 / 0.046 | not shown to be competitive |
| M1 | SAC model-free, 504k vs IMC + memory | two-sided | +13.83 [+11.00, +18.53] | 0.007 / 0.051 | imcmem better |
| M2 | TD3 model-free, 504k vs IMC + memory | two-sided | +14.10 [+11.17, +18.81] | 0.022 / 0.046 | imcmem better |

## Exploratory (95 % intervals, unadjusted)

Every hypothesis on other outcomes:

| ID | A vs B | post-switch residual, 20 ms ramps, A - B [dB] | transmitted power, interpolation [dB] | J extrapolation [dB] |
|---|---|---|---|---|
| R1 | SAC model-free, 504k vs PPO model-free, 504k | +4.29 [+2.70, +5.52] | +19.47 [+8.45, +24.37] | +10.96 [+8.34, +13.09] |
| R2 | TD3 model-free, 504k vs PPO model-free, 504k | +5.40 [+5.08, +5.72] | +8.93 [+7.84, +11.71] | +10.64 [+8.02, +12.74] |
| C1 | SAC model-free, 504k vs FxLMS, best fixed step | +5.12 [+3.46, +6.53] | +18.84 [+7.46, +25.63] | +20.42 [+18.84, +22.50] |
| C2 | TD3 model-free, 504k vs FxLMS, best fixed step | +6.24 [+5.54, +6.95] | +8.29 [+6.60, +14.25] | +20.10 [+18.61, +22.14] |
| M1 | SAC model-free, 504k vs IMC + memory | +6.29 [+4.73, +7.73] | +22.91 [+11.77, +28.09] | +20.99 [+19.67, +22.71] |
| M2 | TD3 model-free, 504k vs IMC + memory | +7.41 [+7.04, +8.08] | +12.36 [+11.17, +16.27] | +20.68 [+19.33, +22.40] |

Per controller:

| Controller | J interp | J extrap | RMS interp [N] | vs fixed: J interp | vs fixed: post-switch 20 ms | steady | post-switch 20/50/100/200 ms | start-up | J +1 / +2 ms | seeds worse than passive (interp/extrap/+2 ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| FxLMS, best fixed step | -12.47 | -20.15 | 4.79 | — | — | -24.93 | -6.24/-9.31/-11.36/-12.70 | -7.44 | -12.51 / -12.50 | 0/0/0 |
| IMC + memory | -14.97 | -20.73 | 3.35 | -2.51 [-3.71, -0.81] | -1.16 [-1.52, -0.76] | -25.66 | -7.41/-11.72/-12.01/-10.63 | -9.92 | -14.85 / -14.51 | 0/0/0 |
| PPO supervising FxLMS (501,600) | -13.42 | -21.13 | 4.23 | -0.95 [-2.04, +0.08] | +0.49 [+0.30, +0.70] | -26.69 | -5.75/-9.77/-13.59/-14.70 | -7.44 | -13.37 / -13.28 | 0/0/0 |
| PPO model-free, 3M (plan 3) | -12.63 | -13.37 | 5.12 | -0.16 [-0.91, +1.15] | -0.21 [-0.75, +0.46] | -21.19 | -6.45/-8.16/-9.67/-11.26 | -8.18 | -12.15 / -3.94 | 0/1/4 |
| PPO model-free, 504k | -10.90 | -10.69 | 5.28 | +1.56 [-0.55, +4.53] | +0.84 [+0.08, +1.59] | -15.04 | -5.40/-6.80/-7.04/-7.54 | -6.33 | -10.81 / -7.31 | 0/0/1 |
| SAC model-free, 504k | -1.14 | 0.27 | 26.09 | +11.32 [+8.68, +15.19] | +5.12 [+3.46, +6.55] | 0.01 | -1.12/-1.36/-1.61/-1.77 | -1.08 | -1.08 / -0.98 | 2/2/2 |
| TD3 model-free, 504k | -0.87 | -0.05 | 16.44 | +11.59 [+8.78, +15.59] | +6.24 [+5.54, +6.95] | -0.00 | -0.00/-0.00/0.00/-0.00 | 0.00 | -0.87 / -0.87 | 0/0/0 |
| PPO 504k, final checkpoint | -11.01 | -10.90 | 5.26 | +1.46 [-0.56, +4.35] | +0.70 [+0.01, +1.40] | -14.84 | -5.54/-6.96/-7.28/-7.77 | -6.60 | -10.91 / -7.24 | 0/0/1 |
| SAC 504k, final checkpoint | 0.42 | 1.40 | 141.83 | +12.88 [+10.58, +16.31] | +1.60 [+0.40, +2.97] | 12.71 | -4.64/-3.45/-4.61/-5.60 | -3.62 | 0.72 / 1.45 | 10/10/10 |
| TD3 504k, final checkpoint | 1.87 | 2.13 | 270.94 | +14.34 [+12.00, +17.86] | +13.60 [+6.30, +21.45] | 25.46 | 7.35/8.79/7.13/9.51 | 0.80 | 1.95 / 2.10 | 10/10/10 |
