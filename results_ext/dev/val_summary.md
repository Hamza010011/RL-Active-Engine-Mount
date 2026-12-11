Validation set (48 profiles), seed 10001

| A | B | paper: 10log10(mean A / mean B) [95% CI] | mean of per-profile dB ratios |
|---|---|---|---|
| ETS (FxLMS supervision) | FxLMS fixed | -0.54 [-0.94, -0.17] | -0.75 |
| PPO (FxLMS supervision) | FxLMS fixed | -0.58 [-1.09, -0.13] | -0.75 |
| IMC | FxLMS fixed | -0.41 [-0.89, +0.11] | +0.06 |
| IMC+memory | FxLMS fixed | -1.70 [-2.38, -1.00] | -1.27 |
| inverse (residual) | FxLMS fixed | +0.13 [-0.57, +0.85] | +0.73 |
| IMC+memory | PPO (FxLMS supervision) | -1.12 [-1.52, -0.62] | -0.52 |
| IMC+memory | ETS (FxLMS supervision) | -1.17 [-1.63, -0.61] | -0.51 |
| IMC+memory | IMC | -1.29 [-1.75, -0.84] | -1.33 |
