# Confirmatory evaluation (ANALYSIS_PLAN_5.md) — DRY RUN, scratch bank

Plan SHA-256 dry-run; code 81c24da2b75e9841a334f0f58cc01e8feb78d3f8e33d66dc358aceb32a3d8f87; bank seed 990301; per-hypothesis alpha 0.00625 (99.375 % two-sided intervals; directional tests one-sided at 0.3125 %); non-inferiority margin 1.00 dB. All primary observations present and finite.

Overall cost J on the interpolation bank, 10 log10(mean J_A / mean J_B) [dB]; X = (H-rand vs H-nom) - (FF-rand vs FF-nom).

| ID | contrast | delay | test | estimate [interval] (dB) | Monte Carlo error of endpoints (dB) | verdict |
|---|---|---|---|---|---|---|
| T2-F | FF-rand vs FF-nom | 2 ms | superiority | -7.49 [-11.05, -2.58] | 0.034 / 0.026 | randomised training better |
| T0-F | FF-rand vs FF-nom | 0 ms | noninferiority | -0.28 [-2.13, +1.04] | 0.010 / 0.004 | not shown non-inferior |
| T2-H | H-rand vs H-nom | 2 ms | superiority | -9.04 [-13.49, -1.88] | 0.023 / 0.019 | randomised training better |
| T0-H | H-rand vs H-nom | 0 ms | noninferiority | -0.19 [-0.86, +0.33] | 0.005 / 0.004 | non-inferior within 1 dB |
| H0 | H-nom vs FF-nom | 0 ms | two-sided | -0.27 [-2.14, +1.11] | 0.011 / 0.004 | no detected difference |
| H2 | H-rand vs FF-rand | 2 ms | two-sided | -0.20 [-0.76, +0.29] | 0.004 / 0.002 | no detected difference |
| X0 | interaction | 0 ms | interaction | +0.09 [-1.44, +2.01] | 0.013 / 0.016 | no detected difference |
| X2 | interaction | 2 ms | interaction | -1.55 [-7.74, +6.00] | 0.030 / 0.042 | no detected difference |

Randomised training, feedforward policy: does not succeed (requires both T2-F and T0-F; intersection-union test).

Randomised training, history policy: SUCCEEDS (requires both T2-H and T0-H; intersection-union test).

## Exploratory (95 % intervals, unadjusted)

Non-inferiority at the stricter 0.5 dB margin (from the primary intervals): T0-F: no; T0-H: yes

### Contrasts at every delay (interpolation bank; 3 ms is outside the training range)

| delay | R-F | R-H | Hist-nom | Hist-rand | X |
|---|---|---|---|---|---|
| 0.0 ms | -0.28 [-1.58, +0.78] | -0.19 [-0.65, +0.20] | -0.27 [-1.58, +0.83] | -0.18 [-0.56, +0.15] | +0.09 [-1.10, +1.44] |
| 0.5 ms | -0.66 [-2.31, +0.65] | -0.37 [-0.82, +0.02] | -0.47 [-2.12, +0.87] | -0.19 [-0.57, +0.15] | +0.29 [-1.15, +1.98] |
| 1.0 ms | -1.26 [-3.40, +0.41] | -1.66 [-3.55, -0.40] | +0.20 [-2.39, +2.87] | -0.19 [-0.58, +0.15] | -0.39 [-3.08, +2.22] |
| 1.5 ms | -3.70 [-6.31, -0.57] | -5.66 [-9.30, -0.85] | +1.76 [-3.88, +6.33] | -0.19 [-0.58, +0.15] | -1.96 [-6.61, +3.81] |
| 2.0 ms | -7.49 [-10.08, -3.97] | -9.04 [-12.38, -3.31] | +1.35 [-4.29, +5.69] | -0.20 [-0.59, +0.15] | -1.55 [-5.90, +4.11] |
| 3.0 ms (stress) | -9.96 [-13.84, -6.44] | -13.27 [-15.31, -10.48] | +0.07 [-2.59, +2.55] | -3.24 [-7.21, -0.05] | -3.31 [-7.62, +1.64] |

### By speed band (block speed; interpolation bank: J over the blocks in the band, profiles with any, bands with fewer than 4 such profiles omitted; above 3000 rpm: the whole extrapolation bank)

| delay | band [rpm] | profiles | R-F | R-H | Hist-nom | Hist-rand |
|---|---|---|---|---|---|---|
| 0.0 ms | 1500-2000 | 15 | -0.05 [-1.26, +1.01] | -0.25 [-0.94, +0.27] | -0.23 [-1.53, +0.93] | -0.43 [-0.92, -0.03] |
| 0.0 ms | 2000-2500 | 11 | -0.79 [-2.60, +0.42] | -0.02 [-0.62, +0.51] | -0.27 [-2.04, +1.07] | +0.50 [-0.00, +1.19] |
| 0.0 ms | 3000-4800 (extrapolation) | 16 | -3.20 [-5.87, -0.55] | -1.63 [-3.94, +0.08] | -0.39 [-3.31, +2.68] | +1.19 [+0.21, +2.31] |
| 0.5 ms | 1500-2000 | 15 | -0.34 [-1.80, +0.89] | -0.42 [-1.11, +0.10] | -0.35 [-1.87, +0.97] | -0.43 [-0.92, -0.03] |
| 0.5 ms | 2000-2500 | 11 | -1.50 [-4.20, +0.21] | -0.28 [-0.90, +0.21] | -0.75 [-3.36, +1.08] | +0.47 [-0.05, +1.12] |
| 0.5 ms | 3000-4800 (extrapolation) | 16 | -9.83 [-12.58, -5.98] | -9.82 [-12.61, -5.65] | +1.25 [-2.44, +4.77] | +1.26 [+0.19, +2.51] |
| 1.0 ms | 1500-2000 | 15 | -0.72 [-2.51, +0.74] | -0.98 [-2.62, -0.09] | -0.17 [-2.20, +1.92] | -0.44 [-0.93, -0.03] |
| 1.0 ms | 2000-2500 | 11 | -2.82 [-6.69, -0.21] | -2.31 [-4.98, -0.46] | -0.06 [-4.19, +3.96] | +0.45 [-0.10, +1.06] |
| 1.0 ms | 3000-4800 (extrapolation) | 16 | -14.76 [-17.62, -11.38] | -13.65 [-16.66, -10.22] | +0.31 [-2.84, +3.31] | +1.43 [-1.39, +4.14] |
| 1.5 ms | 1500-2000 | 15 | -1.06 [-2.98, +0.54] | -3.78 [-7.82, -0.36] | +2.28 [-2.19, +6.51] | -0.44 [-0.94, -0.02] |
| 1.5 ms | 2000-2500 | 11 | -8.08 [-12.83, -1.60] | -7.52 [-11.70, -1.17] | -0.13 [-7.52, +6.53] | +0.43 [-0.13, +1.02] |
| 1.5 ms | 3000-4800 (extrapolation) | 16 | -9.56 [-14.33, -6.81] | -10.08 [-14.67, -7.15] | +0.06 [-1.41, +1.48] | -0.46 [-3.07, +1.96] |
| 2.0 ms | 1500-2000 | 15 | -2.84 [-5.90, +0.02] | -6.38 [-10.42, -0.83] | +3.08 [-2.97, +7.92] | -0.46 [-0.97, -0.02] |
| 2.0 ms | 2000-2500 | 11 | -12.11 [-15.82, -7.09] | -12.17 [-16.39, -5.49] | +0.48 [-6.15, +5.77] | +0.42 [-0.14, +0.99] |
| 2.0 ms | 3000-4800 (extrapolation) | 16 | -3.71 [-6.14, -2.07] | -6.34 [-9.83, -4.25] | +0.13 [-0.36, +0.59] | -2.50 [-5.93, -0.05] |
| 3.0 ms | 1500-2000 | 15 | -6.57 [-10.31, -3.28] | -10.14 [-13.28, -4.64] | +0.61 [-4.24, +5.50] | -2.96 [-6.68, -0.20] |
| 3.0 ms | 2000-2500 | 11 | -11.46 [-18.26, -7.03] | -16.25 [-19.22, -13.25] | -0.41 [-2.75, +1.55] | -5.20 [-10.85, +0.71] |
| 3.0 ms | 3000-4800 (extrapolation) | 16 | -0.00 [-0.01, +0.00] | -0.03 [-0.09, +0.00] | -0.00 [-0.00, +0.00] | -0.03 [-0.09, +0.01] |

### Transmitted power, extrapolation bank, post-switch residual (each two-arm hypothesis at its delay)

| ID | transmitted power, interpolation [dB] | J extrapolation [dB] | post-switch residual, 20 ms ramps, A - B [dB] |
|---|---|---|---|
| T2-F | -21.94 [-26.90, -8.86] | -3.71 [-6.15, -2.06] | -0.95 [-3.39, -0.02] |
| T0-F | -0.22 [-1.41, +0.84] | -3.20 [-5.84, -0.55] | +0.06 [-0.29, +0.33] |
| T2-H | -24.52 [-28.98, -10.35] | -6.34 [-9.80, -4.22] | -3.83 [-9.59, -0.20] |
| T0-H | -0.43 [-1.05, +0.10] | -1.63 [-3.89, +0.05] | +0.07 [-0.05, +0.20] |
| H0 | -0.06 [-1.31, +1.06] | -0.39 [-3.30, +2.61] | -0.07 [-0.44, +0.16] |
| H2 | -0.30 [-0.72, +0.08] | -2.50 [-5.80, +0.02] | -0.05 [-0.21, +0.11] |
| X0 | -0.21 [-1.45, +1.08] | +1.58 [-1.58, +4.66] | — |
| X2 | -2.58 [-14.91, +10.56] | -2.64 [-5.91, -0.07] | — |

### Delay step within an episode (interpolation bank; step at 4.74 s, i.e. scored block 137)

Excess = 10 log10(mean J after the step / mean J of the same episodes held at the post-step delay throughout).

| arm | 0→2 ms: excess 0.5 s / 1 s [dB] | 2→0 ms: excess 0.5 s / 1 s [dB] |
|---|---|---|
| FF-nom (plan 3 policies) | -0.08 [-3.83, +5.35] / +0.39 [-3.12, +4.76] | +10.34 [+5.95, +14.40] / +5.30 [+2.07, +8.97] |
| FF-rand | +8.25 [+6.95, +9.44] / +2.99 [+1.87, +4.83] | +8.09 [+6.68, +9.31] / +2.78 [+1.68, +4.60] |
| H-nom | -2.62 [-6.79, +7.46] / -1.68 [-6.12, +5.56] | +13.16 [+7.49, +16.95] / +7.42 [+2.22, +11.99] |
| H-rand | +8.72 [+7.48, +9.75] / +2.80 [+1.69, +4.73] | +9.00 [+7.65, +10.11] / +3.06 [+1.90, +5.08] |
| excess H-rand - FF-rand | +0.47 [-0.51, +1.41] / -0.20 [-0.77, +0.45] | +0.91 [-0.10, +1.88] / +0.28 [-0.28, +0.95] |
| excess H-nom - FF-nom (plan 3 policies) | -2.54 [-9.01, +7.04] / -2.07 [-8.12, +5.35] | +2.81 [-3.96, +8.29] / +2.12 [-4.02, +7.51] |

### Per controller (interpolation bank unless stated)

| controller | J at 0 / 0.5 / 1 / 1.5 / 2 / 3 ms [dB] | J extrap 0 / 2 ms [dB] | seeds above passive power at 0 / 2 / 3 ms | steady [dB] | post-switch 20 ms ramps [dB] | start-up [dB] | projection/resets |
|---|---|---|---|---|---|---|---|
| FF-nom (plan 3 policies) | -14.51 / -14.26 / -13.72 / -11.28 / -7.41 / -1.43 | -14.53 / 2.66 | 0 / 5 / 9 | -20.49 | -5.82 | -7.76 | 118590 |
| FF-rand | -14.79 / -14.92 / -14.98 / -14.98 / -14.91 / -11.39 | -17.73 / -1.05 | 0 / 0 / 2 | -20.80 | -5.76 | -7.51 | 54247 |
| H-nom | -14.78 / -14.74 / -13.52 / -9.51 / -6.06 / -1.36 | -14.92 / 2.79 | 0 / 4 / 7 | -21.03 | -5.90 | -8.32 | 105370 |
| H-rand | -14.97 / -15.11 / -15.17 / -15.17 / -15.10 / -14.63 | -16.54 / -3.55 | 0 / 0 / 0 | -21.77 | -5.83 | -7.78 | 45718 |
| FF-rand, final checkpoint | -14.76 / -14.89 / -14.95 / -14.95 / -14.88 / -11.50 | -17.73 / -1.11 | 0 / 0 / 2 | -20.68 | -5.76 | -7.51 | 53948 |
| H-nom, final checkpoint | -14.71 / -14.67 / -13.62 / -9.60 / -6.49 / -1.21 | -14.78 / 2.80 | 0 / 4 / 7 | -20.98 | -5.88 | -8.31 | 102267 |
| H-rand, final checkpoint | -14.97 / -15.10 / -15.16 / -15.15 / -15.08 / -14.61 | -16.75 / -3.16 | 0 / 0 / 0 | -21.57 | -5.83 | -7.79 | 46558 |
| FxLMS, fixed step | -15.38 / -15.38 / -15.35 / -15.29 / -15.19 / -13.37 | -19.44 / -4.41 | 0 / 0 / 0 | -26.36 | -5.19 | -7.42 | 220 |
| IMC + memory (plan 3 fit) | -16.54 / -16.54 / -16.51 / -16.43 / -16.29 / -3.14 | -20.44 / 3.01 | 0 / 0 / 1 | -25.43 | -6.63 | -9.71 | 9637 |
| IMC + memory (refit over delays) | -16.22 / -16.23 / -16.20 / -16.15 / -16.04 / -3.95 | -20.10 / 3.00 | 0 / 0 / 1 | -25.47 | -6.42 | -9.71 | 9340 |

### Training wall time (one core, two jobs on a two-core machine; validation scoring separate)

| arm | training [min per seed] | validation scoring [min per seed] |
|---|---|---|
| FF-rand | 8.5 | 0.7 |
| H-nom | 14.9 | 0.6 |
| H-rand | 11.8 | 0.8 |

Fixed-step FxLMS: the step re-selected for mean validation cost over the five delays equals plan 3's step, so one FxLMS reference is evaluated.
