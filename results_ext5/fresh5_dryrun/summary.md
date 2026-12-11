# Confirmatory evaluation (ANALYSIS_PLAN_5.md) — DRY RUN, scratch bank

Plan SHA-256 dry-run; code 310ca7fa3e02bc9c74efb6f6084948b9e8066c2ef7ec3ea4203265e5c4d0aa62; bank seed 990301; per-hypothesis alpha 0.00625 (99.375 % two-sided intervals; directional tests one-sided at 0.3125 %); non-inferiority margin 1.00 dB. All primary observations present and finite.

Overall cost J on the interpolation bank, 10 log10(mean J_A / mean J_B) [dB]; X = (H-rand vs H-nom) - (FF-rand vs FF-nom).

| ID | contrast | delay | test | estimate [interval] (dB) | Monte Carlo error of endpoints (dB) | verdict |
|---|---|---|---|---|---|---|
| T2-F | FF-rand vs FF-nom | 2 ms | superiority | -7.49 [-11.28, -2.51] | 0.030 / 0.035 | randomised training better |
| T0-F | FF-rand vs FF-nom | 0 ms | noninferiority | -0.28 [-2.26, +0.92] | 0.010 / 0.006 | non-inferior within 1 dB |
| T2-H | H-rand vs H-nom | 2 ms | superiority | -9.04 [-13.49, -1.93] | 0.026 / 0.024 | randomised training better |
| T0-H | H-rand vs H-nom | 0 ms | noninferiority | -0.19 [-0.87, +0.31] | 0.004 / 0.002 | non-inferior within 1 dB |
| H0 | H-nom vs FF-nom | 0 ms | two-sided | -0.27 [-2.14, +1.24] | 0.005 / 0.005 | no detected difference |
| H2 | H-rand vs FF-rand | 2 ms | two-sided | -0.20 [-0.70, +0.27] | 0.004 / 0.002 | no detected difference |
| X0 | interaction | 0 ms | interaction | +0.09 [-1.45, +2.17] | 0.006 / 0.011 | no detected difference |
| X2 | interaction | 2 ms | interaction | -1.55 [-6.08, +5.46] | 0.031 / 0.041 | no detected difference |

Randomised training, feedforward policy: SUCCEEDS (requires both T2-F and T0-F; intersection-union test). This is a statement about the capped cost J, not about vibration performance in general (see the physical measures below).

Randomised training, history policy: SUCCEEDS (requires both T2-H and T0-H; intersection-union test). This is a statement about the capped cost J, not about vibration performance in general (see the physical measures below).

### Physical measures beside the primary results (descriptive; no verdicts)

Same contrasts, delays and 99.375 % paired intervals as above, on uncapped quantities of the interpolation bank: RMS transmitted force (10 log10 of the ratio of mean transmitted power over the scored blocks, i.e. of the pooled RMS force in dB), mean episode peak force (20 log10 of the ratio of mean peak |force|), and the share of scored blocks whose cost reached the cap (A / B, and the contrast in percentage points).

| ID | delay | RMS force [dB] | peak force [dB] | blocks at the cap, A / B [%] | contrast [pp] |
|---|---|---|---|---|---|
| T2-F | 2 ms | -21.94 [-28.77, -3.44] | -6.61 [-13.46, -0.13] | 0.2 / 5.2 | -4.99 [-15.12, -0.16] |
| T0-F | 0 ms | -0.22 [-1.99, +1.03] | +0.46 [-0.29, +1.61] | 0.2 / 0.2 | +0.00 [-0.05, +0.05] |
| T2-H | 2 ms | -24.52 [-30.63, -1.80] | -8.69 [-15.88, -0.37] | 0.2 / 8.9 | -8.73 [-28.80, -0.08] |
| T0-H | 0 ms | -0.43 [-1.40, +0.21] | -0.18 [-1.57, +0.77] | 0.2 / 0.3 | -0.05 [-0.18, +0.03] |
| H0 | 0 ms | -0.06 [-1.75, +1.53] | +0.20 [-1.10, +1.75] | 0.3 / 0.2 | +0.05 [-0.01, +0.18] |
| H2 | 2 ms | -0.30 [-0.79, +0.17] | -0.34 [-1.21, +0.18] | 0.2 / 0.2 | -0.00 [-0.05, +0.03] |
| X0 | 0 ms | -0.21 [-1.88, +1.67] | -0.64 [-2.44, +0.57] | — | -0.05 [-0.19, +0.03] |
| X2 | 2 ms | -2.58 [-18.46, +17.82] | -2.07 [-8.56, +6.20] | — | -3.74 [-20.14, +6.36] |

Per arm, interpolation bank: RMS transmitted force over the scored blocks, pooled over seeds and profiles [N]

| arm | 0.0 ms | 0.5 ms | 1.0 ms | 1.5 ms | 2.0 ms | 3.0 ms (stress) |
|---|---|---|---|---|---|---|
| FF-nom (plan 3 policies) | 4.12 | 4.18 | 4.36 | 22.77 | 49.45 | 140.35 |
| FF-rand | 4.01 | 3.96 | 3.93 | 3.93 | 3.96 | 29.21 |
| H-nom | 4.09 | 4.10 | 4.58 | 26.15 | 64.23 | 138.01 |
| H-rand | 3.89 | 3.84 | 3.81 | 3.80 | 3.82 | 3.98 |
| passive mount | 24.89 | 24.89 | 24.89 | 24.89 | 24.89 | 24.89 |

Per arm, interpolation bank: Mean episode peak transmitted force [N]

| arm | 0.0 ms | 0.5 ms | 1.0 ms | 1.5 ms | 2.0 ms | 3.0 ms (stress) |
|---|---|---|---|---|---|---|
| FF-nom (plan 3 policies) | 34.7 | 34.6 | 34.7 | 44.8 | 76.7 | 272.8 |
| FF-rand | 36.6 | 36.3 | 36.1 | 35.9 | 35.8 | 44.1 |
| H-nom | 35.5 | 35.5 | 36.1 | 54.0 | 93.6 | 233.4 |
| H-rand | 34.8 | 34.6 | 34.5 | 34.4 | 34.4 | 34.6 |
| passive mount | 61.1 | 61.1 | 61.1 | 61.1 | 61.1 | 61.1 |

Per arm, interpolation bank: Scored blocks at the cost cap [%]

| arm | 0.0 ms | 0.5 ms | 1.0 ms | 1.5 ms | 2.0 ms | 3.0 ms (stress) |
|---|---|---|---|---|---|---|
| FF-nom (plan 3 policies) | 0.2 | 0.2 | 0.2 | 1.3 | 5.2 | 29.8 |
| FF-rand | 0.2 | 0.2 | 0.2 | 0.2 | 0.2 | 1.9 |
| H-nom | 0.3 | 0.3 | 0.4 | 3.0 | 8.9 | 31.2 |
| H-rand | 0.2 | 0.2 | 0.2 | 0.2 | 0.2 | 0.2 |

## Exploratory (95 % intervals, unadjusted)

Non-inferiority at the stricter 0.5 dB margin (from the primary intervals): T0-F: no; T0-H: yes

### Contrasts at every delay (interpolation bank; 3 ms is outside the training range)

| delay | R-F | R-H | Hist-nom | Hist-rand | X |
|---|---|---|---|---|---|
| 0.0 ms | -0.28 [-1.65, +0.74] | -0.19 [-0.65, +0.18] | -0.27 [-1.58, +0.90] | -0.18 [-0.56, +0.15] | +0.09 [-1.13, +1.51] |
| 0.5 ms | -0.66 [-2.40, +0.61] | -0.37 [-0.84, +0.00] | -0.47 [-2.12, +0.94] | -0.19 [-0.55, +0.14] | +0.29 [-1.19, +2.09] |
| 1.0 ms | -1.26 [-3.50, +0.40] | -1.66 [-3.60, -0.37] | +0.20 [-2.46, +3.07] | -0.19 [-0.55, +0.13] | -0.39 [-3.27, +2.43] |
| 1.5 ms | -3.70 [-6.45, -0.41] | -5.66 [-9.31, -0.81] | +1.76 [-2.88, +5.31] | -0.19 [-0.55, +0.13] | -1.96 [-5.51, +2.73] |
| 2.0 ms | -7.49 [-10.20, -3.95] | -9.04 [-12.41, -3.17] | +1.35 [-3.68, +4.52] | -0.20 [-0.55, +0.13] | -1.55 [-4.76, +3.46] |
| 3.0 ms (stress) | -9.96 [-13.99, -6.40] | -13.27 [-15.33, -10.43] | +0.07 [-2.05, +2.02] | -3.24 [-7.30, -0.03] | -3.31 [-7.19, +1.00] |

### By speed band (block speed; interpolation bank: J over the blocks in the band, profiles with any, bands with fewer than 4 such profiles omitted; above 3000 rpm: the whole extrapolation bank)

| delay | band [rpm] | profiles | R-F | R-H | Hist-nom | Hist-rand |
|---|---|---|---|---|---|---|
| 0.0 ms | 1500-2000 | 15 | -0.05 [-1.33, +0.98] | -0.25 [-0.98, +0.23] | -0.23 [-1.57, +1.04] | -0.43 [-0.89, -0.04] |
| 0.0 ms | 2000-2500 | 11 | -0.79 [-2.70, +0.37] | -0.02 [-0.62, +0.50] | -0.27 [-2.01, +1.10] | +0.50 [+0.02, +1.21] |
| 0.0 ms | 3000-4800 (extrapolation) | 16 | -3.20 [-6.03, -0.44] | -1.63 [-3.68, -0.25] | -0.39 [-2.36, +1.14] | +1.19 [+0.13, +2.45] |
| 0.5 ms | 1500-2000 | 15 | -0.34 [-1.87, +0.86] | -0.42 [-1.16, +0.07] | -0.35 [-1.90, +1.08] | -0.43 [-0.89, -0.04] |
| 0.5 ms | 2000-2500 | 11 | -1.50 [-4.32, +0.18] | -0.28 [-0.89, +0.19] | -0.75 [-3.30, +1.11] | +0.47 [-0.01, +1.14] |
| 0.5 ms | 3000-4800 (extrapolation) | 16 | -9.83 [-12.50, -6.08] | -9.82 [-12.61, -5.74] | +1.25 [-2.63, +4.65] | +1.26 [+0.12, +2.66] |
| 1.0 ms | 1500-2000 | 15 | -0.72 [-2.59, +0.71] | -0.98 [-2.59, -0.12] | -0.17 [-2.28, +2.07] | -0.44 [-0.90, -0.03] |
| 1.0 ms | 2000-2500 | 11 | -2.82 [-6.80, -0.18] | -2.31 [-5.11, -0.41] | -0.06 [-4.38, +4.13] | +0.45 [-0.04, +1.08] |
| 1.0 ms | 3000-4800 (extrapolation) | 16 | -14.76 [-17.35, -11.97] | -13.65 [-16.88, -9.99] | +0.31 [-3.20, +3.52] | +1.43 [-0.28, +3.81] |
| 1.5 ms | 1500-2000 | 15 | -1.06 [-3.08, +0.53] | -3.78 [-7.71, -0.37] | +2.28 [-2.37, +6.78] | -0.44 [-0.91, -0.04] |
| 1.5 ms | 2000-2500 | 11 | -8.08 [-12.93, -1.34] | -7.52 [-11.80, -1.08] | -0.13 [-5.37, +4.82] | +0.43 [-0.07, +1.01] |
| 1.5 ms | 3000-4800 (extrapolation) | 16 | -9.56 [-14.27, -6.81] | -10.08 [-14.74, -7.02] | +0.06 [-1.62, +1.69] | -0.46 [-2.16, +1.40] |
| 2.0 ms | 1500-2000 | 15 | -2.84 [-5.95, +0.06] | -6.38 [-10.35, -0.82] | +3.08 [-3.29, +8.27] | -0.46 [-0.93, -0.03] |
| 2.0 ms | 2000-2500 | 11 | -12.11 [-15.90, -6.94] | -12.17 [-16.40, -5.18] | +0.48 [-4.96, +4.80] | +0.42 [-0.09, +0.97] |
| 2.0 ms | 3000-4800 (extrapolation) | 16 | -3.71 [-6.09, -2.12] | -6.34 [-9.78, -4.30] | +0.13 [-0.42, +0.63] | -2.50 [-5.27, -0.70] |
| 3.0 ms | 1500-2000 | 15 | -6.57 [-10.50, -3.23] | -10.14 [-13.21, -4.86] | +0.61 [-2.43, +3.46] | -2.96 [-6.62, -0.20] |
| 3.0 ms | 2000-2500 | 11 | -11.46 [-18.38, -7.04] | -16.25 [-19.18, -13.19] | -0.41 [-2.67, +1.70] | -5.20 [-11.04, +0.69] |
| 3.0 ms | 3000-4800 (extrapolation) | 16 | -0.00 [-0.01, +0.00] | -0.03 [-0.09, +0.00] | -0.00 [-0.00, +0.00] | -0.03 [-0.09, +0.01] |

### Extrapolation bank and post-switch residual (each hypothesis at its delay)

| ID | J extrapolation [dB] | RMS force extrapolation [dB] | post-switch residual, 20 ms ramps, contrast of means [dB] |
|---|---|---|---|
| T2-F | -3.71 [-6.14, -2.13] | -4.07 [-7.40, -1.98] | -0.95 [-3.39, +0.00] |
| T0-F | -3.20 [-6.03, -0.41] | -3.83 [-6.91, -0.50] | +0.06 [-0.32, +0.33] |
| T2-H | -6.34 [-9.78, -4.28] | -7.08 [-12.26, -3.74] | -3.83 [-9.55, -0.19] |
| T0-H | -1.63 [-3.68, -0.26] | -2.00 [-4.50, -0.34] | +0.07 [-0.04, +0.19] |
| H0 | -0.39 [-2.37, +1.16] | -0.48 [-2.56, +1.37] | -0.07 [-0.44, +0.16] |
| H2 | -2.50 [-5.24, -0.70] | -3.58 [-8.48, -0.29] | -0.05 [-0.19, +0.09] |
| X0 | +1.58 [-0.60, +3.93] | +1.83 [-0.62, +4.21] | +0.01 [-0.25, +0.39] |
| X2 | -2.64 [-5.45, -0.66] | -3.00 [-8.49, +1.21] | -2.88 [-7.32, +0.23] |

### Delay step within an episode (interpolation bank; the delay changes at the start of scored block 137, i.e. episode block 237: 4.74 s after the episode starts, including the 1.5 s warm-up, = 3.24 s on the profile clock)

Excess = 10 log10(mean J after the step / mean J of the same episodes held at the post-step delay throughout).

| arm | 0→2 ms: excess 0.5 s / 1 s [dB] | 2→0 ms: excess 0.5 s / 1 s [dB] |
|---|---|---|
| FF-nom (plan 3 policies) | -0.08 [-3.38, +4.55] / +0.39 [-1.76, +3.28] | +10.34 [+6.57, +14.57] / +5.30 [+2.32, +9.08] |
| FF-rand | +8.25 [+6.95, +9.46] / +2.99 [+1.93, +4.81] | +8.09 [+6.72, +9.27] / +2.78 [+1.72, +4.57] |
| H-nom | -2.62 [-5.88, +6.41] / -1.68 [-3.98, +3.11] | +13.16 [+7.37, +17.07] / +7.42 [+2.18, +12.03] |
| H-rand | +8.72 [+7.53, +9.69] / +2.80 [+1.73, +4.75] | +9.00 [+7.69, +10.03] / +3.06 [+1.93, +5.09] |
| excess H-rand - FF-rand | +0.47 [-0.53, +1.51] / -0.20 [-0.67, +0.38] | +0.91 [-0.01, +1.86] / +0.28 [-0.23, +0.89] |
| excess H-nom - FF-nom (plan 3 policies) | -2.54 [-6.44, +3.95] / -2.07 [-4.98, +1.92] | +2.81 [-1.35, +5.81] / +2.12 [-1.84, +5.21] |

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
