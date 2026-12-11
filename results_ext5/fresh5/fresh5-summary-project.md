# Plan 5: confirmatory evaluation, run once (2026-12-03, 15:10:49-15:22:11 UTC)

Preconditions passed: plan frozen 15:05 UTC (SHA-256 63d0ba7a...), MANIFEST_5.json written 15:06, plans 3 and 4 replayed identically in a separate copy at 15:10 (results_ext5/FROZEN_CHECK.md). Independent recomputation from eval.npz (own index bootstrap, 20,000 resamples): all eight point estimates identical, interval endpoints within 0.09 dB, same verdicts.

Plan SHA-256 63d0ba7ad5698e775739a8875dfbf20f8eb68e41f699f189feae99130058ab4f; code 310ca7fa3e02bc9c74efb6f6084948b9e8066c2ef7ec3ea4203265e5c4d0aa62; bank seed 80001; per-hypothesis alpha 0.00625 (99.375 % two-sided intervals; directional tests one-sided at 0.3125 %); non-inferiority margin 1.00 dB. All primary observations present and finite.

Overall cost J on the interpolation bank, 10 log10(mean J_A / mean J_B) [dB]; X = (H-rand vs H-nom) - (FF-rand vs FF-nom).

| ID | contrast | delay | test | estimate [interval] (dB) | Monte Carlo error of endpoints (dB) | verdict |
|---|---|---|---|---|---|---|
| T2-F | FF-rand vs FF-nom | 2 ms | superiority | -11.07 [-13.63, -7.57] | 0.011 / 0.022 | randomised training better |
| T0-F | FF-rand vs FF-nom | 0 ms | noninferiority | -0.73 [-2.96, +0.49] | 0.019 / 0.003 | non-inferior within 1 dB |
| T2-H | H-rand vs H-nom | 2 ms | superiority | -11.60 [-14.85, -5.53] | 0.014 / 0.050 | randomised training better |
| T0-H | H-rand vs H-nom | 0 ms | noninferiority | -0.29 [-0.82, +0.23] | 0.003 / 0.005 | non-inferior within 1 dB |
| H0 | H-nom vs FF-nom | 0 ms | two-sided | -0.39 [-2.46, +1.10] | 0.016 / 0.005 | no detected difference |
| H2 | H-rand vs FF-rand | 2 ms | two-sided | +0.02 [-0.40, +0.48] | 0.002 / 0.004 | no detected difference |
| X0 | interaction | 0 ms | interaction | +0.44 [-1.13, +2.78] | 0.008 / 0.018 | no detected difference |
| X2 | interaction | 2 ms | interaction | -0.53 [-4.61, +5.78] | 0.027 / 0.043 | no detected difference |

Randomised training, feedforward policy: SUCCEEDS (requires both T2-F and T0-F; intersection-union test). This is a statement about the capped cost J, not about vibration performance in general (see the physical measures below).

Randomised training, history policy: SUCCEEDS (requires both T2-H and T0-H; intersection-union test). This is a statement about the capped cost J, not about vibration performance in general (see the physical measures below).

### Physical measures beside the primary results (descriptive; no verdicts)

Same contrasts, delays and 99.375 % paired intervals as above, on uncapped quantities of the interpolation bank: RMS transmitted force (10 log10 of the ratio of mean transmitted power over the scored blocks, i.e. of the pooled RMS force in dB), mean episode peak force (20 log10 of the ratio of mean peak |force|), and the share of scored blocks whose cost reached the cap (A / B, and the contrast in percentage points).

| ID | delay | RMS force [dB] | peak force [dB] | blocks at the cap, A / B [%] | contrast [pp] |
|---|---|---|---|---|---|
| T2-F | 2 ms | -27.12 [-32.04, -17.92] | -11.49 [-17.14, -4.82] | 0.2 / 13.5 | -13.31 [-25.12, -4.38] |
| T0-F | 0 ms | -0.40 [-2.08, +0.60] | -0.26 [-0.80, +0.19] | 0.2 / 0.2 | -0.02 [-0.06, +0.02] |
| T2-H | 2 ms | -28.85 [-34.14, -13.01] | -12.37 [-19.03, -2.78] | 0.2 / 17.0 | -16.78 [-37.71, -1.95] |
| T0-H | 0 ms | -0.50 [-1.42, +0.08] | -0.80 [-2.04, -0.03] | 0.2 / 0.2 | -0.04 [-0.13, +0.01] |
| H0 | 0 ms | +0.07 [-1.56, +1.59] | +0.64 [-0.30, +2.08] | 0.2 / 0.2 | +0.04 [-0.02, +0.13] |
| H2 | 2 ms | -0.03 [-0.55, +0.36] | +0.16 [-0.23, +0.59] | 0.2 / 0.2 | +0.02 [-0.01, +0.05] |
| X0 | 0 ms | -0.09 [-1.66, +1.69] | -0.54 [-1.94, +0.41] | — | -0.02 [-0.11, +0.05] |
| X2 | 2 ms | -1.72 [-10.32, +13.49] | -0.88 [-7.82, +8.66] | — | -3.47 [-23.05, +14.18] |

Per arm, interpolation bank: RMS transmitted force over the scored blocks, pooled over seeds and profiles [N]

| arm | 0.0 ms | 0.5 ms | 1.0 ms | 1.5 ms | 2.0 ms | 3.0 ms (stress) |
|---|---|---|---|---|---|---|
| FF-nom (plan 3 policies) | 3.68 | 3.76 | 11.48 | 41.28 | 79.07 | 183.39 |
| FF-rand | 3.52 | 3.48 | 3.46 | 3.46 | 3.48 | 62.46 |
| H-nom | 3.71 | 3.79 | 9.45 | 46.15 | 96.09 | 169.76 |
| H-rand | 3.51 | 3.47 | 3.45 | 3.45 | 3.47 | 43.16 |
| passive mount | 18.62 | 18.62 | 18.62 | 18.62 | 18.62 | 18.62 |

Per arm, interpolation bank: Mean episode peak transmitted force [N]

| arm | 0.0 ms | 0.5 ms | 1.0 ms | 1.5 ms | 2.0 ms | 3.0 ms (stress) |
|---|---|---|---|---|---|---|
| FF-nom (plan 3 policies) | 29.8 | 29.8 | 32.6 | 51.6 | 108.1 | 322.6 |
| FF-rand | 29.0 | 28.8 | 28.8 | 28.8 | 28.8 | 69.5 |
| H-nom | 32.1 | 32.4 | 36.0 | 61.8 | 121.9 | 273.9 |
| H-rand | 29.3 | 29.2 | 29.2 | 29.3 | 29.3 | 44.3 |
| passive mount | 48.3 | 48.3 | 48.3 | 48.3 | 48.3 | 48.3 |

Per arm, interpolation bank: Scored blocks at the cost cap [%]

| arm | 0.0 ms | 0.5 ms | 1.0 ms | 1.5 ms | 2.0 ms | 3.0 ms (stress) |
|---|---|---|---|---|---|---|
| FF-nom (plan 3 policies) | 0.2 | 0.2 | 0.7 | 4.3 | 13.5 | 48.7 |
| FF-rand | 0.2 | 0.2 | 0.2 | 0.2 | 0.2 | 7.1 |
| H-nom | 0.2 | 0.3 | 1.1 | 5.8 | 17.0 | 49.1 |
| H-rand | 0.2 | 0.2 | 0.2 | 0.2 | 0.2 | 2.5 |

## Exploratory (95 % intervals, unadjusted)

Non-inferiority at the stricter 0.5 dB margin (from the primary intervals): T0-F: yes; T0-H: yes

### Contrasts at every delay (interpolation bank; 3 ms is outside the training range)

| delay | R-F | R-H | Hist-nom | Hist-rand | X |
|---|---|---|---|---|---|
| 0.0 ms | -0.73 [-2.28, +0.37] | -0.29 [-0.66, +0.08] | -0.39 [-1.85, +0.84] | +0.05 [-0.29, +0.37] | +0.44 [-0.88, +2.07] |
| 0.5 ms | -1.31 [-3.31, +0.19] | -0.63 [-1.39, -0.13] | -0.65 [-2.59, +1.09] | +0.03 [-0.29, +0.35] | +0.68 [-1.16, +2.80] |
| 1.0 ms | -3.13 [-5.48, -0.49] | -3.10 [-5.82, -0.76] | -0.01 [-3.29, +3.22] | +0.02 [-0.29, +0.34] | +0.03 [-3.28, +3.47] |
| 1.5 ms | -7.37 [-10.02, -3.46] | -7.83 [-10.77, -3.69] | +0.48 [-2.95, +3.15] | +0.02 [-0.28, +0.34] | -0.45 [-3.28, +3.08] |
| 2.0 ms | -11.07 [-12.95, -8.68] | -11.60 [-14.01, -7.69] | +0.56 [-3.38, +3.34] | +0.02 [-0.28, +0.34] | -0.53 [-3.42, +3.47] |
| 3.0 ms (stress) | -7.81 [-11.86, -5.32] | -11.09 [-15.04, -7.75] | -0.06 [-1.14, +0.95] | -3.34 [-7.15, -0.23] | -3.28 [-7.15, -0.07] |

### By speed band (block speed; interpolation bank: J over the blocks in the band, profiles with any, bands with fewer than 4 such profiles omitted; above 3000 rpm: the whole extrapolation bank)

| delay | band [rpm] | profiles | R-F | R-H | Hist-nom | Hist-rand |
|---|---|---|---|---|---|---|
| 0.0 ms | 1000-1500 | 7 | +0.07 [-1.04, +1.14] | +0.78 [-0.12, +1.99] | -0.35 [-1.31, +0.61] | +0.36 [-0.32, +1.36] |
| 0.0 ms | 1500-2000 | 48 | -0.44 [-1.85, +0.60] | -0.35 [-0.96, +0.17] | -0.11 [-1.43, +1.06] | -0.03 [-0.44, +0.43] |
| 0.0 ms | 2000-2500 | 45 | -1.35 [-3.40, +0.24] | -0.55 [-1.03, -0.07] | -0.79 [-2.69, +0.87] | +0.01 [-0.42, +0.44] |
| 0.0 ms | 2500-3000 | 9 | -2.13 [-4.53, -0.21] | +0.23 [-0.49, +1.00] | -1.30 [-3.59, +0.64] | +1.05 [+0.31, +1.80] |
| 0.0 ms | 3000-4800 (extrapolation) | 64 | -3.75 [-6.51, -0.76] | -1.73 [-2.98, -0.57] | -0.68 [-2.13, +1.14] | +1.33 [+0.18, +2.58] |
| 0.5 ms | 1000-1500 | 7 | +0.03 [-1.13, +1.11] | +0.59 [-0.26, +1.71] | -0.26 [-1.27, +0.77] | +0.30 [-0.35, +1.27] |
| 0.5 ms | 1500-2000 | 48 | -0.77 [-2.52, +0.51] | -0.48 [-1.08, +0.02] | -0.33 [-1.98, +1.09] | -0.04 [-0.45, +0.39] |
| 0.5 ms | 2000-2500 | 45 | -2.35 [-5.11, -0.07] | -0.91 [-1.47, -0.39] | -1.45 [-4.02, +0.85] | -0.01 [-0.42, +0.40] |
| 0.5 ms | 2500-3000 | 9 | -3.90 [-6.57, -0.94] | -1.65 [-5.63, +0.41] | -1.26 [-4.43, +2.73] | +0.99 [+0.22, +1.73] |
| 0.5 ms | 3000-4800 (extrapolation) | 64 | -11.48 [-13.92, -8.28] | -11.67 [-13.73, -8.66] | +1.54 [-2.41, +5.11] | +1.36 [+0.12, +2.70] |
| 1.0 ms | 1000-1500 | 7 | -0.21 [-1.66, +1.03] | +0.45 [-0.47, +1.59] | -0.41 [-1.74, +0.78] | +0.24 [-0.39, +1.15] |
| 1.0 ms | 1500-2000 | 48 | -1.25 [-3.45, +0.39] | -1.37 [-3.19, -0.20] | +0.07 [-2.47, +2.85] | -0.05 [-0.46, +0.37] |
| 1.0 ms | 2000-2500 | 45 | -4.55 [-7.84, -0.74] | -4.47 [-7.85, -1.18] | -0.11 [-5.03, +4.54] | -0.03 [-0.43, +0.39] |
| 1.0 ms | 2500-3000 | 9 | -10.45 [-14.02, -4.59] | -7.27 [-11.82, -1.61] | -2.20 [-7.10, +2.41] | +0.98 [+0.17, +1.70] |
| 1.0 ms | 3000-4800 (extrapolation) | 64 | -14.33 [-17.14, -11.76] | -14.61 [-17.10, -11.53] | +0.13 [-3.01, +2.83] | -0.16 [-2.43, +2.66] |
| 1.5 ms | 1000-1500 | 7 | -0.55 [-2.22, +0.82] | -4.39 [-8.50, +0.89] | +4.02 [-1.69, +8.49] | +0.18 [-0.43, +1.04] |
| 1.5 ms | 1500-2000 | 48 | -3.08 [-5.92, -0.08] | -4.66 [-8.25, -0.67] | +1.52 [-2.77, +4.57] | -0.06 [-0.47, +0.36] |
| 1.5 ms | 2000-2500 | 45 | -10.57 [-13.74, -4.47] | -10.67 [-13.91, -5.15] | +0.05 [-4.64, +4.80] | -0.04 [-0.45, +0.37] |
| 1.5 ms | 2500-3000 | 9 | -14.52 [-17.55, -10.36] | -12.61 [-15.98, -7.78] | -0.90 [-4.62, +2.28] | +1.01 [+0.16, +1.75] |
| 1.5 ms | 3000-4800 (extrapolation) | 64 | -8.12 [-10.47, -6.44] | -8.98 [-12.45, -6.41] | -0.02 [-1.45, +1.33] | -0.88 [-3.43, +1.20] |
| 2.0 ms | 1000-1500 | 7 | -6.47 [-10.15, -0.91] | -7.36 [-11.13, -0.17] | +1.02 [-7.84, +8.28] | +0.13 [-0.48, +0.96] |
| 2.0 ms | 1500-2000 | 48 | -6.40 [-9.05, -3.19] | -8.05 [-11.29, -2.52] | +1.57 [-3.84, +5.04] | -0.07 [-0.49, +0.36] |
| 2.0 ms | 2000-2500 | 45 | -14.62 [-16.64, -11.83] | -15.11 [-17.65, -10.61] | +0.44 [-4.38, +3.98] | -0.06 [-0.47, +0.36] |
| 2.0 ms | 2500-3000 | 9 | -16.97 [-18.93, -14.75] | -15.38 [-17.89, -12.24] | -0.50 [-3.31, +1.85] | +1.09 [+0.16, +1.90] |
| 2.0 ms | 3000-4800 (extrapolation) | 64 | -3.09 [-4.81, -1.93] | -5.03 [-6.47, -3.84] | +0.12 [-0.26, +0.47] | -1.82 [-3.03, -0.52] |
| 3.0 ms | 1000-1500 | 7 | -5.97 [-12.05, -3.00] | -8.22 [-13.76, -3.32] | -0.90 [-2.85, +1.03] | -3.15 [-8.65, +0.56] |
| 3.0 ms | 1500-2000 | 48 | -7.59 [-11.30, -4.98] | -10.47 [-14.02, -6.91] | -0.12 [-1.93, +1.44] | -2.99 [-6.29, -0.12] |
| 3.0 ms | 2000-2500 | 45 | -8.49 [-16.78, -5.46] | -13.45 [-19.23, -8.97] | +0.04 [-1.04, +1.10] | -4.92 [-11.35, -0.62] |
| 3.0 ms | 2500-3000 | 9 | -6.22 [-10.72, -3.69] | -8.35 [-13.75, -5.17] | -0.09 [-0.95, +0.79] | -2.22 [-6.56, +1.20] |
| 3.0 ms | 3000-4800 (extrapolation) | 64 | -0.00 [-0.01, +0.01] | -0.05 [-0.14, +0.00] | +0.00 [-0.00, +0.01] | -0.05 [-0.14, +0.01] |

### Extrapolation bank and post-switch residual (each hypothesis at its delay)

| ID | J extrapolation [dB] | RMS force extrapolation [dB] | post-switch residual, 20 ms ramps, contrast of means [dB] |
|---|---|---|---|
| T2-F | -3.09 [-4.71, -1.93] | -3.52 [-5.97, -1.81] | -2.54 [-6.00, -0.56] |
| T0-F | -3.75 [-6.48, -0.74] | -13.02 [-20.39, -0.81] | -0.04 [-0.62, +0.30] |
| T2-H | -5.03 [-6.45, -3.87] | -5.87 [-8.92, -3.17] | -5.87 [-11.32, -1.19] |
| T0-H | -1.73 [-2.96, -0.58] | -1.83 [-3.17, -0.57] | +0.03 [-0.12, +0.15] |
| H0 | -0.68 [-2.12, +1.16] | -9.72 [-16.94, +1.23] | -0.14 [-0.65, +0.18] |
| H2 | -1.82 [-3.00, -0.55] | -2.91 [-5.86, -0.53] | -0.00 [-0.19, +0.17] |
| X0 | +2.01 [-0.69, +4.14] | +11.20 [-0.63, +18.29] | +0.07 [-0.32, +0.66] |
| X2 | -1.94 [-3.25, -0.49] | -2.35 [-5.84, +0.93] | -3.33 [-7.94, +0.29] |

### Delay step within an episode (interpolation bank; the delay changes at the start of scored block 137, i.e. episode block 237: 4.74 s after the episode starts, including the 1.5 s warm-up, = 3.24 s on the profile clock)

Excess = 10 log10(mean J after the step / mean J of the same episodes held at the post-step delay throughout).

| arm | 0→2 ms: excess 0.5 s / 1 s [dB] | 2→0 ms: excess 0.5 s / 1 s [dB] |
|---|---|---|
| FF-nom (plan 3 policies) | -1.64 [-2.98, +0.03] / -0.97 [-2.18, +0.54] | +11.12 [+8.12, +14.50] / +9.41 [+6.09, +12.50] |
| FF-rand | +7.92 [+6.09, +10.19] / +5.18 [+3.87, +6.81] | +7.18 [+5.57, +9.29] / +4.34 [+3.36, +5.63] |
| H-nom | -2.51 [-4.41, +0.57] / -1.88 [-3.45, +0.45] | +12.30 [+7.92, +15.75] / +10.54 [+5.35, +13.76] |
| H-rand | +7.34 [+5.63, +9.53] / +4.26 [+3.14, +5.72] | +7.83 [+6.23, +9.85] / +4.72 [+3.70, +6.05] |
| excess H-rand - FF-rand | -0.57 [-1.36, +0.18] / -0.92 [-1.73, -0.18] | +0.65 [-0.01, +1.26] / +0.38 [-0.04, +0.80] |
| excess H-nom - FF-nom (plan 3 policies) | -0.87 [-3.17, +2.39] / -0.91 [-2.81, +1.59] | +1.18 [-2.90, +4.19] / +1.13 [-3.65, +4.33] |

### Per controller (interpolation bank unless stated)

| controller | J at 0 / 0.5 / 1 / 1.5 / 2 / 3 ms [dB] | J extrap 0 / 2 ms [dB] | seeds above passive power at 0 / 2 / 3 ms | steady [dB] | post-switch 20 ms ramps [dB] | start-up [dB] | projection/resets |
|---|---|---|---|---|---|---|---|
| FF-nom (plan 3 policies) | -14.62 / -14.14 / -12.36 / -8.10 / -4.31 / 0.38 | -14.55 / 2.74 | 0 / 8 / 10 | -20.90 | -6.65 | -7.99 | 586571 |
| FF-rand | -15.34 / -15.45 / -15.49 / -15.47 / -15.38 / -7.43 | -18.30 / -0.35 | 0 / 0 / 7 | -21.39 | -6.69 | -7.80 | 242157 |
| H-nom | -15.01 / -14.79 / -12.37 / -7.62 / -3.76 / 0.31 | -15.24 / 2.86 | 0 / 6 / 10 | -21.29 | -6.78 | -8.37 | 519280 |
| H-rand | -15.30 / -15.42 / -15.47 / -15.45 / -15.36 / -10.77 | -16.97 / -2.17 | 0 / 0 / 4 | -21.88 | -6.76 | -7.90 | 198310 |
| FF-rand, final checkpoint | -15.32 / -15.42 / -15.47 / -15.45 / -15.36 / -7.47 | -18.26 / -0.41 | 0 / 0 / 7 | -21.28 | -6.68 | -7.80 | 240637 |
| H-nom, final checkpoint | -15.00 / -14.70 / -12.48 / -7.99 / -3.94 / 0.36 | -14.90 / 2.86 | 0 / 6 / 10 | -21.33 | -6.77 | -8.37 | 501998 |
| H-rand, final checkpoint | -15.26 / -15.38 / -15.42 / -15.40 / -15.31 / -10.69 | -17.20 / -1.99 | 0 / 0 / 5 | -21.61 | -6.74 | -7.91 | 201051 |
| FxLMS, fixed step | -15.31 / -15.31 / -15.28 / -15.22 / -15.12 / -5.56 | -20.56 / -2.59 | 0 / 0 / 1 | -26.65 | -6.53 | -7.40 | 982 |
| IMC + memory (plan 3 fit) | -16.73 / -16.72 / -16.67 / -16.55 / -15.99 / -0.10 | -21.68 / 2.91 | 0 / 0 / 1 | -25.81 | -7.43 | -9.86 | 52580 |
| IMC + memory (refit over delays) | -16.44 / -16.44 / -16.40 / -16.33 / -16.17 / -0.22 | -21.40 / 2.82 | 0 / 0 / 1 | -25.86 | -7.32 | -9.86 | 51211 |

### Training wall time (one core, two jobs on a two-core machine; validation scoring separate)

| arm | training [min per seed] | validation scoring [min per seed] |
|---|---|---|
| FF-rand | 8.5 | 0.7 |
| H-nom | 14.9 | 0.6 |
| H-rand | 11.8 | 0.8 |

Fixed-step FxLMS: the step re-selected for mean validation cost over the five delays equals plan 3's step, so one FxLMS reference is evaluated.
