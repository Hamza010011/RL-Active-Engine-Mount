# Extension D: hidden delay changes within an episode

Does training with hidden delay changes during an episode improve PPO's recovery from those changes, without substantially degrading performance when the delay stays constant?

FR: the ten frozen Plan 6 policies (one hidden delay per episode). FR-switch: ten new runs with one hidden change per training episode. 10 paired training seeds, 64 profiles, the same noise and change blocks for both. Bootstrap: 100,000 resamples, seed 91241.

## Frozen tests (one-sided 0.025 each; upper endpoint of the two-sided 95 % interval)

| test | FR-switch − FR [dB] | rule | result |
|---|---|---|---|
| Primary: power in the 0.5 s after the change, both directions | -0.01 [-0.62, +0.51] | upper < 0 dB | not supported |
| Nominal non-inferiority: constant 0 ms, all scored blocks | -3.85 [-9.30, +2.45] | upper < +1 dB | not established |

Both properties: not claimed (claimed only if both hold). An unsuccessful non-inferiority test does not establish inferiority.

Monte Carlo standard error of the endpoints: primary 0.003 / 0.002 dB; non-inferiority 0.024 / 0.008 dB. Primary per seed (FR-switch − FR, both directions pooled): -0.0, +0.3, -0.2, +0.6, +0.3, +0.5, -1.5, -0.0, -0.9, +1.1 dB; 5 of 10 favour FR-switch.

## Descriptive contrasts (95 %, unadjusted)

| condition | window | FR-switch − FR [dB] |
|---|---|---|
| 0 → 2 ms | 0.5 s after the change | -0.17 [-0.95, +0.46] |
| 0 → 2 ms | 1 s after the change | +0.09 [-1.23, +1.30] |
| 0 → 2 ms | 0.5 s before the change | +0.56 [-0.85, +1.96] |
| 0 → 2 ms | all scored blocks | -2.27 [-6.39, +1.01] |
| 2 → 0 ms | 0.5 s after the change | +0.15 [-0.47, +0.93] |
| 2 → 0 ms | 1 s after the change | +0.43 [-0.81, +1.53] |
| 2 → 0 ms | 0.5 s before the change | +0.80 [-0.83, +2.45] |
| 2 → 0 ms | all scored blocks | -3.72 [-9.10, +2.42] |
| constant 0 ms | all scored blocks | -3.85 [-9.31, +2.48] |
| constant 2 ms | all scored blocks | -2.21 [-6.51, +1.30] |
| both directions | 1 s after the change | +0.26 [-0.96, +1.35] |

## Pooled RMS transmitted force [N] (power relative to the matched passive reference [dB])

| configuration | condition | 0.5 s before | 0.5 s after | 1 s after | all scored blocks |
|---|---|---|---|---|---|
| FR (constant delay per episode) | constant 0 ms | 3.64 (-16.1) | 5.12 (-13.7) | 5.11 (-13.6) | 10.81 (-6.7) |
| FR (constant delay per episode) | constant 2 ms | 3.64 (-16.1) | 5.08 (-13.8) | 5.05 (-13.7) | 8.29 (-9.0) |
| FR (constant delay per episode) | 0 → 2 ms | 3.64 (-16.1) | 6.78 (-11.3) | 6.10 (-12.0) | 8.49 (-8.8) |
| FR (constant delay per episode) | 2 → 0 ms | 3.64 (-16.1) | 6.57 (-11.5) | 5.90 (-12.3) | 10.85 (-6.7) |
| FR-switch (one hidden change per episode) | constant 0 ms | 3.88 (-15.5) | 5.17 (-13.6) | 5.37 (-13.1) | 6.94 (-10.5) |
| FR-switch (one hidden change per episode) | constant 2 ms | 3.99 (-15.3) | 5.26 (-13.5) | 5.46 (-13.0) | 6.42 (-11.2) |
| FR-switch (one hidden change per episode) | 0 → 2 ms | 3.88 (-15.5) | 6.65 (-11.4) | 6.17 (-11.9) | 6.54 (-11.1) |
| FR-switch (one hidden change per episode) | 2 → 0 ms | 3.99 (-15.3) | 6.68 (-11.4) | 6.19 (-11.9) | 7.07 (-10.4) |
| Passive mount | any | 23.22 | 24.79 | 24.36 | 23.33 |

Windows are placed at each profile's change block also for the constant conditions, so the columns compare like with like.

## Failures, peaks and capped cost

| configuration | condition | policies above passive, 0.5 s after (of 10) | episodes above passive, 0.5 s after | policies above passive, all blocks | episodes above passive, all blocks | peak in 1 s after: median / 90th pct / max [N] | capped J, all blocks [dB] | capped J, 0.5 s after [dB] | uncapped Ju [dB] |
|---|---|---|---|---|---|---|---|---|---|
| FR (constant delay per episode) | constant 0 ms | 0 | 2/640 | 1 | 3/640 | 5.1 / 38.2 / 153.4 | -13.13 | -13.47 | -10.85 |
| FR (constant delay per episode) | constant 2 ms | 0 | 3/640 | 0 | 2/640 | 5.1 / 37.4 / 155.5 | -12.92 | -13.20 | -11.45 |
| FR (constant delay per episode) | 0 → 2 ms | 0 | 4/640 | 0 | 2/640 | 14.3 / 39.9 / 147.4 | -12.25 | -9.29 | -10.96 |
| FR (constant delay per episode) | 2 → 0 ms | 0 | 2/640 | 1 | 3/640 | 14.3 / 40.4 / 158.8 | -12.59 | -9.55 | -10.53 |
| FR-switch (one hidden change per episode) | constant 0 ms | 0 | 4/640 | 0 | 1/640 | 5.4 / 40.4 / 166.7 | -13.04 | -13.33 | -12.06 |
| FR-switch (one hidden change per episode) | constant 2 ms | 0 | 5/640 | 0 | 0/640 | 5.5 / 38.7 / 166.0 | -12.80 | -13.04 | -11.96 |
| FR-switch (one hidden change per episode) | 0 → 2 ms | 0 | 5/640 | 0 | 0/640 | 13.8 / 43.4 / 166.3 | -12.33 | -9.26 | -11.57 |
| FR-switch (one hidden change per episode) | 2 → 0 ms | 0 | 4/640 | 0 | 1/640 | 14.1 / 43.3 / 167.5 | -12.41 | -9.51 | -11.54 |
| Passive mount | any | — | — | — | — | 22.8 / — / 191.1 | — | — | — |

Above passive: mean power more than 0.01 dB above the matched passive power (policies: pooled over profiles; episodes: per seed and profile). Capped cost is the training reward's cost; an improved capped score does not imply lower physical force.

## Per-seed power relative to passive in the 0.5 s after the change [dB]

| configuration | direction | seeds 6100–6109 |
|---|---|---|
| FR (constant delay per episode) | 0 → 2 ms | -11.4, -12.1, -11.7, -11.0, -12.0, -11.3, -10.0, -12.0, -10.0, -11.8 |
| FR (constant delay per episode) | 2 → 0 ms | -12.3, -11.3, -11.8, -11.8, -12.3, -11.8, -10.1, -11.7, -10.6, -12.2 |
| FR-switch (one hidden change per episode) | 0 → 2 ms | -11.8, -11.6, -11.9, -11.6, -11.8, -10.8, -11.7, -11.6, -11.1, -10.7 |
| FR-switch (one hidden change per episode) | 2 → 0 ms | -11.9, -11.3, -12.0, -10.1, -11.9, -11.2, -11.3, -12.3, -11.3, -11.1 |
