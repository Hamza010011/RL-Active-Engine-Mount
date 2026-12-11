# Extension D: hidden delay changes within an episode — DRY RUN, scratch bank

Does training with hidden delay changes during an episode improve PPO's recovery from those changes, without substantially degrading performance when the delay stays constant?

FR: the ten frozen Plan 6 policies (one hidden delay per episode). FR-switch: ten new runs with one hidden change per training episode. 2 paired training seeds, 8 profiles, the same noise and change blocks for both. Bootstrap: 2,000 resamples, seed 91241.

## Frozen tests (one-sided 0.025 each; upper endpoint of the two-sided 95 % interval)

| test | FR-switch − FR [dB] | rule | result |
|---|---|---|---|
| Primary: power in the 0.5 s after the change, both directions | +32.78 [+10.71, +37.55] | upper < 0 dB | not supported |
| Nominal non-inferiority: constant 0 ms, all scored blocks | +33.60 [+10.96, +38.77] | upper < +1 dB | not established |

Both properties: not claimed (claimed only if both hold). An unsuccessful non-inferiority test does not establish inferiority.

Monte Carlo standard error of the endpoints: primary 0.072 / 0.119 dB; non-inferiority 0.089 / 0.145 dB. Primary per seed (FR-switch − FR, both directions pooled): +11.9, +35.6 dB; 0 of 2 favour FR-switch.

## Descriptive contrasts (95 %, unadjusted)

| condition | window | FR-switch − FR [dB] |
|---|---|---|
| 0 → 2 ms | 0.5 s after the change | +33.30 [+10.65, +38.58] |
| 0 → 2 ms | 1 s after the change | +35.32 [+12.13, +40.77] |
| 0 → 2 ms | 0.5 s before the change | +26.82 [+5.55, +40.45] |
| 0 → 2 ms | all scored blocks | +33.11 [+10.75, +38.00] |
| 2 → 0 ms | 0.5 s after the change | +32.25 [+10.71, +36.51] |
| 2 → 0 ms | 1 s after the change | +35.15 [+12.15, +39.35] |
| 2 → 0 ms | 0.5 s before the change | +26.77 [+5.78, +40.19] |
| 2 → 0 ms | all scored blocks | +33.43 [+10.57, +38.37] |
| constant 0 ms | all scored blocks | +33.60 [+10.95, +38.91] |
| constant 2 ms | all scored blocks | +33.54 [+11.02, +38.69] |
| both directions | 1 s after the change | +35.23 [+12.22, +39.91] |

## Pooled RMS transmitted force [N] (power relative to the matched passive reference [dB])

| configuration | condition | 0.5 s before | 0.5 s after | 1 s after | all scored blocks |
|---|---|---|---|---|---|
| FR (constant delay per episode) | constant 0 ms | 8.09 (-7.5) | 2.63 (-17.7) | 2.27 (-18.4) | 4.28 (-14.0) |
| FR (constant delay per episode) | constant 2 ms | 8.05 (-7.5) | 2.64 (-17.7) | 2.27 (-18.4) | 4.27 (-14.1) |
| FR (constant delay per episode) | 0 → 2 ms | 8.09 (-7.5) | 4.62 (-12.8) | 3.54 (-14.5) | 4.40 (-13.8) |
| FR (constant delay per episode) | 2 → 0 ms | 8.05 (-7.5) | 4.82 (-12.5) | 3.65 (-14.3) | 4.47 (-13.7) |
| FR-switch (one hidden change per episode) | constant 0 ms | 177.24 (+19.4) | 210.17 (+20.3) | 214.85 (+21.1) | 204.75 (+19.6) |
| FR-switch (one hidden change per episode) | constant 2 ms | 175.44 (+19.3) | 196.33 (+19.7) | 197.41 (+20.4) | 202.87 (+19.5) |
| FR-switch (one hidden change per episode) | 0 → 2 ms | 177.24 (+19.4) | 213.54 (+20.5) | 206.42 (+20.8) | 199.12 (+19.3) |
| FR-switch (one hidden change per episode) | 2 → 0 ms | 175.44 (+19.3) | 197.48 (+19.8) | 209.00 (+20.9) | 209.54 (+19.8) |
| Passive mount | any | 19.09 | 20.21 | 18.87 | 21.53 |

Windows are placed at each profile's change block also for the constant conditions, so the columns compare like with like.

## Failures, peaks and capped cost

| configuration | condition | policies above passive, 0.5 s after (of 10) | episodes above passive, 0.5 s after | policies above passive, all blocks | episodes above passive, all blocks | peak in 1 s after: median / 90th pct / max [N] | capped J, all blocks [dB] | capped J, 0.5 s after [dB] | uncapped Ju [dB] |
|---|---|---|---|---|---|---|---|---|---|
| FR (constant delay per episode) | constant 0 ms | 0 | 0/16 | 0 | 0/16 | 7.6 / 13.4 / 16.3 | -14.50 | -14.48 | -12.82 |
| FR (constant delay per episode) | constant 2 ms | 0 | 0/16 | 0 | 0/16 | 7.3 / 14.4 / 16.1 | -14.42 | -14.24 | -12.83 |
| FR (constant delay per episode) | 0 → 2 ms | 0 | 0/16 | 0 | 0/16 | 17.5 / 22.9 / 24.3 | -14.02 | -11.03 | -12.49 |
| FR (constant delay per episode) | 2 → 0 ms | 0 | 0/16 | 0 | 0/16 | 18.5 / 23.9 / 25.6 | -14.02 | -11.17 | -12.53 |
| FR-switch (one hidden change per episode) | constant 0 ms | 1 | 11/16 | 1 | 9/16 | 264.9 / 552.4 / 592.0 | 0.99 | 1.60 | +21.54 |
| FR-switch (one hidden change per episode) | constant 2 ms | 1 | 11/16 | 1 | 9/16 | 154.4 / 538.6 / 553.6 | 1.03 | 1.64 | +21.42 |
| FR-switch (one hidden change per episode) | 0 → 2 ms | 1 | 11/16 | 1 | 9/16 | 137.4 / 560.1 / 653.2 | 1.04 | 1.64 | +21.23 |
| FR-switch (one hidden change per episode) | 2 → 0 ms | 1 | 11/16 | 1 | 9/16 | 262.1 / 565.3 / 589.8 | 0.99 | 1.61 | +21.68 |
| Passive mount | any | — | — | — | — | 35.1 / — / 65.5 | — | — | — |

Above passive: mean power more than 0.01 dB above the matched passive power (policies: pooled over profiles; episodes: per seed and profile). Capped cost is the training reward's cost; an improved capped score does not imply lower physical force.

## Per-seed power relative to passive in the 0.5 s after the change [dB]

| configuration | direction | seeds 6100–6109 |
|---|---|---|
| FR (constant delay per episode) | 0 → 2 ms | -12.7, -13.0 |
| FR (constant delay per episode) | 2 → 0 ms | -12.9, -12.1 |
| FR-switch (one hidden change per episode) | 0 → 2 ms | -0.7, +23.5 |
| FR-switch (one hidden change per episode) | 2 → 0 ms | -0.9, +22.8 |
