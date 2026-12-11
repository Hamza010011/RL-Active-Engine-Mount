# Extension S: own-law start-up check (exploratory, evaluation only)

Each controller runs its own law during the 100 unscored start-up blocks (2 s from zero coefficients) instead of the common warm-up; the scored blocks, banks, noise and controllers are those of Plans 3 and 6. Both banks were already evaluated, so everything here is exploratory. Plan: `ext9/PLAN_STARTUP.md`.
Check: the rerun of the stored protocol reproduced the stored arrays exactly (Plan 3: 72/72; Plan 6: 347/347).


## Plan 3 interpolation bank (Stage 2): mean per-episode RMS force [N] / capped cost [dB]

| controller | start-up | 0 ms | 1 ms | 2 ms | start-up residual, first 1.5 s at 0 ms [dB] |
|---|---|---|---|---|---|
| Fixed-step FxLMS | common fixed step | 3.06 / -14.92 | 3.05 / -14.89 | 3.10 / -14.71 | -7.0 |
| Fixed-step FxLMS | own law | 3.06 / -14.92 | 3.05 / -14.88 | 3.11 / -14.71 | -7.7 |
| ETS (FxLMS supervision) | common fixed step | 2.94 / -15.20 | 2.94 / -15.16 | 2.99 / -14.99 | -7.0 |
| ETS (FxLMS supervision) | own law | 2.94 / -15.20 | 2.94 / -15.15 | 2.99 / -14.99 | -7.4 |
| PPO supervising FxLMS | common fixed step | 2.90 / -15.24 | 2.91 / -15.17 | 2.97 / -14.96 | -7.0 |
| PPO supervising FxLMS | own law | 2.90 / -15.24 | 2.91 / -15.17 | 2.97 / -14.96 | -6.9 |
| Direct PPO, model-free | own law | 3.09 / -14.51 | 4.06 / -12.71 | 42.13 / -3.55 | -7.6 |

## Plan 6 interpolation bank (Stage 5): pooled RMS force [N]

| controller | start-up | 0 ms | 0.5 ms | 1 ms | 1.5 ms | 2 ms | 2.5 ms | 3 ms | 4 ms |
|---|---|---|---|---|---|---|---|---|---|
| Fixed-step FxLMS | common warm-up | 3.59 | 3.57 | 3.57 | 3.58 | 3.60 | 3.67 | 40.60 | 106.77 |
| Fixed-step FxLMS | own law | 3.59 | 3.57 | 3.57 | 3.58 | 3.60 | 3.67 | 52.68 | 104.83 |
| IMC + memory | common warm-up | 3.18 | 3.18 | 3.18 | 3.20 | 3.26 | 50.49 | 207.90 | 286.43 |
| IMC + memory | own law | 3.18 | 3.18 | 3.18 | 3.20 | 3.26 | 50.18 | 208.06 | 281.74 |
| IMC + memory, delay-refitted | common warm-up | 3.37 | 3.36 | 3.36 | 3.37 | 3.40 | 41.45 | 206.88 | 285.26 |
| IMC + memory, delay-refitted | own law | 3.37 | 3.36 | 3.36 | 3.37 | 3.40 | 36.27 | 205.89 | 274.78 |
| F0 | — | 6.83 | 7.31 | 8.22 | 15.17 | 60.74 | 109.23 | 162.31 | 220.43 |
| FR | — | 5.07 | 4.89 | 4.59 | 4.60 | 4.92 | 11.46 | 31.80 | 114.91 |
| H0 | — | 4.59 | 4.58 | 4.63 | 50.95 | 96.25 | 148.43 | 194.03 | 242.18 |
| HR | — | 5.08 | 4.83 | 4.57 | 4.55 | 4.57 | 6.74 | 26.56 | 138.87 |
| Passive mount | — | 22.47 | 22.47 | 22.47 | 22.47 | 22.47 | 22.47 | 22.47 | 22.47 |

Learned arms (F0, FR, H0, HR) already ran their own start-up; their values are the stored Plan 6 ones.

## Plan 6: classical references, own minus shared start-up

| controller | measure | 0 ms | 0.5 ms | 1 ms | 1.5 ms | 2 ms | 2.5 ms | 3 ms | 4 ms |
|---|---|---|---|---|---|---|---|---|---|
| Fixed-step FxLMS | pooled power [dB] | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | -0.00 | +2.26 | -0.16 |
| Fixed-step FxLMS | episodes above passive [%] | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 31.2 → 37.5 | 71.9 → 71.9 |
| Fixed-step FxLMS | start-up residual at 0 ms [dB] | -7.4 → -8.4 | | | | | | | |
| IMC + memory | pooled power [dB] | +0.00 | +0.00 | +0.00 | -0.00 | -0.00 | -0.05 | +0.01 | -0.14 |
| IMC + memory | episodes above passive [%] | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 31.2 → 28.1 | 64.1 → 64.1 | 100.0 → 96.9 |
| IMC + memory | start-up residual at 0 ms [dB] | -10.1 → -10.0 | | | | | | | |
| IMC + memory, delay-refitted | pooled power [dB] | +0.00 | +0.00 | -0.00 | -0.00 | -0.00 | -1.16 | -0.04 | -0.33 |
| IMC + memory, delay-refitted | episodes above passive [%] | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 28.1 → 21.9 | 64.1 → 64.1 | 96.9 → 96.9 |
| IMC + memory, delay-refitted | start-up residual at 0 ms [dB] | -10.1 → -9.9 | | | | | | | |

## Fixed-step FxLMS minus learned arm, pooled power [dB], 95 % crossed bootstrap (exploratory, unadjusted)

| contrast | delay | common warm-up (stored protocol) | own-law start-up |
|---|---|---|---|
| Fixed-step FxLMS − FR | 2 ms | -2.72 [-5.20, -0.05] | -2.72 [-5.20, -0.05] |
| Fixed-step FxLMS − FR | 3 ms | +2.12 [-3.32, +16.34] | +4.38 [-0.65, +18.63] |
| Fixed-step FxLMS − HR | 2 ms | -2.08 [-4.17, -0.15] | -2.08 [-4.17, -0.15] |
| Fixed-step FxLMS − HR | 3 ms | +3.69 [-0.04, +11.90] | +5.95 [+2.13, +14.31] |

Negative: fixed-step FxLMS transmitted less force. Profiles resampled jointly, the learned arm's seeds resampled; the FxLMS row is deterministic.

Caveat stated in the plan: the ETS and the PPO supervisor were fitted or trained on episodes that began after the common warm-up, so their own-law start-up is outside the conditions they were fitted for.
