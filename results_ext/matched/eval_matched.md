# Budget-matched rerun (exploratory)

Counted interactions = policy decisions during training. PPO scratch and PPO (FxLMS supervision) count only decisions after the conventional warm-up (IMC, resp. FxLMS at the common step), 16 x 275 per rollout: 501,600 = 114 rollouts. PPO model-free counts its own start-up too, 16 x 375 per rollout: 504,000 = 84 rollouts (369,600 after the first 2 s). Rows '0.5M': 501,600 interactions for scratch, 504,000 for model-free. The learning rate decays linearly over the requested budget, so a shorter budget also compresses the schedule; hyper-parameters are those selected at 1,000,000 interactions. 95 % paired bootstrap, profiles jointly, seeds independently.

## public interpolation bank (64 profiles); passive RMS 18.66 N

| Controller | RMS [N] | J [dB] | RMS - fixed FxLMS [N] | RMS - same arm at 3M, best [N] | RMS - PPO (FxLMS sup.) [N] | J vs PPO (FxLMS sup.) [dB] |
|---|---|---|---|---|---|---|
| FxLMS, fixed step | 2.969 | -15.70 | — | — | +0.088 [-0.018, +0.175] | +0.312 [+0.067, +0.586] |
| PPO (FxLMS supervision) | 2.881 | -16.01 | -0.088 [-0.175, +0.016] | — | — | — |
| IMC + memory | 2.521 | -17.07 | -0.448 [-0.630, -0.286] | — | -0.360 [-0.589, -0.164] | -1.064 [-1.447, -0.613] |
| PPO scratch, 3M, best (pilot) | 3.062 | -15.43 | +0.092 [-0.103, +0.280] | — | +0.181 [-0.048, +0.384] | +0.582 [+0.087, +1.143] |
| PPO scratch, 0.5M, best | 4.705 | -12.23 | +1.736 [+1.144, +3.143] | +1.644 [+1.095, +3.072] | +1.824 [+1.258, +3.231] | +3.778 [+3.108, +4.554] |
| PPO scratch, 0.5M, final | 4.705 | -12.23 | +1.736 [+1.144, +3.143] | +1.644 [+1.095, +3.072] | +1.824 [+1.258, +3.231] | +3.778 [+3.108, +4.554] |
| PPO modelfree, 3M, best (pilot) | 3.245 | -14.83 | +0.275 [-0.072, +0.729] | — | +0.364 [+0.007, +0.821] | +1.177 [+0.074, +2.591] |
| PPO modelfree, 0.5M, best | 11.053 | -4.02 | +8.084 [+4.175, +12.819] | +7.808 [+3.844, +12.477] | +8.172 [+4.248, +12.781] | +11.993 [+8.783, +14.129] |
| PPO modelfree, 0.5M, final | 38.912 | -3.12 | +35.943 [+4.701, +86.358] | +35.667 [+4.368, +85.716] | +36.031 [+4.777, +86.550] | +12.886 [+8.992, +15.388] |

## fresh interpolation bank (64 profiles); passive RMS 16.43 N

| Controller | RMS [N] | J [dB] | RMS - fixed FxLMS [N] | RMS - same arm at 3M, best [N] | RMS - PPO (FxLMS sup.) [N] | J vs PPO (FxLMS sup.) [dB] |
|---|---|---|---|---|---|---|
| FxLMS, fixed step | 3.056 | -14.92 | — | — | +0.154 [+0.092, +0.216] | +0.321 [+0.106, +0.581] |
| PPO (FxLMS supervision) | 2.902 | -15.24 | -0.154 [-0.218, -0.093] | — | — | — |
| IMC + memory | 2.475 | -16.48 | -0.581 [-0.769, -0.416] | — | -0.427 [-0.649, -0.227] | -1.236 [-1.617, -0.795] |
| PPO scratch, 3M, best (pilot) | 2.932 | -15.16 | -0.124 [-0.328, +0.057] | — | +0.030 [-0.209, +0.245] | +0.084 [-0.402, +0.656] |
| PPO scratch, 0.5M, best | 4.077 | -12.27 | +1.020 [+0.785, +1.254] | +1.145 [+0.964, +1.346] | +1.175 [+0.913, +1.431] | +2.969 [+2.341, +3.666] |
| PPO scratch, 0.5M, final | 4.077 | -12.27 | +1.020 [+0.785, +1.254] | +1.145 [+0.964, +1.346] | +1.175 [+0.913, +1.431] | +2.969 [+2.341, +3.666] |
| PPO modelfree, 3M, best (pilot) | 3.095 | -14.51 | +0.039 [-0.284, +0.450] | — | +0.193 [-0.153, +0.622] | +0.732 [-0.340, +2.102] |
| PPO modelfree, 0.5M, best | 9.926 | -4.03 | +6.870 [+3.548, +10.451] | +6.831 [+3.495, +10.441] | +7.024 [+3.731, +10.670] | +11.209 [+8.096, +13.305] |
| PPO modelfree, 0.5M, final | 35.729 | -3.09 | +32.673 [+4.055, +76.956] | +32.634 [+3.994, +77.131] | +32.827 [+4.213, +78.038] | +12.152 [+8.335, +14.613] |

## Validation J of the 3M pilot runs: best checkpoint vs final step [dB]

- scratch: best -14.75, -14.41, -14.38, -14.70, -14.95, -14.62, -15.07, -14.89, -14.79, -15.00; final -14.75, -14.31, -14.30, -14.70, -14.64, -14.62, -15.01, -14.89, -14.79, -14.89
- modelfree: best -14.94, -15.08, -15.08, -14.14, -13.74, -14.28, -15.09, -10.16, -14.54, -14.75; final -14.94, -15.05, -15.08, -14.14, -9.86, -14.28, -15.09, -10.16, -14.54, -14.75

## Learning-rate schedule at equal budget (validation J, dB, mean over seeds of per-seed dB)

The 3M runs were scored at exactly the matched step count (501,600 scratch, 504,000 model-free) with their slow schedule; the matched runs end there with a fully decayed schedule. Same seeds, environment draws and hyper-parameters.

- scratch: 3M run at that step -11.28 (per seed -11.21, -11.26, -11.39, -11.08, -11.30, -11.22, -12.18, -12.01, -11.85, -9.34); matched run final -11.49 (-10.35, -11.23, -11.43, -11.56, -11.78, -10.72, -12.33, -12.25, -11.47, -11.75)
- modelfree: 3M run at that step -8.53 (per seed -8.81, -7.55, -11.04, -6.45, -8.08, -11.80, -11.73, 1.77, -11.14, -10.50); matched run final -5.71 (2.27, -0.11, -11.77, -1.97, -4.91, -10.26, -11.20, -8.32, -1.43, -9.36)
