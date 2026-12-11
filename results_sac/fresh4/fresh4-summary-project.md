# Plan 4: confirmatory evaluation, run once (2026-12-03, 03:13:19-03:15:22 UTC)

Run by `python3 harmonic/fresh4.py` after its recorded preflight checks passed (35 tests; plan-3 and plan-4 code hashes; plan SHA-256 1be0e8be...; 82 controller hashes in MANIFEST_4.json; bank unopened). The user agreed to the sequence; the bundle was not independently audited before the run. eval.npz SHA-256 cf2594dc78d0f3ef4a53f51ba158e01b61420b4ea0db70cde8493cbf728a0fd6; summary.json e531be83...; completeness check (shapes, finite, positive) passed before the verdicts were computed.

Exploratory notes added after the run (not in the plan's tables): SAC seeds 5 and 8, the only SAC seeds whose best checkpoint left the passive policy, transmit +12.1 and +15.0 dB more power than the passive mount on the interpolation bank although their capped validation cost was slightly below passive (-0.91, -1.02 dB): the block-cost cap of 2 hides amplification. PPO model-free at 3M (plan 3 policies) with +2 ms delay: 8 of 10 seeds transmit more power than passive (+7.0 to +15.6 dB); seeds 3 and 9 stay 11.7 and 10.0 dB below passive. Passive RMS on this bank 19.77 N (mean over profiles).


Plan SHA-256 1be0e8bedd772de20602bee489c9ef8e31365e36ac5fdeaeed3b017b73935484; code 47c466c91ea7e27dea4a7bf8f88ef889127fb35e2139692147802cd8a6dd3bb6; bank seed 70001; per-hypothesis alpha 0.00833 (99.17 % intervals); non-inferiority margin 1.00 dB. All primary observations present and finite.

| ID | A vs B | test | overall cost J, interpolation [dB] | Monte Carlo error of endpoints [dB] | verdict |
|---|---|---|---|---|---|
| R1 | SAC model-free, 504k vs PPO model-free, 504k | two-sided | +10.82 [+9.76, +11.90] | 0.009 / 0.005 | ppo05 better |
| R2 | TD3 model-free, 504k vs PPO model-free, 504k | two-sided | +11.04 [+9.92, +12.10] | 0.017 / 0.006 | ppo05 better |
| C1 | SAC model-free, 504k vs FxLMS, best fixed step | noninferiority | +14.30 [+12.99, +15.77] | 0.011 / 0.013 | not shown to be competitive |
| C2 | TD3 model-free, 504k vs FxLMS, best fixed step | noninferiority | +14.52 [+13.17, +15.96] | 0.008 / 0.014 | not shown to be competitive |
| M1 | SAC model-free, 504k vs IMC + memory | two-sided | +16.09 [+14.93, +17.38] | 0.006 / 0.013 | imcmem better |
| M2 | TD3 model-free, 504k vs IMC + memory | two-sided | +16.31 [+15.16, +17.58] | 0.010 / 0.012 | imcmem better |

## Exploratory (95 % intervals, unadjusted)

Every hypothesis on other outcomes:

| ID | A vs B | post-switch residual, 20 ms ramps, A - B [dB] | transmitted power, interpolation [dB] | J extrapolation [dB] |
|---|---|---|---|---|
| R1 | SAC model-free, 504k vs PPO model-free, 504k | +4.54 [+2.92, +5.89] | +19.21 [+11.13, +23.12] | +10.08 [+7.39, +12.71] |
| R2 | TD3 model-free, 504k vs PPO model-free, 504k | +5.67 [+5.17, +6.24] | +11.73 [+10.25, +13.31] | +9.85 [+7.16, +12.46] |
| C1 | SAC model-free, 504k vs FxLMS, best fixed step | +5.31 [+3.59, +6.87] | +20.97 [+12.63, +25.27] | +21.01 [+20.34, +21.73] |
| C2 | TD3 model-free, 504k vs FxLMS, best fixed step | +6.44 [+5.58, +7.38] | +13.49 [+11.22, +16.32] | +20.78 [+20.18, +21.43] |
| M1 | SAC model-free, 504k vs IMC + memory | +6.22 [+4.58, +7.61] | +23.28 [+15.10, +27.29] | +21.59 [+21.03, +22.21] |
| M2 | TD3 model-free, 504k vs IMC + memory | +7.35 [+6.74, +8.00] | +15.79 [+14.02, +17.87] | +21.36 [+20.87, +21.89] |

Per controller:

| Controller | J interp | J extrap | RMS interp [N] | vs fixed: J interp | vs fixed: post-switch 20 ms | steady | post-switch 20/50/100/200 ms | start-up | J +1 / +2 ms | seeds worse than passive (interp/extrap/+2 ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| FxLMS, best fixed step | -15.07 | -20.78 | 3.59 | — | — | -26.47 | -6.44/-10.76/-12.17/-13.16 | -7.25 | -15.03 / -14.86 | 0/0/0 |
| IMC + memory | -16.86 | -21.36 | 2.88 | -1.79 [-2.14, -1.45] | -0.91 [-1.26, -0.53] | -25.80 | -7.35/-12.53/-13.57/-11.25 | -9.57 | -16.81 / -16.41 | 0/0/0 |
| PPO supervising FxLMS (501,600) | -15.46 | -21.34 | 3.43 | -0.40 [-0.73, -0.12] | +0.31 [+0.17, +0.45] | -26.63 | -6.13/-11.74/-14.39/-15.85 | -7.25 | -15.37 / -15.16 | 0/0/0 |
| PPO model-free, 3M (plan 3) | -14.45 | -13.51 | 3.84 | +0.62 [-0.36, +1.90] | -0.16 [-0.61, +0.50] | -21.16 | -6.60/-9.08/-10.11/-11.38 | -7.68 | -12.63 / -3.98 | 0/1/8 |
| PPO model-free, 504k | -11.59 | -9.86 | 5.06 | +3.48 [+2.76, +4.23] | +0.77 [+0.25, +1.31] | -15.48 | -5.67/-7.28/-7.48/-7.59 | -6.05 | -11.37 / -7.85 | 0/1/1 |
| SAC model-free, 504k | -0.77 | 0.22 | 26.95 | +14.30 [+13.43, +15.24] | +5.31 [+3.59, +6.84] | -0.26 | -1.13/-1.49/-1.66/-1.77 | -0.97 | -0.75 / -0.59 | 2/2/2 |
| TD3 model-free, 504k | -0.55 | -0.00 | 19.77 | +14.52 [+13.62, +15.46] | +6.44 [+5.54, +7.38] | 0.00 | -0.00/-0.00/0.00/0.00 | 0.00 | -0.55 / -0.55 | 0/0/0 |
| PPO 504k, final checkpoint | -11.50 | -9.90 | 5.04 | +3.57 [+2.80, +4.40] | +0.66 [+0.17, +1.16] | -15.34 | -5.78/-7.45/-7.70/-7.84 | -6.26 | -11.31 / -7.77 | 0/1/1 |
| SAC 504k, final checkpoint | -0.00 | 1.39 | 117.23 | +15.06 [+14.07, +16.05] | +2.59 [+1.17, +4.27] | 7.34 | -3.85/-4.99/-5.76/-5.65 | -3.44 | 0.23 / 1.04 | 10/10/10 |
| TD3 504k, final checkpoint | 1.93 | 2.20 | 247.89 | +17.00 [+16.16, +17.88] | +13.38 [+7.82, +19.59] | 20.18 | 6.94/6.67/5.98/6.34 | 1.07 | 2.05 / 2.19 | 10/10/10 |
