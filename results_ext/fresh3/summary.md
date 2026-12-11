# Confirmatory evaluation (ANALYSIS_PLAN_3.md)

Plan SHA-256 ee33c8840ca56c97e52b68853a88f6398f38f000749c2313df6ef982867c8248; code f5336fee5d88772be07ec0d3d1b6e3a38cc9c9c5d7729fa32816f9b233fff147; bank seed 60001; per-hypothesis alpha 0.00313.

| ID | A vs B | overall cost J, interpolation [dB] | verdict | post-switch, 20 ms ramps [dB] | verdict |
|---|---|---|---|---|---|
| D1 | IMC + memory vs PPO (FxLMS supervision) | -1.24 [-1.77, -0.53] | imcmem better | -1.45 [-1.81, -0.97] | imcmem better |
| D2 | IMC + memory vs ETS (FxLMS supervision) | -1.28 [-1.78, -0.63] | imcmem better | -1.38 [-1.85, -0.86] | imcmem better |
| L1 | RL residual around IMC + memory vs IMC + memory | -0.07 [-0.18, +0.01] | no detected difference | -0.00 [-0.03, +0.02] | no detected difference |
| L2 | RL from scratch, same information vs IMC + memory | +1.32 [+0.82, +1.89] | imcmem better | +0.99 [+0.63, +1.36] | imcmem better |
| L3 | RL model-free vs IMC + memory | +1.97 [+0.72, +3.95] | imcmem better | +0.88 [+0.37, +1.72] | imcmem better |
| L4 | RL residual around IMC + memory vs PPO (FxLMS supervision) | -1.31 [-1.88, -0.60] | rl_residual better | -1.45 [-1.82, -0.97] | rl_residual better |
| L5 | RL from scratch, same information vs PPO (FxLMS supervision) | +0.08 [-0.63, +0.98] | no detected difference | -0.46 [-0.93, +0.07] | no detected difference |
| L6 | RL model-free vs PPO (FxLMS supervision) | +0.73 [-0.62, +2.87] | no detected difference | -0.57 [-1.13, +0.38] | no detected difference |

## Exploratory (95 % intervals, unadjusted)

| Controller | J interp [dB] | J extrap [dB] | vs FxLMS fixed (interp) | vs IMC + memory (extrap) | steady [dB] | post-switch 20/50/100/200 ms [dB] | start-up 1.5 s [dB] | J at +1 / +2 ms delay [dB] |
|---|---|---|---|---|---|---|---|---|
| FxLMS, best fixed step | -14.92 | -20.02 | — | +1.08 [+0.74, +1.39] | -26.43 | -6.20/-10.41/-11.43/-13.33 | -7.00 | -14.89 / -14.71 |
| ETS (FxLMS supervision) | -15.20 | -21.13 | -0.28 [-0.54, -0.07] | -0.04 [-0.51, +0.42] | -26.34 | -5.91/-11.45/-12.87/-15.10 | -7.00 | -15.16 / -14.99 |
| PPO (FxLMS supervision) | -15.24 | -20.86 | -0.32 [-0.58, -0.11] | +0.24 [-0.28, +0.75] | -26.54 | -5.84/-11.44/-13.23/-16.16 | -7.00 | -15.17 / -14.96 |
| IMC | -15.23 | -19.64 | -0.31 [-0.54, -0.06] | +1.45 [+1.10, +1.78] | -25.83 | -7.04/-10.02/-11.00/-13.04 | -9.29 | -15.23 / -14.91 |
| IMC + memory | -16.48 | -21.09 | -1.56 [-1.86, -1.23] | — | -25.84 | -7.29/-11.93/-12.85/-11.55 | -9.29 | -16.42 / -16.06 |
| RL residual around IMC + memory | -16.55 | -20.90 | -1.63 [-1.96, -1.28] | +0.19 [+0.09, +0.31] | -25.04 | -7.29/-11.99/-13.02/-11.74 | -9.29 | -16.43 / -15.89 |
| RL from scratch, same information | -15.16 | -16.87 | -0.24 [-0.61, +0.16] | +4.22 [+3.49, +5.02] | -22.49 | -6.30/-8.44/-8.94/-9.97 | -9.29 | -14.39 / -11.71 |
| RL model-free | -14.51 | -14.10 | +0.41 [-0.58, +1.73] | +6.99 [+4.37, +9.30] | -20.94 | -6.41/-8.88/-9.73/-11.46 | -7.58 | -12.71 / -3.55 |

wd counts blocks with a watchdog reset (FxLMS) or with the force bound active (direct controllers): FxLMS, best fixed step: {'interp': 0, 'extrap': 0, 'sev': 0}; ETS (FxLMS supervision): {'interp': 0, 'extrap': 0, 'sev': 0}; PPO (FxLMS supervision): {'interp': 0, 'extrap': 0, 'sev': 0}; IMC: {'interp': 0, 'extrap': 0, 'sev': 0}; IMC + memory: {'interp': 0, 'extrap': 0, 'sev': 0}; RL residual around IMC + memory: {'interp': 0, 'extrap': 0, 'sev': 0}; RL from scratch, same information: {'interp': 0, 'extrap': 0, 'sev': 0}; RL model-free: {'interp': 0, 'extrap': 58, 'sev': 0}
