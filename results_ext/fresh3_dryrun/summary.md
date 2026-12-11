# Confirmatory evaluation (ANALYSIS_PLAN_3.md) — DRY RUN, scratch bank

Plan SHA-256 dry-run; code f5336fee5d88772be07ec0d3d1b6e3a38cc9c9c5d7729fa32816f9b233fff147; bank seed 990101; per-hypothesis alpha 0.00313.

| ID | A vs B | overall cost J, interpolation [dB] | verdict | post-switch, 20 ms ramps [dB] | verdict |
|---|---|---|---|---|---|
| D1 | IMC + memory vs PPO (FxLMS supervision) | -1.82 [-2.74, +0.72] | no detected difference | -1.54 [-1.98, -1.12] | imcmem better |
| D2 | IMC + memory vs ETS (FxLMS supervision) | -1.76 [-2.62, +0.57] | no detected difference | -1.40 [-1.89, -0.86] | imcmem better |
| L1 | RL residual around IMC + memory vs IMC + memory | -0.02 [-0.14, +0.18] | no detected difference | -0.01 [-0.06, +0.05] | no detected difference |
| L2 | RL from scratch, same information vs IMC + memory | +1.78 [+0.91, +3.64] | imcmem better | +0.82 [+0.24, +1.53] | imcmem better |
| L3 | RL model-free vs IMC + memory | +2.68 [+0.96, +6.03] | imcmem better | +0.73 [+0.03, +1.55] | imcmem better |
| L4 | RL residual around IMC + memory vs PPO (FxLMS supervision) | -1.85 [-2.81, +0.76] | no detected difference | -1.55 [-1.98, -1.08] | rl_residual better |
| L5 | RL from scratch, same information vs PPO (FxLMS supervision) | -0.05 [-1.53, +3.24] | no detected difference | -0.72 [-1.19, +0.03] | no detected difference |
| L6 | RL model-free vs PPO (FxLMS supervision) | +0.86 [-1.22, +5.60] | no detected difference | -0.81 [-1.38, +0.01] | no detected difference |

## Exploratory (95 % intervals, unadjusted)

| Controller | J interp [dB] | J extrap [dB] | vs FxLMS fixed (interp) | vs IMC + memory (extrap) | steady [dB] | post-switch 20/50/100/200 ms [dB] | start-up 1.5 s [dB] | J at +1 / +2 ms delay [dB] |
|---|---|---|---|---|---|---|---|---|
| FxLMS, best fixed step | -15.83 | -21.09 | — | +1.28 [+0.74, +1.97] | -28.33 | -5.68/-9.62/-11.92/-13.61 | -7.39 | -15.78 / -15.66 |
| ETS (FxLMS supervision) | -15.79 | -21.73 | +0.03 [-0.26, +0.27] | +0.64 [-0.26, +1.56] | -28.20 | -5.42/-9.87/-13.16/-15.54 | -7.39 | -15.73 / -15.56 |
| PPO (FxLMS supervision) | -15.73 | -21.81 | +0.09 [-0.29, +0.28] | +0.56 [-0.26, +1.48] | -28.31 | -5.28/-9.93/-13.55/-16.59 | -7.39 | -15.62 / -15.38 |
| IMC | -16.29 | -20.83 | -0.47 [-1.10, +0.58] | +1.54 [+0.89, +2.30] | -27.37 | -6.56/-9.35/-11.42/-13.32 | -9.79 | -16.31 / -16.06 |
| IMC + memory | -17.55 | -22.37 | -1.73 [-2.29, -0.64] | — | -27.45 | -6.82/-12.06/-13.31/-11.99 | -9.79 | -17.47 / -16.70 |
| RL residual around IMC + memory | -17.58 | -22.06 | -1.75 [-2.33, -0.63] | +0.31 [+0.15, +0.54] | -26.29 | -6.83/-12.10/-13.48/-12.21 | -9.79 | -17.47 / -16.62 |
| RL from scratch, same information | -15.78 | -17.06 | +0.05 [-0.95, +1.82] | +5.31 [+3.49, +7.08] | -22.50 | -6.00/-8.42/-9.39/-10.21 | -9.79 | -15.16 / -12.46 |
| RL model-free | -14.87 | -14.68 | +0.95 [-0.62, +3.49] | +7.69 [+4.38, +10.85] | -20.48 | -6.09/-8.58/-10.17/-11.59 | -7.88 | -13.56 / -4.17 |

wd counts blocks with a watchdog reset (FxLMS) or with the force bound active (direct controllers): FxLMS, best fixed step: {'interp': 0, 'extrap': 0, 'sev': 0}; ETS (FxLMS supervision): {'interp': 0, 'extrap': 0, 'sev': 0}; PPO (FxLMS supervision): {'interp': 0, 'extrap': 0, 'sev': 0}; IMC: {'interp': 0, 'extrap': 0, 'sev': 0}; IMC + memory: {'interp': 0, 'extrap': 0, 'sev': 0}; RL residual around IMC + memory: {'interp': 0, 'extrap': 0, 'sev': 0}; RL from scratch, same information: {'interp': 0, 'extrap': 0, 'sev': 0}; RL model-free: {'interp': 0, 'extrap': 0, 'sev': 0}
