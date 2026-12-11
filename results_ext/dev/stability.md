(1) exact model, noise-free steady profiles (1000-3000 rpm, both modes): residual over the last 1 s [dB re passive]

   alpha 0.5: worst profile   -61.1 dB, projections 0
   alpha 1.0: worst profile   -61.1 dB, projections 0
   alpha 1.5: worst profile   -61.1 dB, projections 0
   alpha 1.9: worst profile   -61.1 dB, projections 0
   alpha 2.1: worst profile   +30.3 dB, projections 2732
   alpha 2.5: worst profile   +30.1 dB, projections 2750

(2) extra actuator delay on the plant, validation set (48 profiles); every controller keeps its nominal model

| delay [ms] | quasi-static max abs(mu), IMC alpha 0.5 / memory alpha 0.38 | steady residual [dB] FxLMS / IMC / IMC+memory | validation J [dB] FxLMS / IMC / IMC+memory | projection blocks IMC / memory | FxLMS watchdog resets |
|---|---|---|---|---|---|
| 0.0 | 0.50 / 0.62 | -25.94 / -25.49 / -25.57 | -14.42 / -14.83 / -16.12 | 0 / 0 | 0 |
| 0.5 | 0.55 / 0.65 | -25.96 / -25.53 / -25.61 | -14.44 / -14.86 / -16.13 | 0 / 0 | 0 |
| 1.0 | 0.66 / 0.73 | -25.94 / -25.50 / -25.58 | -14.43 / -14.83 / -16.09 | 0 / 0 | 0 |
| 2.0 | 0.96 / 0.95 | -25.65 / -23.93 / -23.70 | -14.30 / -13.96 / -14.48 | 0 / 0 | 0 |
| 4.0 | 1.43 / 1.32 | 8.58 / 17.63 / 17.60 | 1.18 / 1.73 / 1.73 | 9164 / 9087 | 292 |
