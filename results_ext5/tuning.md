# Plan-5 tuning (validation only)

1,000,000 interactions per setting, one seed per setting. Rule: lowest best-checkpoint validation cost, ties broken by final cost. Costs in dB (10 log10 of mean J).

## Feedforward, delay-randomised (validation: mean over 0-2 ms)

| lags | lr | initial std | seed | best (dB) | final (dB) | train (s) |
|---|---|---|---|---|---|---|
| none | 0.0003 | 0.02 | 502 | -13.28 **selected** | -13.08 | 175 |
| none | 0.0003 | 0.03 | 503 | -13.26 | -13.21 | 166 |
| none | 0.001 | 0.02 | 508 | -13.20 | -13.20 | 169 |
| none | 0.001 | 0.03 | 509 | -11.72 | -9.35 | 160 |
| none | 0.0003 | 0.05 | 504 | -11.50 | -11.50 | 172 |
| none | 0.001 | 0.05 | 510 | -11.34 | -11.34 | 170 |
| none | 0.001 | 0.1 | 511 | -9.35 | -8.14 | 168 |
| none | 0.0003 | 0.1 | 505 | -8.18 | -6.48 | 159 |
| none | 0.001 | 0.01 | 507 | -7.77 | -7.77 | 161 |
| none | 0.0003 | 0.3 | 506 | -4.70 | -4.43 | 159 |
| none | 0.001 | 0.3 | 512 | -1.80 | -1.40 | 160 |
| none | 0.0003 | 0.01 | 501 | -0.63 | 2.29 | 176 |

Margin to the next setting: 0.02 dB (one seed per setting, so this is not a reliable ranking).

## History, nominal (validation: 0 ms)

| lags | lr | initial std | seed | best (dB) | final (dB) | train (s) |
|---|---|---|---|---|---|---|
| dense12 | 0.001 | 0.02 | 523 | -12.72 **selected** | -12.72 | 292 |
| spaced | 0.001 | 0.02 | 531 | -12.66 | -12.66 | 229 |
| dense25 | 0.0003 | 0.02 | 525 | -12.62 | -12.62 | 438 |
| dense12 | 0.0003 | 0.02 | 521 | -12.50 | -12.50 | 291 |
| dense12 | 0.0003 | 0.03 | 522 | -12.08 | -12.08 | 297 |
| dense12 | 0.001 | 0.03 | 524 | -12.00 | -11.90 | 293 |
| dense25 | 0.001 | 0.03 | 528 | -11.83 | -11.83 | 446 |
| spaced | 0.0003 | 0.02 | 529 | -11.45 | -11.45 | 230 |
| spaced | 0.001 | 0.03 | 532 | -11.40 | -11.40 | 231 |
| dense25 | 0.0003 | 0.03 | 526 | -11.15 | -11.15 | 440 |
| spaced | 0.0003 | 0.03 | 530 | -11.04 | -11.04 | 230 |
| dense25 | 0.001 | 0.02 | 527 | -10.42 | -10.42 | 444 |

Margin to the next setting: 0.06 dB (one seed per setting, so this is not a reliable ranking).

## History, delay-randomised (validation: mean over 0-2 ms)

| lags | lr | initial std | seed | best (dB) | final (dB) | train (s) |
|---|---|---|---|---|---|---|
| spaced | 0.0003 | 0.02 | 549 | -13.16 **selected** | -13.16 | 233 |
| spaced | 0.001 | 0.03 | 552 | -12.84 | -12.84 | 232 |
| dense12 | 0.0003 | 0.02 | 541 | -12.71 | -12.71 | 300 |
| spaced | 0.0003 | 0.03 | 550 | -12.25 | -12.25 | 232 |
| dense25 | 0.0003 | 0.02 | 545 | -12.15 | -12.03 | 472 |
| spaced | 0.001 | 0.02 | 551 | -12.01 | -12.01 | 232 |
| dense12 | 0.0003 | 0.03 | 542 | -11.96 | -11.96 | 300 |
| dense12 | 0.001 | 0.03 | 544 | -11.71 | -11.71 | 305 |
| dense25 | 0.0003 | 0.03 | 546 | -11.58 | -10.92 | 462 |
| dense25 | 0.001 | 0.02 | 547 | -10.73 | -10.73 | 441 |
| dense25 | 0.001 | 0.03 | 548 | -9.40 | -9.40 | 443 |
| dense12 | 0.001 | 0.02 | 543 | -8.16 | -8.16 | 303 |

Margin to the next setting: 0.33 dB (one seed per setting, so this is not a reliable ranking).

