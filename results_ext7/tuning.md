# Extension R: REINFORCE learning-rate tuning (validation only)

1,000,000 interactions per run, two seeds per learning rate, final policy scored. Validation: 48 profiles; RE0 at 0 ms, RER mean over 0-2 ms. Rule: lowest mean validation cost of the two final policies. Costs in dB (10 log10 of mean J).

## RE0

| learning rate | seed | final validation (dB) | mean of the two (dB) | wall time (min) |
|---|---|---|---|---|
| 0.0001 | 7001 | -11.31 | -11.21 | 2.5 |
| 0.0001 | 7002 | -11.11 |  | 2.6 |
| 0.0003 | 7003 | -11.54 | -11.31 **selected** | 2.5 |
| 0.0003 | 7004 | -11.09 |  | 2.5 |
| 0.001 | 7005 | -9.18 | -7.77 | 2.5 |
| 0.001 | 7006 | -6.70 |  | 2.5 |
| 0.003 | 7007 | 0.75 | 2.00 | 2.5 |
| 0.003 | 7008 | 2.97 |  | 2.5 |
| 0.01 | 7009 | 3.01 | 3.01 | 2.5 |
| 0.01 | 7010 | 3.01 |  | 2.5 |
| 0.03 | 7011 | 3.01 | 3.01 | 2.6 |
| 0.03 | 7012 | 3.01 |  | 2.5 |

Margin to the next learning rate: 0.10 dB. Tuning effort: 12 runs, 12,024,000 interactions, 0.50 h of wall time (two runs at a time on two cores).

## RER

| learning rate | seed | final validation (dB) | mean of the two (dB) | wall time (min) |
|---|---|---|---|---|
| 0.0001 | 7021 | -11.03 | -10.27 | 2.6 |
| 0.0001 | 7022 | -9.63 |  | 2.6 |
| 0.0003 | 7023 | -12.02 | -11.77 **selected** | 2.6 |
| 0.0003 | 7024 | -11.53 |  | 2.6 |
| 0.001 | 7025 | -6.54 | -7.22 | 2.6 |
| 0.001 | 7026 | -8.03 |  | 2.6 |
| 0.003 | 7027 | 3.01 | 3.01 | 2.6 |
| 0.003 | 7028 | 3.01 |  | 2.6 |
| 0.01 | 7029 | 3.01 | 3.01 | 2.5 |
| 0.01 | 7030 | 3.01 |  | 2.6 |
| 0.03 | 7031 | 3.01 | 3.01 | 2.5 |
| 0.03 | 7032 | 3.01 |  | 2.6 |

Margin to the next learning rate: 1.49 dB. Tuning effort: 12 runs, 12,024,000 interactions, 0.52 h of wall time (two runs at a time on two cores).

