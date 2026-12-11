# Deviations from ext8/PLAN_CURVES.md

None. All 20 reruns reproduced their stored final policies exactly. The evaluation and analysis code were run once in a
scratch copy (to check the figure layout) before MANIFEST.json froze them; the scratch and the real evaluation are
identical.

## Corrections to the write-up (10 December 2026)

- "Reached reliable attenuation with far fewer interactions" is now "earlier first observed attainment". REINFORCE lost
  the all-ten criterion at 0.5M and 1M before regaining it.
- The tuning difference is now stated correctly. Both settings came from 1M-interaction tuning runs. PPO's was tuned
  historically on the nominal arm, with best-checkpoint selection. REINFORCE's was newly tuned under each delay
  condition. The earlier claim that REINFORCE's criterion "rewards fast learning" while PPO's did not was wrong.
- "PPO improved steadily" is qualified. At 3 ms its pooled power rose from −0.23 to +3.02 dB, and failures from 1 to
  2 of 10, between 2M and 3M. At 2 ms it rose slightly between 0.1M and 0.25M.
- Added finding: REINFORCE's pooled RMS force at 0 ms rose from 7.99 to 23.42 N between 102,000 and 1.0M interactions,
  while its mean capped cost improved from −8.26 to −10.53 dB.
