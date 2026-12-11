# Deviations from ext7/PLAN_REINFORCE.md

None. Tuning, selection (learning rate 3e-4 for both arms, inside the grid, so no edge extension), the 20 final runs,
the reproduction check (28 of 28 F0 arrays equal to Plan 6) and the analysis followed the plan.

Notes:
- The figure layout of `ext7/analyze7.py` was corrected (legend placement) on scratch data, before
  `MANIFEST_FINAL.json` froze the evaluation and analysis code and before any REINFORCE evaluation existed.
- `ext7/posthoc7.py` and `results_ext7/posthoc.md` are post hoc and descriptive. They were written after the planned
  results were seen, to explain why capped J and pooled power rank the methods differently.
- Panel (c) of `fig_reinforce.png` shows the training cost of the stochastic policies, so it includes exploration
  noise. REINFORCE's action standard deviation stayed at about 0.02 (final 0.0199). PPO's final standard deviation was
  not recorded in Plan 6. The panel is therefore not a like-for-like comparison of the deterministic policies that were
  evaluated.

## Correction (10 December 2026, after the results)

The plan (section 5) says that 12 tuning runs per arm are "the same count and per-run budget that PPO's settings
received in Plans 3 and 5". The arms were not tuned symmetrically, and that wording, which the first version of
`README.md` repeated, suggests otherwise. The comparison is between Plan 6's frozen PPO setting and newly tuned
REINFORCE settings:
- F0 and FR both use learning rate 1e-3 and std 0.02. Plan 3 tuned that setting on the nominal feedforward arm, and it
  was not retuned for FR.
- REINFORCE was tuned for each arm separately.

`README.md` is corrected. The frozen plan and `summary.md` are left as they were.
