# Extension D: hidden delay changes within an episode — results

**Question.** Does training with hidden delay changes during an episode improve PPO's recovery from those changes,
without substantially degrading performance when the delay stays constant?

**Design** (`ext10/PLAN_DELAYCHANGE.md`, frozen before training in `DESIGN.json`). FR is Plan 6's ten frozen
feedforward PPO policies (one hidden delay per training episode, 0–2 ms). FR-switch is ten new runs with the same
seeds, PPO settings, observations, reward and 3M interactions, but one hidden change per training episode (a different
final delay, at a random time 3–5 s after the episode start). Both were evaluated once on a new bank of 64
interpolation profiles, with the same noise and the same per-profile change times, at constant 0 ms, constant 2 ms,
0 → 2 ms and 2 → 0 ms. Full tables: `summary.md`, `summary.json`; figure: `fig_delaychange.png`.

**Checks.**
- Development checks 1–6 pass (`ext10/tests`, 7 tests). The scheduled-change rollout reproduced Plan 6's stored FR
  arrays at constant 0 and 2 ms (4 of 4) and Plan 6's stored delay-step arrays (12 of 12) before the design was frozen.
- The training schedule put each delay at each block with frequency 0.2 ± 0.003 over 48,000 drawn schedules, and
  within 0.02 of 0.2 in every training run's own record.
- The FR policies and records matched `MANIFEST_6.json`; all 20 policies were hashed in `MANIFEST.json` before the
  bank was generated.
- A replay of the evaluation reproduced all 99 stored arrays exactly. The primary estimate recomputed from the stored
  time-aligned curves agrees (−0.015 dB).

## Findings

1. **No improvement was detected.** FR-switch − FR, transmitted-force power in the 0.5 s after the change, both
   directions pooled: **−0.01 dB [−0.62, +0.51]** (95 %, upper endpoint not below 0). Per direction (descriptive):
   0 → 2 ms −0.17 [−0.95, +0.46], 2 → 0 ms +0.15 [−0.47, +0.93]. Per seed −1.5 to +1.1 dB; 5 of 10 seeds favour
   FR-switch. The interval corresponds to a power ratio of about 0.87–1.13 (roughly 13 % lower to 12 % higher power):
   evidence against a substantially larger benefit under this analysis, but not an equivalence test, and modest
   effects in either direction remain possible.
2. **Similar post-change transients (descriptive).** In the 0.5 s after the change the pooled RMS force was
   6.57–6.78 N for both configurations, against 5.08–5.26 N in the same windows at constant delay (about 2 dB more),
   and the time-aligned pooled curves lie close together. This does not establish identical trajectories or recovery
   times. No policy of either configuration exceeded passive in that window; 2–5 of 640
   seed-profile episodes did.
3. **Nominal non-inferiority: not established; the result is unresolved.** Constant 0 ms, all scored blocks:
   **−3.85 dB [−9.30, +2.45]**. The point estimate favours FR-switch, but the upper endpoint allows about 76 % higher
   power, whereas the +1 dB margin allows about 26 %. FR's power at 0 ms is strongly concentrated: one episode (seed
   6106, profile 6, 9.9 dB above passive) carries 55 % of it, and FR seed 6106 was 1.8 dB above passive over the
   episode. Without a sensitivity analysis this does not establish that the episode explains the interval's width, and
   it stays in the analysis. The result is evidence neither that FR-switch is worse nor that it is better.
4. **Other descriptive results.** Constant 2 ms, all blocks: −2.21 dB [−6.51, +1.30]. Capped cost was similar (all
   blocks at 0 ms: −13.13 dB for FR, −13.04 dB for FR-switch). Peaks in the 1 s after the change were similar (median
   about 14 N after a change for both; maxima 147–168 N, against a passive maximum of 191 N). Over whole episodes, 0–3
   of 640 episodes per condition were above passive for either configuration.
5. **Training.** 9.4–10.5 min per run on two cores; final-rollout training reward −0.07 to −0.11, except seed 6108
   (−0.24). Diagnostics only.

**Answer, as far as this evidence goes.** Under this simulator and training configuration, no improvement in post-change
force power was detected from training with one hidden delay change per episode, and non-inferiority at constant 0 ms
was not established. Neither property is claimed. The conclusion is limited to one hidden change per episode, this
feedforward architecture and PPO configuration, and the tested delay range; it does not settle whether stacked history,
more frequent changes or another training schedule would help.

## Limits

- An idealised switched delay line (an increase replays older commands, a decrease skips them); one change per
  episode; only 0 ↔ 2 ms changes evaluated.
- One fixed, untuned PPO configuration with feedforward observations; no stacked history; ten seeds.
- FxLMS was not evaluated under the switching delay.
- The result does not show whether the shared post-change transient comes from the delay-line discontinuity, from
  adaptation time or from the policy, and it does not show online delay identification.

Figures: `fig_delaychange.png` (frozen analysis) and `fig_delaychange_presentation.png` (the same data redrawn with plain
tick labels by `ext10/present10.py`). Deviations: `DEVIATIONS.md` (two training attempts restarted from the beginning;
no effect on results). Reported in: project report Section 5 (one sentence); supporting documentation Section 5.6.
Reproduce: `README_CODE.md`, section 9.
