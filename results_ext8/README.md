# Extension L: learning curves under a fixed 3M training schedule — results (exploratory)

Question: do PPO and REINFORCE differ in the number of interactions needed to achieve reliable force attenuation,
rather than only in their final checkpoints?

The plan (`ext8/PLAN_CURVES.md`) and the rerun code were frozen before the reruns (`DESIGN.json`). The 120 checkpoints
and the evaluation and analysis code were frozen before evaluation (`MANIFEST.json`). Full tables are in `summary.md`;
the figure is `fig_curves8.png`. Deviations: none.

**Setup.** FR is PPO with Plan 6's frozen setting; RER is REINFORCE with a learned value baseline, newly tuned in
Extension R. Both have feedforward observations, delays of 0–2 ms drawn during training, the same 10 seeds and
3,000,000 interactions.
- **Reruns:** each of the 20 runs was rerun once to save deterministic checkpoints at 102,000, 252,000, 504,000,
  1,002,000, 2,004,000 and 3,000,000 interactions (complete batches). All 20 reruns reproduced their stored final
  policies exactly. The 3M checkpoints' evaluations were identical to the stored ones (56 of 56 arrays), so the curves
  belong to the runs that were already evaluated.
- **Evaluation:** Plan 6's already-used interpolation bank, at 0 and 2 ms (inside the training range) and 3 ms (stress
  test). Everything here is exploratory.

**What these curves are.** They are learning curves under a fixed 3M training schedule, not separate budget
experiments. The learning rate decays to zero at 3M, so the 1M checkpoint is not what a run scheduled for 1M would
give. Settings are fixed throughout: no retuning and no checkpoint selection. Actor-update counts are not equalised:
PPO takes 110 actor steps per batch and REINFORCE takes 1.

## Findings (conditional on these settings)

1. **Early in training, REINFORCE attained the criterion first and PPO did not.** At the first checkpoint (102,000
   interactions; 0.2 min of training for REINFORCE, 0.3 min for PPO):
   - All 10 REINFORCE policies were at least 6 dB below passive at both 0 and 2 ms, none was worse than passive, and
     the pooled power was about −9 dB.
   - At the same point, 7–8 of the 10 PPO policies were worse than passive, with pooled power +12 to +14 dB.
   - The differences were large (RER − FR: −23.4 dB [−27.2, −15.2] at 0 ms and −21.4 dB [−25.8, −13.8] at 2 ms). The
     worse-than-passive counts differed (McNemar p = 0.008 at 0 ms and 0.016 at 2 ms).
   - The pattern held at 252,000 interactions.
2. **REINFORCE's progress was not monotonic: earlier first observed attainment, not sustained reliability.**
   - At 0.5M and 1M its pooled power rose to about 0 dB relative to passive (−0.5 and +0.4 dB at 0 ms), with 1–2
     policies worse than passive. It recovered by 2M (−11.5 dB) and reached −12.8 dB at 3M.
   - Its "all 10 policies ≤ −6 dB" criterion was met at 0.1M and 0.25M, lost at 0.5M and 1M, and met again from 2M.
3. **PPO first attained the criterion at 3M, the last checkpoint. It was not monotonic at every delay.**
   - Pooled power at 0 ms fell at every checkpoint: +14.4, +14.2, +6.3, −0.9, −7.9, −12.9 dB from 0.1M to 3M.
   - At 2 ms it rose slightly from +12.1 to +12.5 dB between 0.1M and 0.25M, then fell.
   - Its worse-than-passive count at 0 ms fell from 8 to 0, and reached 0 by 2M.
4. **No difference in final pooled force power was detected** at 0 or 2 ms (Extension R).
   At 1M and 2M, no difference was detected either; every interval included 0.
5. **Outside the training range (3 ms), neither method improved monotonically.**
   - REINFORCE's early checkpoints transmitted less force than passive (−3.0 dB pooled at 0.1M). From 1M on they
     amplified (+8.4 to +11.3 dB), and 4–7 of its policies were worse than passive.
   - PPO went from 8 policies worse than passive at 0.1M to 1 at 2M, then 2 at 3M, as its pooled power rose from
     −0.23 to +3.02 dB. It also rose between 0.25M and 0.5M (+12.5 to +12.8 dB).
   - At 2M, RER − FR was +11.5 dB [+7.4, +22.8].
6. **Score and physical outcome diverged during training.** At 0 ms, REINFORCE's pooled RMS force rose from 7.99 N
   at 102,000 interactions to 23.42 N at 1.0M, while its mean capped cost improved from −8.26 to −10.53 dB. This does
   not identify the cap alone as the cause: the capped cost also normalises each episode by its passive power and
   averages over episodes, whereas pooled power is a ratio of sums.
7. **Wall time to a checkpoint was similar for both methods,** because simulation dominates. REINFORCE took 6.9 min per
   full run and PPO 8.0 min, rerun under the same conditions (two runs at a time on two cores). REINFORCE reached each
   checkpoint slightly sooner.

**Answer, as far as this evidence goes:**
- Under the fixed 3M schedule and these settings, REINFORCE showed the earlier first observed attainment of the
  all-ten criterion within the training range: at the first checkpoint, 102,000 interactions, against 3,000,000 for
  PPO. That is not stable convergence with 30 times less training: REINFORCE lost the criterion at 0.5M and 1M and
  regained it from 2M.
- Outside the training range, REINFORCE's policies amplified from 1M on.
- PPO first attained the criterion later and was not monotonic at 3 ms either; it had fewer failures than REINFORCE
  there from 1M on.

## Limits

- Exploratory: the bank was already used, and many comparisons were made without correction.
- Tuning was not symmetric:
  - Both learning rates came from 1M-interaction tuning runs on validation profiles.
  - PPO's setting is historical: Plan 3 tuned it on the nominal arm, with best-checkpoint selection, and it was not
    retuned for randomised training.
  - REINFORCE was newly tuned under each delay condition, scored on its final policy.
- One implementation of each method; 10 seeds.
- The checkpoint resolution limits when attainment was first observed: REINFORCE may have met the criterion before
  102,000 interactions, and PPO somewhere between 2M and 3M.
- A checkpoint is not equivalent to an independent run with that budget.
