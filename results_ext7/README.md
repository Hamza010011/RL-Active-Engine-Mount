# Extension R: REINFORCE with a learned value baseline versus PPO — results (exploratory)

Plan: `ext7/PLAN_REINFORCE.md`, frozen before tuning (`DESIGN.json`). The evaluation and analysis code and the 20
policies were frozen before evaluation (`MANIFEST_FINAL.json`). Full tables are in `summary.md` and `summary.json`; the
figure is `fig_reinforce.png`. Deviations: none (`DEVIATIONS.md`).

**Status.** The evaluation bank is Plan 6's interpolation bank, which was already used, so every result below is
exploratory. Some 16 comparisons per outcome were made without multiplicity correction, so an interval that excludes 0
may be a chance finding. A confirmatory claim would need a new frozen plan and a fresh bank.

**Check.** The extension's evaluation step re-scored the stored Plan 6 F0 policies at 0 and 2 ms. All 28 metric arrays
were identical to Plan 6's, so PPO and REINFORCE were scored by the same procedure.

## Findings (conditional on these settings: one implementation, 10 seeds per arm, 3M interactions)

1. **Average force reduction within the training range (0–2 ms).** No difference was detected between REINFORCE and
   PPO in pooled force power, for either training condition, at any delay from 0 to 2 ms. Every 95 % interval
   includes 0. For example:
   - RE0 − F0 at 0 ms: −2.84 dB [−7.75, +2.17];
   - RER − FR at 2 ms: +0.36 dB [−2.20, +3.02].

   Relative to passive, pooled force power inside each arm's training range was:
   - at 0 ms: −10.4 dB for F0 and −13.2 dB for RE0;
   - over 0–2 ms: −12.9 to −13.8 dB for FR and −12.8 to −13.0 dB for RER.
2. **PPO achieved lower mean capped cost.**
   - Capped cost J was lower for FR than for RER by 1.6–1.9 dB at 0–1.5 ms; those intervals exclude 0.
   - The median trained policy (across the ten seeds) favoured PPO by 1.0 dB (nominal) and 2.3 dB (randomised) at
     0 ms. That describes a typical trained instance, not a typical episode.
   - PPO's best seeds were better at 0 ms: −15.8 against −14.2 dB under nominal training, and −16.2 against −13.8 dB
     under randomised training.
   - A post-hoc, descriptive check (`posthoc.md`) found PPO about 2 dB better on the median seed-profile episode. REINFORCE did as
     well as PPO or better on the high-force profiles, which dominate pooled power. That is why the two outcomes rank
     the methods differently.
3. **Seed-to-seed variability favoured REINFORCE.** Within the training range, REINFORCE's policies were much more
   alike: interquartile range 0.65–0.78 dB against 1.84–4.39 dB for PPO, and standard deviation 0.6–0.8 dB against
   2.7–4.0 dB. PPO's wider spread came from a few weaker seeds (F0 −3.2 dB and FR −9.4 dB at 0 ms) alongside its
   better best seeds.
4. **Failures (policies above passive).**
   - Inside the training range, neither randomised arm had a failure up to 2 ms.
   - Nominal training failed at 2 ms for both algorithms: F0 8/10, RE0 6/10 (McNemar p = 0.63).
   - Just beyond the training range, delay-randomised REINFORCE degraded sooner. At 3 ms, 7/10 RER policies were above
     passive against 2/10 for FR. All 5 discordant seeds went the same way (McNemar p = 0.062, not significant at
     0.05).
   - Pooled power at 4 ms was 3.35 dB higher for RER [+0.60, +7.90].
5. **Cost of learning.**
   - Same 3,000,000 interactions per run.
   - Similar wall time: 7.2–7.4 min per run for REINFORCE against 7.6–7.7 min for PPO, two runs at a time on two
     cores; simulation dominates both.
   - REINFORCE took 500 actor gradient steps per run, against PPO's 55,000.
   - Settings were not tuned symmetrically. The PPO arms use Plan 6's frozen setting (learning rate 1e-3, std 0.02).
     That setting came from Plan 3's tuning of the nominal feedforward arm (12 runs × 1M interactions) and was not
     retuned for FR; Plan 5's tuning of a randomised feedforward arm preferred 3e-4, but Plan 6 did not use it.
     REINFORCE was newly tuned for each arm on validation profiles (12 runs × 1M interactions, about 0.5 h per arm).
   - Selected REINFORCE learning rate: 3e-4 for both arms. RE0's margin over 1e-4 was only 0.10 dB. Every learning
     rate of 3e-3 or above diverged to the cost cap.

**Answer to the question, as far as this evidence goes:**
- PPO did not show a clear advantage in average force reduction within the training range.
- No difference in final pooled force power was detected; PPO achieved lower mean capped cost and better best-case
  policies.
- REINFORCE gave more consistent policies across seeds.
- Under delay-randomised training, PPO held up better just beyond the training range. That last finding is
  exploratory and borderline.

## Limits

- Already-used bank; exploratory; no correction for multiple comparisons.
- The comparison is frozen Plan 6 PPO settings against newly tuned REINFORCE settings (see 5). Conclusions are
  conditional on those choices; one implementation of each method.
- REINFORCE's exploration noise barely changed in 500 small, always-clipped steps (final std 0.0199). A different
  standard-deviation setting or batch size could change its results; neither was tuned.
- Panel (c) of the figure shows training cost with exploration noise. PPO's final noise level was not recorded, so the
  panel is not a like-for-like comparison of the evaluated deterministic policies.

Reproduce: see `README_CODE.md`, section 7.
