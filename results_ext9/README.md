# Extension S: own-law start-up check (exploratory, evaluation only)

Plan: `ext9/PLAN_STARTUP.md`, hashed with the code in `DESIGN.json` before the evaluation. Code: `ext9/startup9.py`.
Full tables: `summary.md` and `summary.json`; arrays: `eval.npz`. Deviations from the plan: none.

**Question.** Do the comparisons between FxLMS-based controllers and directly learned controllers change when every
controller runs its own control law during the unscored 2 s start-up?

**Why.** In the frozen evaluations of Plans 3 and 6, every FxLMS controller (fixed step, ETS, PPO supervisor) ran a
common fixed step mu_pre = 2e-3 during the 100 unscored start-up blocks, and IMC + memory a shared IMC warm-up law,
whereas the model-free learned policies ran their own law. The scored blocks were the same for all.

**What was done.** The stored, hashed controllers were re-evaluated with each running its own law from zero
coefficients during the start-up, on the Plan 3 interpolation bank (0, 1, 2 ms) and the Plan 6 interpolation bank
(0–4 ms). Nothing was retrained. The frozen results are unchanged and remain the primary results. Both banks had
already been evaluated, so everything here is exploratory.

**Check.** The rerun of the stored protocol reproduced the stored arrays exactly (Plan 3: 72 of 72; Plan 6: 347 of
347) before the new protocol was scored.

## Findings

1. **Within the training range (0–2 ms) the start-up protocol made no material difference.** No scored result of any
   controller changed by 0.01 dB or more (mean RMS force, pooled power or capped cost). Only the unscored start-up
   changed (fixed-step FxLMS on the Plan 6 bank: −7.4 → −8.4 dB over the first 1.5 s).
2. **The architecture comparison of Stages 1–2 is unaffected on this point.** With 2 ms of extra delay the PPO
   supervisor transmitted 2.97 N (mean per-episode RMS) under either protocol, against 42.1 N for model-free direct
   PPO trained at the nominal delay; fixed-step FxLMS 3.10 / 3.11 N.
3. **The main classical comparison is unaffected within the training range.** Fixed-step FxLMS minus FR in pooled power
   at 2 ms: −2.72 dB [−5.20, −0.05] under both protocols; minus HR: −2.08 dB [−4.17, −0.15] (95 % crossed bootstrap,
   unadjusted).
4. **Outside the training range the protocol mattered.** At 3 ms fixed-step FxLMS transmitted 52.7 N instead of 40.6 N
   (capped cost −2.59 instead of −3.49 dB; episodes above passive 37.5 % instead of 31.2 %), so FxLMS minus FR moved from
   +2.12 to +4.38 dB [−0.65, +18.63] and minus HR from +3.69 to +5.95 dB [+2.13, +14.31]. At 2.5 ms the delay-refitted
   IMC + memory transmitted 36.3 N instead of 41.5 N.

## Limits

- Exploratory: both banks were already used.
- The ETS and the PPO supervisor were fitted or trained on episodes that began after the common warm-up, so their
  own-law start-up is outside the conditions they were fitted for.
- Start-up is one of several differences between the architectures. Budget (0.5M against 3M interactions), settings,
  tuning, action and observation also differ, and are reported, not removed (supporting documentation, Appendix A.5).

Reproduce: `python ext9/startup9.py` (checks `DESIGN.json` first; about 2 minutes). Tests: `python -m pytest -q ext9/tests`.
