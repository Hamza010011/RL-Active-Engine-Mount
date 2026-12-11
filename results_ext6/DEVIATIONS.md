# Plan 6: deviations and corrections after freezing

1. **Analysis summary line (see `correction/AMENDMENT_1.md` for the frozen source, corrected source and diff) (corrected after the single evaluation; no data changed).** `ext6/analyze.py` as frozen
   (code hash d7e69a88...a3b8, in ANALYSIS_PLAN_6.md and MANIFEST_6_DESIGN.json) decided the "relative robustness
   criterion" lines from the verdict text: `startswith("non-inferior")` is also true for "non-inferiority not shown".
   It therefore printed "MET" for both architectures although N0-F and N0-H were not shown (upper endpoints +4.05 and
   +3.72 dB, above the 1 dB margin). The plan's rule (section 6: the criterion requires both the superiority and the
   non-inferiority test to pass) is unchanged. The line now decides on the interval endpoints. The first output is
   kept as `eval/summary_v0_with_criterion_bug.{md,json}`; the corrected run differs only in the two criterion
   entries (True -> False). The eight hypothesis estimates, intervals and verdicts, and every other output, are
   identical. The evaluation files (`eval/eval_interp.npz`, `eval/eval_extsev.npz`) were produced once by the frozen
   `ext6/evaluate.py` and were not re-run or modified. Code hash after the correction:
   54a2af873477d96194e578050b71abfbe6da71f1e1bd2cab6f29bfaa36b1f11b (only `ext6/analyze.py` changed).
2. **Freeze time.** The plan's status line gives 17:50 UTC; `MANIFEST_6_DESIGN.json` was written at 17:48:17 UTC and
   the first training run started at 17:48:26 UTC. The hashed plan text was not changed.
3. **Training.** All 40 runs completed on their first attempt (3,000,000 interactions, 500 rollouts, finite final
   policies) in three worker batches of at most 112 minutes; no run was interrupted or repeated.
4. **Replay.** In a separate copy with `ext6/analyze.py` restored to its frozen text (code hash d7e69a88...a3b8 again),
   `ext6/evaluate.py` (EVAL6_RERUN=1) regenerated both evaluation files after deleting the copied ones: 1,434 + 1,651
   arrays, all identical to the stored evaluation (4 December 2026).
