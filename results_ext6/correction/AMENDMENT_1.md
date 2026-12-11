# Plan 6, amendment 1: reporting correction of the combined-criterion summary line

Date: 4 December 2026 (UTC), after the single evaluation of the reserved bank and before any report used the result.

**What was wrong.** In the frozen `ext6/analyze.py` (file SHA-256
56dccce87656f4cc61f77ff378c762acf0bc843d7dd320f2111a57a5e5430155, recorded in `MANIFEST_6_DESIGN.json`; code hash
d7e69a889883ce4e37a183d04b9d8f8d997237279d813c18cfe833ca9165a3b8), the line that summarises the plan's combined
relative-robustness criterion tested the verdict text with `startswith("non-inferior")`, which is also true for
"non-inferiority not shown". It printed "MET" for both architectures although N0-F and N0-H were not shown.

**Correction.** The line now implements the already declared rule (section 6 of ANALYSIS_PLAN_6.md: the criterion
requires the superiority test and the non-inferiority test to pass) from the interval endpoints. No hypothesis,
margin, alpha level, bootstrap or decision rule changed, and no new data were generated for the correction.

**Files.**
- `analyze_frozen.py.txt`: the original frozen source (byte-identical to the hashed file; SHA-256 56dccce8...0155).
- `analyze_corrected.py.txt`: the corrected source (SHA-256 f2099738...c270); code hash after the correction
  54a2af873477d96194e578050b71abfbe6da71f1e1bd2cab6f29bfaa36b1f11b.
- `analyze.diff`: the complete difference (one line replaced by a four-line block with a comment).
- `MANIFEST_6_DESIGN.json` and `MANIFEST_6.json` are kept as written; they still record the frozen hashes.

**Unchanged.** The evaluation arrays (`eval/eval_interp.npz`, `eval/eval_extsev.npz`) were produced once by the frozen
`ext6/evaluate.py` and are untouched. `eval/summary_v0_with_criterion_bug.{md,json}` (frozen code) and
`eval/summary.{md,json}` (corrected code) differ only in the two criterion entries (True -> False); the eight
estimates, intervals, Monte Carlo errors, resample counts and individual verdicts, and every secondary output, are
identical.
