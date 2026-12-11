"""Choose the REINFORCE learning rate per arm from the tuning runs (ext7/PLAN_REINFORCE.md, section 5; validation only).
Score of a learning rate: the mean validation cost of its two final policies (equal episode counts, so this is the
pooled mean). If the winner lies at an end of the grid and the edge extension has not been run, writes
results_ext7/edge_extension.json and stops (run the tuning workers again, then this script). Otherwise writes
results_ext7/selected_lr.json and results_ext7/tuning.md.   python ext7/select7.py"""
import glob, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]
from ext7.config7 import (ORDER7, LR_GRID, LR_EDGE, R7, EDGE7, SELECTED7, tune_jobs, tune_path)   # noqa: E402

db = lambda x: 10 * np.log10(x)
jobs = tune_jobs()
missing = [j for j in jobs if not os.path.exists(tune_path(*j))]
assert not missing, f"{len(missing)} tuning runs are missing, e.g. {missing[:3]}"
edge = json.load(open(EDGE7)) if os.path.exists(EDGE7) else {}
sel, need, md = {}, {}, ["# Extension R: REINFORCE learning-rate tuning (validation only)", "",
                         "1,000,000 interactions per run, two seeds per learning rate, final policy scored. Validation: 48 "
                         "profiles; RE0 at 0 ms, RER mean over 0-2 ms. Rule: lowest mean validation cost of the two final "
                         "policies. Costs in dB (10 log10 of mean J).", ""]
for arm in ORDER7:
    R = [json.load(open(tune_path(a, lr, s))) for a, lr, s in jobs if a == arm]
    lrs = sorted({r["hp"]["lr"] for r in R})
    score = {lr: float(np.mean([r["val_final"] for r in R if r["hp"]["lr"] == lr])) for lr in lrs}
    best = min(lrs, key=lambda lr: score[lr])
    at_edge = "low" if best == min(LR_GRID) else "high" if best == max(LR_GRID) else None
    if at_edge and arm not in edge:
        need[arm] = LR_EDGE[at_edge]
        continue
    hrs = sum(r["seconds"] for r in R) / 3600
    sel[arm] = dict(lr=best, val_db=db(score[best]), runs=len(R), interactions=int(sum(r["steps"] for r in R)),
                    hours=hrs, edge_extension=edge.get(arm))
    md += [f"## {arm}", "", "| learning rate | seed | final validation (dB) | mean of the two (dB) | wall time (min) |",
           "|---|---|---|---|---|"]
    for lr in lrs:
        rs = sorted((r for r in R if r["hp"]["lr"] == lr), key=lambda r: r["seed"])
        for k, r in enumerate(rs):
            mark = (f"{db(score[lr]):.2f}" + (" **selected**" if lr == best else "")) if k == 0 else ""
            md.append(f"| {lr:g} | {r['seed']} | {db(r['val_final']):.2f} | {mark} | {r['seconds'] / 60:.1f} |")
    gap = sorted(db(v) for v in score.values())
    md += ["", f"Margin to the next learning rate: {gap[1] - gap[0]:.2f} dB. Tuning effort: {len(R)} runs, "
           f"{sel[arm]['interactions']:,} interactions, {hrs:.2f} h of wall time (two runs at a time on two cores).", ""]
if need:
    json.dump({**edge, **need}, open(EDGE7, "w"), indent=1)
    sys.exit(f"edge extension needed for {need}; written {EDGE7}. Run the tuning workers again, then this script.")
json.dump(sel, open(SELECTED7, "w"), indent=1)
open(os.path.join(R7, "tuning.md"), "w").write("\n".join(md) + "\n")
print(json.dumps(sel, indent=1))
