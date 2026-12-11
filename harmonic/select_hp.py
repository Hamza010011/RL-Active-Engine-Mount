"""Select PPO hyper-parameters per arm from the tuning runs (best validation J of the kept checkpoint), as in the
study's protocol (configurations per method, one run each, separate seeds); the first grid (lr 3e-4/1e-3 x std0
0.1/0.3) was extended to std0 0.03/0.05 because its best settings lay on the low-exploration edge, and once more to
std0 0.01/0.02 for the arms (scratch, modelfree) whose best setting was again on that edge (rule: extend while the best
setting lies on the low edge; the residual arm's best, 0.05, was interior). Writes results_ext/tune/selected_hp.json."""
import glob, json, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
runs = [json.load(open(f)) for f in glob.glob(os.path.join(ROOT, "results_ext", "tune", "*", "*_1*.json"))]
sel, lines = {}, ["| arm | lr | std0 | best val J [dB] | step of best | J at 1M steps [dB] |", "|---|---|---|---|---|---|"]
for arm in ("residual", "scratch", "modelfree"):
    # best kept checkpoint; ties (e.g. the prior is never beaten) broken by the final validation J
    rs = sorted((r for r in runs if r["arm"] == arm), key=lambda r: (round(r["best"], 9), r["curve"][-1][1]))
    for r in rs:
        bi = int(np.argmin([c[1] for c in r["curve"]]))
        lines.append(f"| {arm} | {r['lr']:g} | {r['std0']:g} | {10*np.log10(r['best']):.2f} | {r['curve'][bi][0]} | {10*np.log10(r['curve'][-1][1]):.2f} |")
    sel[arm] = dict(lr=rs[0]["lr"], std0=rs[0]["std0"])
json.dump(sel, open(os.path.join(ROOT, "results_ext", "tune", "selected_hp.json"), "w"), indent=1)
txt = "\n".join(lines) + "\n\nselected: " + json.dumps(sel) + "\n"
open(os.path.join(ROOT, "results_ext", "tune", "tuning.md"), "w").write(txt); print(txt)
