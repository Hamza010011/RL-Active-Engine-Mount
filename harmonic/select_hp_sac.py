"""Select PPO, SAC and TD3 settings for the 504,000-interaction comparison (validation only): lowest best-checkpoint validation
cost, ties broken by the final cost. Writes results_sac/selected_hp.json and results_sac/tuning.md.
  python3 harmonic/select_hp_sac.py"""
import glob, json, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "results_sac")
db = lambda x: 10 * np.log10(x)
rows, sel = [], {}
for algo, pat in (("ppo", "tune_ppo/modelfree_*.json"), ("sac", "tune_sac/modelfree_*.json"), ("td3", "tune_td3/modelfree_*.json")):
    if not glob.glob(os.path.join(D, pat)):
        continue
    runs = []
    for p in sorted(glob.glob(os.path.join(D, pat))):
        d = json.load(open(p))
        hp = (dict(lr=d["lr"], std0=d["std0"]) if algo == "ppo" else dict(lr=d["lr"], h=d["h_per_dim"], updates=d["updates"])
              if algo == "sac" else dict(lr=d["lr"], expl=d["expl"], updates=d["updates"]))
        secs = d.get("seconds") if algo == "ppo" else d["seconds_train"] + d["seconds_eval"]
        runs.append((round(db(d["best"]), 9), db(d["curve"][-1][1]), hp, d["seed"], secs))
    runs.sort(key=lambda r: (r[0], r[1]))
    sel[algo] = runs[0][2]
    for r in runs:
        rows.append(f"| {algo.upper()} | {', '.join(f'{k}={v:g}' for k, v in r[2].items())} | {r[3]} | {r[0]:.2f} | {r[1]:.2f} | "
                    f"{r[4]/60:.1f} |" + (" **selected**" if r is runs[0] else ""))
json.dump(sel, open(os.path.join(D, "selected_hp.json"), "w"), indent=1)
txt = ["# Tuning at 504,000 interactions (model-free arm, validation set, one seed per setting)", "",
       "| algorithm | setting | seed | best val J [dB] | final val J [dB] | wall time [min] |", "|---|---|---|---|---|---|"] + rows
open(os.path.join(D, "tuning.md"), "w").write("\n".join(txt) + "\n")
print("\n".join(txt)); print(sel)
