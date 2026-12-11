"""Select the plan-5 training settings from the tuning runs (validation only). Rule (design draft): lowest
best-checkpoint validation cost, ties broken by final cost. Writes results_ext5/selected_hp.json and
results_ext5/tuning.md.   python3 ext5/select.py"""
import glob, json, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = os.path.join(ROOT, "results_ext5", "tune")
db = lambda x: 10 * np.log10(x)
ARMS = (("ffrand", "Feedforward, delay-randomised (validation: mean over 0-2 ms)"),
        ("hnom", "History, nominal (validation: 0 ms)"),
        ("hrand", "History, delay-randomised (validation: mean over 0-2 ms)"))
sel, md = {}, ["# Plan-5 tuning (validation only)", "",
               "1,000,000 interactions per setting, one seed per setting. Rule: lowest best-checkpoint validation cost, "
               "ties broken by final cost. Costs in dB (10 log10 of mean J).", ""]
for arm, title in ARMS:
    R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(T, arm, "*.json")))]
    assert len(R) == 12, (arm, len(R))
    R.sort(key=lambda r: (round(r["best"], 12), round(r["final"], 12)))
    b = R[0]
    sel[arm] = dict(delay=b["delay"], lags=b["lags"], lr=b["lr"], std0=b["std0"], tune_seed=b["seed"],
                    best_db=db(b["best"]), final_db=db(b["final"]))
    md += [f"## {title}", "", "| lags | lr | initial std | seed | best (dB) | final (dB) | train (s) |", "|---|---|---|---|---|---|---|"]
    for r in R:
        mark = " **selected**" if r is b else ""
        md.append(f"| {r['lags']} | {r['lr']:g} | {r['std0']:g} | {r['seed']} | {db(r['best']):.2f}{mark} | "
                  f"{db(r['final']):.2f} | {r['seconds_train']:.0f} |")
    gap = db(R[1]["best"]) - db(b["best"])
    md += ["", f"Margin to the next setting: {gap:.2f} dB (one seed per setting, so this is not a reliable ranking).", ""]
json.dump(sel, open(os.path.join(ROOT, "results_ext5", "selected_hp.json"), "w"), indent=1)
open(os.path.join(ROOT, "results_ext5", "tuning.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
print(json.dumps(sel, indent=1))
