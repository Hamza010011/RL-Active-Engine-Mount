"""Values given in the report that no stored summary prints verbatim, recomputed from the stored arrays.

Run from the package root after tools/assemble_data.py (reads stored results only, writes nothing):
  python tools/derived_results.py
Each value is printed next to the value given in the report; exit status 0 if all agree at the report's precision.

1. Table 4, Stage 4 row (H-rand at 3 ms, exploratory reconstruction from results_ext5/fresh5/eval.npz): capped cost J,
   uncapped cost Ju, pooled RMS force and passive pooled RMS force.
2. Table 4, Stage 5 rows, and Section 6: the same quantities as written by ext6/analyze.py
   (results_ext6/eval/summary.json).
3. Table C.2: model-free direct PPO retrained for 504,000 interactions, against the 3M runs
   (results_ext/matched/eval_matched.npz).
4. Section 4: mean per-episode RMS force on the Stage 2 fresh interpolation bank (results_ext/fresh3/eval.npz)."""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import CFG                                              # noqa: E402  (CFG.lam: effort weight of the cost)

checks = []


def show(label, value, report, fmt):
    text = format(value, fmt)                                       # rounded as printed in the report
    same = float(text) == float(report)
    checks.append(same)
    print(f"  {label:58s} {text:>9s}   report {report:>9s}   {'ok' if same else 'DIFFERENT'}")


def db(x):
    return 10 * np.log10(x)


# 1. In the Stage 4 arrays, J is the per-episode capped cost; the uncapped cost Ju is rebuilt from the per-episode force
#    and effort powers, Ju = (P + lam * E) / max(P_passive, 1). Arrays have shape (seeds, profiles); d6 = 3 ms.
print("Table 4, Stage 4 (fresh interpolation bank, 3 ms)")
z = np.load(os.path.join(ROOT, "results_ext5", "fresh5", "eval.npz"), allow_pickle=True)
k = lambda q: z[f"interp|d6|hrand|{q}"]
r, rp, ef = k("rms_N"), k("rms_passive_N"), k("effort_N")
Ju = (r ** 2 + CFG.lam * ef ** 2) / np.maximum(rp ** 2, 1.0)
show("H-rand: capped J [dB]", db(k("J").mean()), "-10.77", ".2f")
show("H-rand: uncapped Ju [dB]", db(Ju.mean()), "+11.65", "+.2f")
show("H-rand: pooled RMS force [N]", np.sqrt((r ** 2).mean()), "43.2", ".1f")
show("H-rand: passive pooled RMS force [N]", np.sqrt((rp ** 2).mean()), "18.6", ".1f")

# 2. Delay index into (0, 0.5, 1, 1.5, 2, 2.5, 3, 4) ms.
print("Table 4 and Section 6, Stage 5 (reserved interpolation bank)")
s = json.load(open(os.path.join(ROOT, "results_ext6", "eval", "summary.json")))
for arm, i, rJ, rJu, rrms in (("F0", 4, "-3.30", "+15.25", "60.7"), ("FR", 6, "-8.68", "+10.00", "31.8"),
                              ("HR", 6, None, None, "26.6"), ("fixed", 6, "-3.49", "+11.07", "40.6"),
                              ("passive", 6, "-0.44", "0.00", "22.5")):
    a, ms = s[f"arm|{arm}|{i}"], (0, 0.5, 1, 1.5, 2, 2.5, 3, 4)[i]
    if rJ:
        show(f"{arm} at {ms} ms: capped J [dB]", a["J_db"], rJ, ".2f")
        show(f"{arm} at {ms} ms: uncapped Ju [dB]", a["Ju_db"] + 0.0, rJu, "+.2f")
    show(f"{arm} at {ms} ms: pooled RMS force [N]", a["pooled_rms_N"], rrms, ".1f")

# 3. Model-free arm retrained for 504,000 interactions with the settings tuned at 10^6 (Stage 2 public bank).
print("Table C.2 (Stage 2 public interpolation bank; exploratory budget-matched rerun)")
m = np.load(os.path.join(ROOT, "results_ext", "matched", "eval_matched.npz"), allow_pickle=True)
k = lambda arm, q: m[f"public|PPO modelfree, {arm}|{q}"]
show("mean episode RMS, 504,000 interactions, best checkpoint [N]", k("0.5M, best", "rms_N").mean(), "11.05", ".2f")
show("mean episode RMS, 3M interactions, best checkpoint [N]", k("3M, best (pilot)", "rms_N").mean(), "3.24", ".2f")

# 4. Mean per-episode RMS force, averaged over profiles and learned seeds.
print("Section 4 (Stage 2 fresh interpolation bank, nominal delay)")
f3 = np.load(os.path.join(ROOT, "results_ext", "fresh3", "eval.npz"), allow_pickle=True)
for arm, label, rep in (("ppo", "PPO supervising FxLMS", "2.90"), ("fixed", "Fixed-step FxLMS", "3.06"),
                        ("rl_modelfree", "Direct PPO (model-free)", "3.09")):
    show(label + " [N]", f3[f"interp|{arm}|rms_N"].mean(), rep, ".2f")
show("passive mount [N]", f3["interp|fixed|rms_passive_N"].mean(), "16.4", ".1f")

print(f"\n{sum(checks)} of {len(checks)} values equal the report.")
sys.exit(0 if all(checks) else 1)
