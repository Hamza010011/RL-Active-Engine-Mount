"""POST HOC (not in ext7/PLAN_REINFORCE.md): why capped J and pooled force power rank PPO and REINFORCE differently.
Capped J normalises each episode by its own passive power, so every episode counts equally; pooled power is a ratio of
sums, dominated by the high-force profiles. Descriptive only, written after seeing the planned results.
  python ext7/posthoc7.py  ->  results_ext7/posthoc.md"""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]
from ext7.config7 import R6, R7, D2                               # noqa: E402

P6, E7 = np.load(os.path.join(R6, "eval", "eval_interp.npz")), np.load(os.path.join(R7, "eval", "eval_interp_re.npz"))
g = lambda d, a, k: (E7 if a in ("RE0", "RER") else P6)[f"interp|d{d}|{a}|{k}"]
db = lambda x: 10 * np.log10(x)
L = ["# Post hoc, descriptive (not in the plan): capped J versus pooled power", "",
     "Written after the planned results were seen. Profiles split at the median passive force power of the bank.", "",
     "| arm | delay | median episode power ratio [dB] | pooled power, low-force half [dB] | pooled power, high-force half [dB] | effort RMS [N] |",
     "|---|---|---|---|---|---|"]
for d in (0, D2):
    Pp = g(d, "passive", "P")[0]
    low = Pp < np.median(Pp)
    for a in ("F0", "RE0", "FR", "RER"):
        P = g(d, a, "P")
        L.append(f"| {a} | {d / 2:g} ms | {np.median(db(P / Pp[None])):+.2f} | {db(P[:, low].mean() / Pp[low].mean()):+.2f} | "
                 f"{db(P[:, ~low].mean() / Pp[~low].mean()):+.2f} | {np.sqrt(g(d, a, 'Pu').mean()):.2f} |")
open(os.path.join(R7, "posthoc.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
