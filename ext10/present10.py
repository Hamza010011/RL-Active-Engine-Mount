"""Extension D presentation figure (added after the analysis; not part of the frozen code).

Redraws results_ext10/fig_delaychange.png from the same stored data (eval/eval.npz and summary.json) with plain tick
labels in newtons and a y range fitted to the per-seed values. It computes nothing new; the frozen analysis
(ext10/analyze10.py) and its figure are unchanged.
  python3 ext10/present10.py      # -> results_ext10/fig_delaychange_presentation.png"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]
from ext10.config10 import R10, CURVE, POST, ARMS              # noqa: E402

E = np.load(os.path.join(R10, "eval", "eval.npz"))
S = json.load(open(os.path.join(R10, "summary.json")))
STY = {"FR": ("#2a78d6", "-", "o", True), "FRS": ("#7b4fc9", "--", "s", False)}
NAME = {"FR": "FR (constant per episode)", "FRS": "FR-switch (one change per episode)"}
COND = {"up": "0 → 2 ms", "down": "2 → 0 ms"}
TICKS = [3, 5, 10, 20, 30]

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e4e3df", "grid.linewidth": 0.6, "axes.edgecolor": "#52514e", "xtick.color": "#52514e",
                     "ytick.color": "#52514e", "legend.frameon": False, "axes.axisbelow": True})
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=(1.15, 1.15, 1)))
t = (np.arange(CURVE[0], CURVE[1]) + 0.5) * 0.02
for j, cond in enumerate(("up", "down")):
    a_ = ax[j]
    a_.axvspan(0, POST * 0.02, color="#f1efe8", zorder=0)
    a_.plot(t, np.sqrt(E["passive|curve"].mean(1)), color="#0b0b0b", lw=1.0, label="passive mount")
    for a in ARMS:
        c, ls, _, _ = STY[a]
        a_.plot(t, np.sqrt(E[f"{a}|{cond}|curve"].mean((1, 2))), color=c, ls=ls, lw=1.5, label=NAME[a])
    a_.axvline(0, color="#52514e", lw=0.8, ls=":")
    a_.set_yscale("log")
    a_.set_ylim(2.5, 35)
    a_.yaxis.set_major_locator(FixedLocator(TICKS))
    a_.yaxis.set_major_formatter(FixedFormatter([str(v) for v in TICKS]))
    a_.yaxis.set_minor_locator(NullLocator())
    a_.set_title(f"delay {COND[cond]}", fontsize=8)
    a_.set_xlabel("time since the change [s]")
    if j == 0:
        a_.set_ylabel("pooled RMS transmitted force [N]")
b = ax[2]
for i, cond in enumerate(("up", "down")):
    fr, fs = (S["arms"][f"{a}|{cond}"]["P_post"]["seed_vs_passive_db"] for a in ("FR", "FRS"))
    for s_ in range(len(fr)):
        b.plot([i - 0.12, i + 0.12], [fr[s_], fs[s_]], color="#b5b3ad", lw=0.6, zorder=2)
    for a, v, dx in (("FR", fr, -0.12), ("FRS", fs, 0.12)):
        c, _, mk, fill = STY[a]
        b.scatter(np.full(len(v), i + dx), v, s=12, marker=mk, color=c, facecolors=c if fill else "none", linewidths=0.8, zorder=3)
b.set_xticks([0, 1]); b.set_xticklabels([COND["up"], COND["down"]])
b.set_xlim(-0.5, 1.5); b.set_ylim(-13, -9)
b.set_ylabel("power in 0.5 s after the change,\nrelative to passive [dB]")
b.set_title("each trained policy (lines pair seeds)", fontsize=8)
fig.tight_layout(w_pad=1.2)
h, lab = ax[0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=7)
fig.savefig(os.path.join(R10, "fig_delaychange_presentation.png"), dpi=260, bbox_inches="tight")
print("written", os.path.join(R10, "fig_delaychange_presentation.png"))
