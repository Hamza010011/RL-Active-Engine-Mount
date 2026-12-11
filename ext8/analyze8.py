"""Analysis of extension L (ext8/PLAN_CURVES.md, sections 5-6): learning curves under a fixed 3M training schedule,
deterministic checkpoints, FR (PPO, frozen Plan 6 setting) versus RER (REINFORCE, newly tuned). EXPLORATORY: Plan 6's
interpolation bank was already used. Definitions are Plan 6's: per-seed ratio = 10 log10(mean P / mean passive P);
worse than passive = ratio > 0.01 dB; "halves the RMS force" = ratio <= -6 dB.
Writes results_ext8/summary.md, summary.json and fig_curves8.png.   python ext8/analyze8.py"""
import json, math, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]
import matplotlib                                                  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402
from ext5.stats import boot_contrast                               # noqa: E402
from ext8.config8 import (ORDER8, SEEDS, CKPTS, MAIN, DELAYS8, AMP_DB, HALVE_DB, R6, R8, BOOT_SEED8, NBOOT8,  # noqa: E402
                          record_path)

db = lambda x: 10 * np.log10(x)
E = np.load(os.path.join(R8, "eval", "eval_curves.npz"))
P6 = np.load(os.path.join(R6, "eval", "eval_interp.npz"))
assert E["seeds"].tolist() == list(SEEDS) and E["checkpoints"].tolist() == list(CKPTS)
g = lambda d, arm, n, k: E[f"interp|d{d}|{arm}|c{n}|{k}"]
Pp = {d: P6[f"interp|d{d}|passive|P"][0] for d in DELAYS8}
NAME = {"FR": "PPO (FR)", "RER": "REINFORCE (RER)"}
ms = lambda d: f"{d / 2:g} ms"
M = lambda n: f"{n / 1e6:g}M"
info = json.load(open(os.path.join(R8, "eval", "eval_curves.json")))


def mcnemar_p(fail_a, fail_b):
    """Exact two-sided McNemar test on matched binary outcomes."""
    b, c = int(np.sum(fail_a & ~fail_b)), int(np.sum(~fail_a & fail_b))
    n = b + c
    if n == 0:
        return 1.0, b, c
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n), b, c


recs = {a: [json.load(open(record_path(a, s))) for s in SEEDS] for a in ORDER8}
S = {"reruns_reproduced": info["reruns_reproduced"], "check_3M": info["check_3M"]}
for a in ORDER8:
    for i, n in enumerate(CKPTS):
        el = np.array([r["checkpoints"][i]["elapsed_s"] for r in recs[a]]) / 60
        S[f"time|{a}|{n}"] = dict(mean_min=float(el.mean()), min_min=float(el.min()), max_min=float(el.max()))
for d in DELAYS8:
    for a in ORDER8:
        for n in CKPTS:
            P = g(d, a, n, "P")
            r = db(P.mean(1) / Pp[d].mean())
            S[f"arm|{a}|{n}|{d}"] = dict(pooled_power_db=float(db(P.mean() / Pp[d].mean())), pooled_rms_N=float(np.sqrt(P.mean())),
                                        J_db=float(db(g(d, a, n, "J").mean())), worse=int((r > AMP_DB).sum()),
                                        halve=int((r <= HALVE_DB).sum()), seed_ratios_db=r.tolist(),
                                        median_db=float(np.median(r)), iqr_db=float(np.subtract(*np.percentile(r, [75, 25]))))
    for n in CKPTS:
        ra, rb = (db(g(d, a, n, "P").mean(1) / Pp[d].mean()) for a in ("RER", "FR"))
        pw = boot_contrast([g(d, "RER", n, "P"), g(d, "FR", n, "P")], (1, -1), alpha=0.05, n=NBOOT8, seed=BOOT_SEED8)
        jc = boot_contrast([g(d, "RER", n, "J"), g(d, "FR", n, "J")], (1, -1), alpha=0.05, n=NBOOT8, seed=BOOT_SEED8)
        p, b, c = mcnemar_p(ra > AMP_DB, rb > AMP_DB)
        S[f"cmp|{n}|{d}"] = dict(power_db=pw[:3], J_db=jc[:3], mcnemar_p=p, only_reinforce_worse=b, only_ppo_worse=c)
    for a in ORDER8:
        first = next((n for n in CKPTS if S[f"arm|{a}|{n}|{d}"]["halve"] == 10), None)
        held = first is not None and all(S[f"arm|{a}|{n}|{d}"]["halve"] == 10 for n in CKPTS if n >= first)
        S[f"reliable|{a}|{d}"] = dict(first_all_halve=first, held_afterwards=held)

# ------------------------------------------------------------------ report
L = ["# Extension L: learning curves under a fixed 3M training schedule — FR (PPO) vs RER (REINFORCE), EXPLORATORY", "",
     "Deterministic checkpoints (exploration noise off) of the same 10 seeds, on Plan 6's already-used interpolation bank "
     "(64 profiles). The learning rate decays to zero at 3M, so a checkpoint is not equivalent to an independent run with "
     "that budget. Frozen Plan 6 PPO setting versus newly tuned REINFORCE setting; actor-update counts are not equalised "
     "(PPO 110 actor steps per 6,000-interaction batch, REINFORCE 1).", "",
     f"Reruns reproduced the stored final policies: {S['reruns_reproduced']}. Check of the 3M checkpoints against the stored "
     f"evaluations: {S['check_3M']}.", "", "## Elapsed training time at each checkpoint [min], mean (range)", "",
     "| arm | " + " | ".join(M(n) for n in CKPTS) + " |", "|---|" + "---|" * len(CKPTS)]
for a in ORDER8:
    L.append(f"| {NAME[a]} | " + " | ".join(f"{S[f'time|{a}|{n}']['mean_min']:.1f} ({S[f'time|{a}|{n}']['min_min']:.1f}–{S[f'time|{a}|{n}']['max_min']:.1f})"
                                           for n in CKPTS) + " |")
L.append("\nTwo runs at a time on two cores, both methods rerun under the same conditions.")
for d in DELAYS8:
    tag = " (stress test, outside the training range)" if d == 6 else ""
    L += ["", f"## {ms(d)}{tag}", "", "| measure | arm | " + " | ".join(M(n) for n in CKPTS) + " |", "|---|---|" + "---|" * len(CKPTS)]
    for key, lab, fmt in (("pooled_power_db", "pooled power vs passive [dB]", "{:+.2f}"), ("pooled_rms_N", "pooled RMS force [N]", "{:.2f}"),
                          ("worse", "policies worse than passive (of 10)", "{}"), ("halve", "policies ≤ −6 dB (of 10)", "{}"),
                          ("J_db", "capped J [dB]", "{:.2f}"), ("median_db", "median per-seed ratio [dB]", "{:+.2f}"),
                          ("iqr_db", "IQR of per-seed ratios [dB]", "{:.2f}")):
        for a in ORDER8:
            L.append(f"| {lab} | {NAME[a]} | " + " | ".join(fmt.format(S[f'arm|{a}|{n}|{d}'][key]) for n in CKPTS) + " |")
    L += ["", "RER − FR (negative favours REINFORCE; 95 % paired-seed crossed bootstrap; exact McNemar on worse-than-passive):", "",
          "| checkpoint | power [dB] | capped J [dB] | worse only RER / only FR | McNemar p |", "|---|---|---|---|---|"]
    for n in CKPTS:
        c = S[f"cmp|{n}|{d}"]
        L.append(f"| {M(n)}{'' if n in MAIN else ' (early)'} | {c['power_db'][0]:+.2f} [{c['power_db'][1]:+.2f}, {c['power_db'][2]:+.2f}] | "
                 f"{c['J_db'][0]:+.2f} [{c['J_db'][1]:+.2f}, {c['J_db'][2]:+.2f}] | {c['only_reinforce_worse']} / {c['only_ppo_worse']} | {c['mcnemar_p']:.3f} |")
    L.append("")
    for a in ORDER8:
        r = S[f"reliable|{a}|{d}"]
        L.append(f"- {NAME[a]}: all 10 policies ≤ −6 dB first at "
                 + (f"{M(r['first_all_halve'])} ({r['first_all_halve']:,} interactions); "
                    f"{'held at every later checkpoint' if r['held_afterwards'] else 'NOT held at every later checkpoint'}"
                    if r["first_all_halve"] else "no checkpoint"))
json.dump(S, open(os.path.join(R8, "summary.json"), "w"), indent=1)
open(os.path.join(R8, "summary.md"), "w").write("\n".join(L) + "\n")

# ------------------------------------------------------------------ figure: one column per delay
STY = {"FR": ("#2a78d6", "-", "o", True), "RER": ("#2a78d6", "--", "^", False)}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e4e3df", "grid.linewidth": 0.6, "axes.edgecolor": "#52514e", "xtick.color": "#52514e",
                     "ytick.color": "#52514e", "legend.frameon": False, "axes.axisbelow": True})
fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.3), sharex=True, gridspec_kw=dict(height_ratios=(2, 1)))
x = np.array(CKPTS) / 1e6
for j, d in enumerate(DELAYS8):
    top, bot = ax[0, j], ax[1, j]
    top.axhline(0, color="#0b0b0b", lw=1.0)
    for a in ORDER8:
        c, ls, mk, fill = STY[a]
        jit = 0.94 if a == "FR" else 1.06
        for n in CKPTS:
            r = S[f"arm|{a}|{n}|{d}"]["seed_ratios_db"]
            top.scatter(np.full(10, n / 1e6 * jit), r, s=6, marker=mk, color=c, facecolors=c if fill else "none",
                        linewidths=0.6, alpha=0.45, zorder=2)
        top.plot(x, [S[f"arm|{a}|{n}|{d}"]["pooled_power_db"] for n in CKPTS], color=c, ls=ls, marker=mk, ms=4, lw=1.5,
                 mfc=c if fill else "white", zorder=3, label=f"{NAME[a]}, pooled")
        bot.plot(x * jit, [S[f"arm|{a}|{n}|{d}"]["worse"] for n in CKPTS], color=c, ls=ls, marker=mk, ms=4, lw=1.3,
                 mfc=c if fill else "white", label=NAME[a])
    top.set_title(f"{ms(d)}" + (" (stress test)" if d == 6 else " (training range)"), fontsize=8)
    bot.set_ylim(-0.6, 10.6); bot.set_yticks([0, 5, 10])
    bot.set_xscale("log"); bot.set_xticks(x); bot.set_xticklabels([f"{v:g}" for v in x], fontsize=6.5)
    bot.minorticks_off()
    bot.set_xlabel("interactions [millions], log scale")
    if j == 0:
        top.set_ylabel("power relative to passive [dB]")
        bot.set_ylabel("policies worse\nthan passive (of 10)")
fig.tight_layout(h_pad=0.6, w_pad=1.0)
h, lab = ax[0, 0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=7)
fig.savefig(os.path.join(R8, "fig_curves8.png"), dpi=260, bbox_inches="tight")
print(f"written {os.path.join(R8, 'summary.md')} and fig_curves8.png")
