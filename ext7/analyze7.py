"""Analysis of extension R (ext7/PLAN_REINFORCE.md, section 8). Every result is EXPLORATORY: the interpolation bank was
already used by Plan 6. PPO arms (F0, FR) and the passive mount come from results_ext6/eval/eval_interp.npz; the
REINFORCE arms (RE0, RER) from results_ext7/eval/eval_interp_re.npz. Definitions are Plan 6's (ext6/analyze.py):
per-seed power ratio = 10 log10(mean over profiles of P / mean passive P); failure = ratio > 0.01 dB; 10-seed IQM.
Writes results_ext7/summary.md, summary.json and fig_reinforce.png.   python ext7/analyze7.py"""
import glob, itertools, json, math, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]
import matplotlib                                                  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402
from ext5.stats import boot_contrast                               # noqa: E402
from ext7.config7 import (ORDER7, ARMS7, SEEDS, EVAL_DELAYS, D2, AMP_DB, R6, R7, SELECTED7, BOOT_SEED7, NBOOT7,  # noqa: E402
                          final_path)

db = lambda x: 10 * np.log10(x)
P6 = np.load(os.path.join(R6, "eval", "eval_interp.npz"))
E7 = np.load(os.path.join(R7, "eval", "eval_interp_re.npz"))
assert P6["seeds"].tolist() == E7["seeds"].tolist() == list(SEEDS), "matched seeds in the same order"
g = lambda d, arm, k: (E7 if arm in ORDER7 else P6)[f"interp|d{d}|{arm}|{k}"]
ARMS = ("F0", "RE0", "FR", "RER")
PAIRS = (("RE0", "F0", "nominal training"), ("RER", "FR", "randomised training"))
NAME = {"F0": "PPO, nominal (F0)", "FR": "PPO, randomised (FR)", "RE0": "REINFORCE, nominal (RE0)",
        "RER": "REINFORCE, randomised (RER)"}
ms = lambda d: d / 2.0
iqm = lambda x: float((0.5 * x[2] + x[3:7].sum() + 0.5 * x[7]) / 5)


def signflip_p(diff):
    """Exact two-sided sign-flip test of mean(diff) = 0 over all 2^n sign patterns."""
    diff = np.asarray(diff, float)
    obs = abs(diff.mean())
    signs = np.array(list(itertools.product((1, -1), repeat=len(diff))))
    return float(np.mean(np.abs(signs @ diff / len(diff)) >= obs - 1e-12))


def mcnemar_p(fail_a, fail_b):
    """Exact two-sided McNemar test on matched binary outcomes."""
    b, c = int(np.sum(fail_a & ~fail_b)), int(np.sum(~fail_a & fail_b))
    n = b + c
    if n == 0:
        return 1.0, b, c
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n), b, c


S, L = {}, ["# Extension R: REINFORCE with a learned value baseline vs PPO (feedforward) — EXPLORATORY", "",
            "Plan 6's reserved interpolation bank (64 profiles) was already used, so nothing here is confirmatory. "
            "Seeds 6100-6109 are matched across algorithms (same initial weights and environment seeds). "
            "Power is the uncapped transmitted-force power; dB values relative to the passive mount unless stated.", ""]

# ------------------------------------------------------------------ per arm and delay
for d in EVAL_DELAYS:
    Pp = g(d, "passive", "P")[0]
    S[f"passive|{d}"] = dict(pooled_rms_N=float(np.sqrt(Pp.mean())), J_db=float(db(g(d, "passive", "J").mean())),
                             Ju_db=float(db(g(d, "passive", "Ju").mean())))
    for arm in ARMS:
        P = g(d, arm, "P")
        r = db(P.mean(1) / Pp.mean())
        x = np.sort(r)
        S[f"arm|{arm}|{d}"] = dict(
            pooled_power_db=float(db(P.mean() / Pp.mean())), pooled_rms_N=float(np.sqrt(P.mean())),
            J_db=float(db(g(d, arm, "J").mean())), Ju_db=float(db(g(d, arm, "Ju").mean())),
            failures=int((r > AMP_DB).sum()), episodes_above_pct=float(100 * np.mean(db(P / Pp[None]) > AMP_DB)),
            seed_ratios_db=r.tolist(), median_db=float(np.median(r)), iqr_db=float(np.subtract(*np.percentile(r, [75, 25]))),
            min_db=float(x[0]), max_db=float(x[-1]), sd_db=float(np.std(r, ddof=1)), iqm_db=iqm(x))

# ------------------------------------------------------------------ comparisons
for a, b, _ in PAIRS:
    for d in EVAL_DELAYS:
        Pp = g(d, "passive", "P")[0]
        ra, rb = (db(g(d, x, "P").mean(1) / Pp.mean()) for x in (a, b))
        pw = boot_contrast([g(d, a, "P"), g(d, b, "P")], (1, -1), alpha=0.05, n=NBOOT7, seed=BOOT_SEED7)
        jc = boot_contrast([g(d, a, "J"), g(d, b, "J")], (1, -1), alpha=0.05, n=NBOOT7, seed=BOOT_SEED7)
        p_mc, nb, nc = mcnemar_p(ra > AMP_DB, rb > AMP_DB)
        S[f"cmp|{a}-{b}|{d}"] = dict(power_db=pw[:3], J_db=jc[:3], seed_diff_mean_db=float((ra - rb).mean()),
                                     seed_diff_median_db=float(np.median(ra - rb)), signflip_p=signflip_p(ra - rb),
                                     seeds_better=int((ra < rb).sum()), mcnemar_p=p_mc, only_reinforce_fails=nb,
                                     only_ppo_fails=nc)

# ------------------------------------------------------------------ cost of learning
recs = {arm: [json.load(open(final_path(arm, s))) for s in SEEDS] for arm in ORDER7}
p6rec = {arm: [json.load(open(os.path.join(R6, "train", f"{arm}_{s}.json"))) for s in SEEDS] for arm in ("F0", "FR")}
sel = json.load(open(SELECTED7))
cost = {}
for arm in ARMS:
    R = recs[arm] if arm in ORDER7 else p6rec[arm]
    sec = np.array([r["seconds"] for r in R])
    cost[arm] = dict(interactions=int(R[0]["steps"]), minutes_mean=float(sec.mean() / 60), minutes_min=float(sec.min() / 60),
                     minutes_max=float(sec.max() / 60),
                     actor_steps=int(R[0]["actor_steps"]) if arm in ORDER7 else 500 * 10 * (6000 // 512),
                     value_steps=int(R[0]["value_steps"]) if arm in ORDER7 else 500 * 10 * (6000 // 512),
                     lr=R[0]["hp"]["lr"])
    if arm in ORDER7:
        cost[arm].update(clipped_frac=float(np.mean([r["diag_clipped_frac"] for r in R])),
                         baseline_ev_last50=float(np.mean([np.mean(r["diag_baseline_ev"][-50:]) for r in R])),
                         final_std=float(np.mean([r["diag_std"][-1] for r in R])))
ppo_tune = {}
for tag, pat in (("Plan 3, nominal feedforward model-free (setting used by F0 and FR)", "results_ext/tune/modelfree_lr*/modelfree_*.json"),
                 ("Plan 5, randomised feedforward", "results_ext5/tune/ffrand/*.json")):
    R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(ROOT, pat)))]
    ppo_tune[tag] = dict(runs=len(R), interactions=int(sum(r["steps"] for r in R)), hours=float(sum(r["seconds"] for r in R) / 3600))
S["cost"], S["tuning_reinforce"], S["tuning_ppo"] = cost, sel, ppo_tune

# ------------------------------------------------------------------ report
f2 = lambda v: f"{v:+.2f}"
ci = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"
hdr = "| | " + " | ".join(f"{ms(d):g} ms" for d in EVAL_DELAYS) + " |"
L += ["## 1. Pooled force power relative to passive [dB] (lower is better)", "", hdr, "|---|" + "---|" * len(EVAL_DELAYS)]
for arm in ARMS:
    L.append(f"| {NAME[arm]} | " + " | ".join(f2(S[f'arm|{arm}|{d}']['pooled_power_db']) for d in EVAL_DELAYS) + " |")
L += ["", "Pooled RMS transmitted force [N]:", "", hdr, "|---|" + "---|" * len(EVAL_DELAYS)]
for arm in ARMS + ("passive",):
    key = (lambda d: f"passive|{d}") if arm == "passive" else (lambda d, a=arm: f"arm|{a}|{d}")
    L.append(f"| {NAME.get(arm, 'passive mount')} | " + " | ".join(f"{S[key(d)]['pooled_rms_N']:.2f}" for d in EVAL_DELAYS) + " |")
L += ["", "## 2. Failures: policies above passive (of 10) / share of episodes above passive [%]", "", hdr,
      "|---|" + "---|" * len(EVAL_DELAYS)]
for arm in ARMS:
    L.append(f"| {NAME[arm]} | " + " | ".join(f"{S[f'arm|{arm}|{d}']['failures']} / {S[f'arm|{arm}|{d}']['episodes_above_pct']:.0f}"
                                            for d in EVAL_DELAYS) + " |")
L += ["", "## 3. Capped cost J / uncapped cost Ju [dB of the mean]", "", hdr, "|---|" + "---|" * len(EVAL_DELAYS)]
for arm in ARMS + ("passive",):
    key = (lambda d: f"passive|{d}") if arm == "passive" else (lambda d, a=arm: f"arm|{a}|{d}")
    L.append(f"| {NAME.get(arm, 'passive mount')} | " + " | ".join(f"{S[key(d)]['J_db']:.2f} / {S[key(d)]['Ju_db']:+.2f}"
                                                                  for d in EVAL_DELAYS) + " |")
L += ["", "## 4. Variability across the 10 seeds at 0 ms and 2 ms: per-seed power relative to passive [dB]", "",
      "| arm | delay | median | IQR | min | max | SD | IQM |", "|---|---|---|---|---|---|---|---|"]
for d in (0, D2):
    for arm in ARMS:
        r = S[f"arm|{arm}|{d}"]
        L.append(f"| {NAME[arm]} | {ms(d):g} ms | {r['median_db']:+.2f} | {r['iqr_db']:.2f} | {r['min_db']:+.2f} | "
                 f"{r['max_db']:+.2f} | {r['sd_db']:.2f} | {r['iqm_db']:+.2f} |")
L += ["", "Per-seed values [dB] (seeds 6100-6109 in order):", ""]
for d in (0, D2):
    for arm in ARMS:
        L.append(f"- {NAME[arm]}, {ms(d):g} ms: " + ", ".join(f"{v:+.1f}" for v in S[f'arm|{arm}|{d}']['seed_ratios_db']))
L += ["", "## 5. REINFORCE minus PPO, matched seeds (exploratory; no multiplicity correction; negative favours REINFORCE)", "",
      "Power and J: difference in dB with a 95 % paired-seed crossed bootstrap (20,000 resamples). Seeds: mean of the "
      "matched per-seed differences, exact sign-flip p, and how many seeds REINFORCE has lower power. Failures: "
      "seeds failing only under REINFORCE / only under PPO, exact McNemar p.", "",
      "| contrast | delay | power [dB] | capped J [dB] | per-seed mean diff [dB] | sign-flip p | seeds lower | failures only RE / only PPO | McNemar p |",
      "|---|---|---|---|---|---|---|---|---|"]
for a, b, lab in PAIRS:
    for d in EVAL_DELAYS:
        c = S[f"cmp|{a}-{b}|{d}"]
        L.append(f"| {a} − {b} ({lab}) | {ms(d):g} ms | {ci(c['power_db'])} | {ci(c['J_db'])} | {c['seed_diff_mean_db']:+.2f} | "
                 f"{c['signflip_p']:.3f} | {c['seeds_better']}/10 | {c['only_reinforce_fails']} / {c['only_ppo_fails']} | {c['mcnemar_p']:.3f} |")
L += ["", "## 6. Cost of learning", "",
      "| arm | learning rate | interactions per run | wall time per run [min], mean (range) | actor gradient steps | value gradient steps |",
      "|---|---|---|---|---|---|"]
for arm in ARMS:
    c = cost[arm]
    L.append(f"| {NAME[arm]} | {c['lr']:g} | {c['interactions']:,} | {c['minutes_mean']:.1f} ({c['minutes_min']:.1f}–{c['minutes_max']:.1f}) | "
             f"{c['actor_steps']:,} | {c['value_steps']:,} |")
L += ["", "Wall times: two runs at a time on a two-core machine for both methods (PPO from the Plan 6 records); "
      "machine load can differ between the two studies.", "",
      "REINFORCE diagnostics (never used for decisions): "
      + "; ".join(f"{a}: actor gradient clipped in {100 * cost[a]['clipped_frac']:.0f} % of steps, baseline explained "
                  f"variance {cost[a]['baseline_ev_last50']:.2f} (last 50 batches), final action std {cost[a]['final_std']:.4f}"
                  for a in ORDER7), "", "Tuning effort:", ""]
for a in ORDER7:
    t = sel[a]
    L.append(f"- REINFORCE {a}: {t['runs']} runs, {t['interactions']:,} interactions, {t['hours']:.2f} h; selected learning rate "
             f"{t['lr']:g} (validation {t['val_db']:.2f} dB)" + (f"; edge extension {t['edge_extension']:g}" if t["edge_extension"] else ""))
for tag, t in ppo_tune.items():
    L.append(f"- PPO, {tag}: {t['runs']} runs, {t['interactions']:,} interactions, {t['hours']:.2f} h")
L.append("- Plan 6 trained F0 and FR with the Plan 3 setting (learning rate 1e-3, std 0.02); nothing was tuned in Plan 6.")
json.dump(S, open(os.path.join(R7, "summary.json"), "w"), indent=1)
open(os.path.join(R7, "summary.md"), "w").write("\n".join(L) + "\n")

# ------------------------------------------------------------------ figure
STY = {"F0": ("#eb6834", "-", "o", True), "FR": ("#2a78d6", "-", "o", True), "RE0": ("#eb6834", "--", "^", False),
       "RER": ("#2a78d6", "--", "^", False)}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e4e3df", "grid.linewidth": 0.6, "axes.edgecolor": "#52514e", "xtick.color": "#52514e",
                     "ytick.color": "#52514e", "legend.frameon": False, "axes.axisbelow": True})
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6))
x = np.array(EVAL_DELAYS) / 2.0
for a in ax[:2]:
    a.axvspan(0, 2, color="#f1f0ec", lw=0)
    a.set_xticks(x); a.set_xticklabels([f"{v:g}" for v in x], fontsize=6); a.set_xlabel("extra actuator delay [ms]")
    a.axhline(0, color="#0b0b0b", lw=1.0)
for arm in ARMS:
    c, ls, mk, fill = STY[arm]
    ax[0].plot(x, [S[f"arm|{arm}|{d}"]["pooled_power_db"] for d in EVAL_DELAYS], color=c, ls=ls, marker=mk, ms=3.5, lw=1.4,
               mfc=c if fill else "white", label=NAME[arm])
ax[0].set(ylabel="pooled power relative to passive [dB]", title="(a) Pooled over seeds and profiles")
off = {"F0": -0.18, "RE0": -0.06, "FR": 0.06, "RER": 0.18}
for arm in ARMS:
    c, ls, mk, fill = STY[arm]
    for i, d in enumerate(EVAL_DELAYS):
        r = S[f"arm|{arm}|{d}"]["seed_ratios_db"]
        ax[1].scatter(np.full(len(r), x[i] + off[arm]), r, s=7, marker=mk, color=c, facecolors=c if fill else "none",
                      linewidths=0.7, zorder=3)
ax[1].set(ylabel="power relative to passive [dB]", title="(b) Each policy (one marker per seed)")
for arm in ARMS:
    c, ls, mk, fill = STY[arm]
    R = recs[arm] if arm in ORDER7 else p6rec[arm]
    key = "train_reward_per_batch" if arm in ORDER7 else "train_reward_per_rollout"
    C = -np.array([r[key] for r in R])                                 # training cost per batch, (10, 500)
    n = (np.arange(C.shape[1]) + 1) * 6000 / 1e6
    med, lo, hi = np.median(C, 0), np.percentile(C, 25, 0), np.percentile(C, 75, 0)
    ax[2].plot(n, med, color=c, ls=ls, lw=1.3, label=NAME[arm])
    ax[2].fill_between(n, lo, hi, color=c, alpha=0.12 if fill else 0.07, lw=0)
ax[2].set(yscale="log", xlabel="interactions [millions]", ylabel="training cost per batch",
          title="(c) Learning curves (median, IQR of seeds)")
for a in ax:
    a.title.set_fontsize(8)
fig.tight_layout(w_pad=1.2)                                            # lay out the panels first, then the shared legend
h, lab = ax[0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=6.5)
fig.savefig(os.path.join(R7, "fig_reinforce.png"), dpi=260, bbox_inches="tight")
print(f"written {os.path.join(R7, 'summary.md')} and fig_reinforce.png")
