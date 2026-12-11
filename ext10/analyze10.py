"""Extension D analysis (ext10/PLAN_DELAYCHANGE.md, Section 5). Reads results_ext10/eval/eval.npz; writes summary.md,
summary.json and fig_delaychange.png. EVAL10_DRY=1 analyses the scratch evaluation instead (dry_summary.md).

Two frozen tests, one-sided 0.025 each, read from the upper endpoints of two-sided 95 % crossed-bootstrap intervals
(training seed IDs resampled jointly across configurations; profile IDs jointly across configurations, seeds and both
directions; 100,000 resamples, recorded seed):
- primary: Delta_switch = 10 log10(M_FRS / M_FR), M = uncapped transmitted-force power over the 25 blocks (0.5 s)
  after the change, pooled over samples, profiles, training seeds and the two directions (equal weight) before the log;
  supported if the upper endpoint < 0 dB;
- nominal non-inferiority: the same ratio for constant 0 ms over all scored blocks; established if the upper
  endpoint < +1 dB. Both properties are claimed only if both hold. Everything else is descriptive."""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from ext5.stats import boot_contrast                              # noqa: E402
from ext10.config10 import (R10, NBOOT, BOOT_SEED, ALPHA, MARGIN, AMP_DB, ARMS, LABEL, CURVE, CONDITIONS, POST,   # noqa: E402
                            POST_LONG, PRE)

DRY = os.environ.get("EVAL10_DRY") == "1"
SRC = os.path.join(R10, "dry" if DRY else "eval", "eval.npz")
E = dict(np.load(SRC))
NB = 2000 if DRY else NBOOT
db = lambda x: 10 * np.log10(x)
THR = 10 ** (AMP_DB / 10)
f2 = lambda r: "{:+.2f} [{:+.2f}, {:+.2f}]".format(*r[:3])
COND_NAME = {"const0": "constant 0 ms", "const2": "constant 2 ms", "up": "0 → 2 ms", "down": "2 → 0 ms"}
S = {"source": os.path.relpath(SRC, ROOT), "nboot": NB, "boot_seed": BOOT_SEED, "alpha_two_sided": ALPHA}


def contrast(XA, XB, seed):
    return boot_contrast([XA, XB], [1, -1], alpha=ALPHA, n=NB, seed=seed, seeds="paired", scale="db")


# ---------------------------------------------------------------- frozen tests
X = {a: 0.5 * (E[f"{a}|up|P_post"] + E[f"{a}|down|P_post"]) for a in ARMS}
prim = contrast(X["FRS"], X["FR"], BOOT_SEED)
Y = {a: E[f"{a}|const0|P_full"] for a in ARMS}
nonf = contrast(Y["FRS"], Y["FR"], BOOT_SEED + 1)
S["primary"] = dict(estimate_db=prim[0], ci95=[prim[1], prim[2]], mc_se_endpoints=[prim[3], prim[4]],
                    supported=bool(prim[2] < 0), rule="upper endpoint < 0 dB")
S["noninferiority_0ms"] = dict(estimate_db=nonf[0], ci95=[nonf[1], nonf[2]], mc_se_endpoints=[nonf[3], nonf[4]],
                               established=bool(nonf[2] < MARGIN), margin_db=MARGIN, rule="upper endpoint < +1 dB")
S["both"] = bool(S["primary"]["supported"] and S["noninferiority_0ms"]["established"])

# ---------------------------------------------------------------- descriptive
desc = {}
for i, (cond, win) in enumerate([(c, w) for c in ("up", "down") for w in ("P_post", "P_post50", "P_pre", "P_full")]
                                + [("const0", "P_full"), ("const2", "P_full")]):
    desc[f"{cond}|{win}"] = contrast(E[f"FRS|{cond}|{win}"], E[f"FR|{cond}|{win}"], BOOT_SEED + 10 + i)
desc["both|P_post50"] = contrast(*(0.5 * (E[f"{a}|up|P_post50"] + E[f"{a}|down|P_post50"]) for a in ("FRS", "FR")), BOOT_SEED + 30)
S["descriptive_contrasts_db"] = {k: list(v[:3]) for k, v in desc.items()}

rows = {}
for a in ARMS:
    for cond in CONDITIONS:
        r = {}
        for win in ("P_post", "P_post50", "P_pre", "P_full"):
            P, Pp = E[f"{a}|{cond}|{win}"], E[f"passive|{win}"]
            r[win] = dict(pooled_rms_N=float(np.sqrt(P.mean())), vs_passive_db=float(db(P.mean() / Pp.mean())),
                          policies_above_passive=int((P.mean(1) > THR * Pp.mean()).sum()),
                          episodes_above_passive=int((P > THR * Pp[None, :]).sum()), episodes=int(P.size),
                          seed_vs_passive_db=[float(v) for v in db(P.mean(1) / Pp.mean())])
        r["capped_J_db"] = float(db(E[f"{a}|{cond}|J"].mean()))
        r["uncapped_Ju_db"] = float(db(E[f"{a}|{cond}|Ju"].mean()))
        r["capped_J_post_db"] = float(db(E[f"{a}|{cond}|J_post"].mean()))
        pk = E[f"{a}|{cond}|peak_post50"]
        r["peak_post50_N"] = dict(median=float(np.median(pk)), p90=float(np.percentile(pk, 90)), max=float(pk.max()))
        r["peak_full_N"] = dict(median=float(np.median(E[f"{a}|{cond}|peak_full"])), max=float(E[f"{a}|{cond}|peak_full"].max()))
        rows[f"{a}|{cond}"] = r
S["arms"] = rows
S["passive"] = {w: float(np.sqrt(E[f"passive|{w}"].mean())) for w in ("P_post", "P_post50", "P_pre", "P_full")}
S["passive_peak_post50_N"] = dict(median=float(np.median(E["passive|peak_post50"])), max=float(E["passive|peak_post50"].max()))
seed_delta = db(X["FRS"].mean(1) / X["FR"].mean(1))
S["primary_per_seed_db"] = [float(v) for v in seed_delta]
S["primary_seeds_favouring_FRS"] = int((seed_delta < 0).sum())

# ---------------------------------------------------------------- report
n_seeds, K = E["FR|up|P_post"].shape
L = [f"# Extension D: hidden delay changes within an episode{' — DRY RUN, scratch bank' if DRY else ''}", "",
     "Does training with hidden delay changes during an episode improve PPO's recovery from those changes, without "
     "substantially degrading performance when the delay stays constant?", "",
     f"FR: the ten frozen Plan 6 policies (one hidden delay per episode). FR-switch: ten new runs with one hidden change per "
     f"training episode. {n_seeds} paired training seeds, {K} profiles, the same noise and change blocks for both. "
     f"Bootstrap: {NB:,} resamples, seed {BOOT_SEED}.", "",
     "## Frozen tests (one-sided 0.025 each; upper endpoint of the two-sided 95 % interval)", "",
     "| test | FR-switch − FR [dB] | rule | result |", "|---|---|---|---|",
     f"| Primary: power in the 0.5 s after the change, both directions | {f2(prim)} | upper < 0 dB | "
     f"{'supported' if S['primary']['supported'] else 'not supported'} |",
     f"| Nominal non-inferiority: constant 0 ms, all scored blocks | {f2(nonf)} | upper < +1 dB | "
     f"{'established' if S['noninferiority_0ms']['established'] else 'not established'} |", "",
     f"Both properties: {'claimed' if S['both'] else 'not claimed'} (claimed only if both hold). "
     "An unsuccessful non-inferiority test does not establish inferiority.", "",
     f"Monte Carlo standard error of the endpoints: primary {prim[3]:.3f} / {prim[4]:.3f} dB; non-inferiority "
     f"{nonf[3]:.3f} / {nonf[4]:.3f} dB. Primary per seed (FR-switch − FR, both directions pooled): "
     + ", ".join(f"{v:+.1f}" for v in seed_delta) + f" dB; {S['primary_seeds_favouring_FRS']} of {n_seeds} favour FR-switch.", "",
     "## Descriptive contrasts (95 %, unadjusted)", "", "| condition | window | FR-switch − FR [dB] |", "|---|---|---|"]
WN = {"P_post": "0.5 s after the change", "P_post50": "1 s after the change", "P_pre": "0.5 s before the change",
      "P_full": "all scored blocks"}
for k, v in desc.items():
    c, w = k.split("|")
    L.append(f"| {COND_NAME.get(c, 'both directions')} | {WN[w]} | {f2(v)} |")
L += ["", "## Pooled RMS transmitted force [N] (power relative to the matched passive reference [dB])", "",
      "| configuration | condition | 0.5 s before | 0.5 s after | 1 s after | all scored blocks |", "|---|---|---|---|---|---|"]
for a in ARMS:
    for cond in CONDITIONS:
        r = rows[f"{a}|{cond}"]
        L.append(f"| {LABEL[a]} | {COND_NAME[cond]} | " + " | ".join(
            f"{r[w]['pooled_rms_N']:.2f} ({r[w]['vs_passive_db']:+.1f})" for w in ("P_pre", "P_post", "P_post50", "P_full")) + " |")
L.append("| Passive mount | any | " + " | ".join(f"{S['passive'][w]:.2f}" for w in ("P_pre", "P_post", "P_post50", "P_full")) + " |")
L += ["", "Windows are placed at each profile's change block also for the constant conditions, so the columns compare like "
      "with like.", "", "## Failures, peaks and capped cost", "",
      "| configuration | condition | policies above passive, 0.5 s after (of 10) | episodes above passive, 0.5 s after | "
      "policies above passive, all blocks | episodes above passive, all blocks | peak in 1 s after: median / 90th pct / max [N] | "
      "capped J, all blocks [dB] | capped J, 0.5 s after [dB] | uncapped Ju [dB] |", "|---|---|---|---|---|---|---|---|---|---|"]
for a in ARMS:
    for cond in CONDITIONS:
        r = rows[f"{a}|{cond}"]
        p, f_ = r["P_post"], r["P_full"]
        L.append(f"| {LABEL[a]} | {COND_NAME[cond]} | {p['policies_above_passive']} | {p['episodes_above_passive']}/{p['episodes']} | "
                 f"{f_['policies_above_passive']} | {f_['episodes_above_passive']}/{f_['episodes']} | "
                 f"{r['peak_post50_N']['median']:.1f} / {r['peak_post50_N']['p90']:.1f} / {r['peak_post50_N']['max']:.1f} | "
                 f"{r['capped_J_db']:.2f} | {r['capped_J_post_db']:.2f} | {r['uncapped_Ju_db']:+.2f} |")
L += [f"| Passive mount | any | — | — | — | — | {S['passive_peak_post50_N']['median']:.1f} / — / {S['passive_peak_post50_N']['max']:.1f} | — | — | — |",
      "", f"Above passive: mean power more than {AMP_DB} dB above the matched passive power (policies: pooled over profiles; "
      "episodes: per seed and profile). Capped cost is the training reward's cost; an improved capped score does not imply "
      "lower physical force.", "",
      "## Per-seed power relative to passive in the 0.5 s after the change [dB]", "", "| configuration | direction | seeds 6100–6109 |", "|---|---|---|"]
for a in ARMS:
    for cond in ("up", "down"):
        L.append(f"| {LABEL[a]} | {COND_NAME[cond]} | " + ", ".join(f"{v:+.1f}" for v in rows[f"{a}|{cond}"]["P_post"]["seed_vs_passive_db"]) + " |")
json.dump(S, open(os.path.join(R10, "dry_summary.json" if DRY else "summary.json"), "w"), indent=1)
open(os.path.join(R10, "dry_summary.md" if DRY else "summary.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L[:22]))

# ---------------------------------------------------------------- figure
if not DRY:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    STY = {"FR": ("#2a78d6", "-", "o", True), "FRS": ("#7b4fc9", "--", "s", False)}
    NAME = {"FR": "FR (constant per episode)", "FRS": "FR-switch (one change per episode)"}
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
            c, ls, mk, fill = STY[a]
            a_.plot(t, np.sqrt(E[f"{a}|{cond}|curve"].mean((1, 2))), color=c, ls=ls, lw=1.5, label=NAME[a])
        a_.axvline(0, color="#52514e", lw=0.8, ls=":")
        a_.set_yscale("log")
        a_.set_title(f"delay {COND_NAME[cond]}", fontsize=8)
        a_.set_xlabel("time since the change [s]")
        if j == 0:
            a_.set_ylabel("pooled RMS transmitted force [N]")
    b = ax[2]
    b.axhline(0, color="#0b0b0b", lw=1.0)
    for i, cond in enumerate(("up", "down")):
        for a in ARMS:
            c, ls, mk, fill = STY[a]
            v = rows[f"{a}|{cond}"]["P_post"]["seed_vs_passive_db"]
            x = np.full(len(v), i + (-0.12 if a == "FR" else 0.12))
            b.scatter(x, v, s=12, marker=mk, color=c, facecolors=c if fill else "none", linewidths=0.8, zorder=3)
        for s_ in range(len(v)):
            b.plot([i - 0.12, i + 0.12], [rows[f"FR|{cond}"]["P_post"]["seed_vs_passive_db"][s_],
                                          rows[f"FRS|{cond}"]["P_post"]["seed_vs_passive_db"][s_]], color="#b5b3ad", lw=0.6, zorder=2)
    b.set_xticks([0, 1]); b.set_xticklabels([COND_NAME["up"], COND_NAME["down"]])
    b.set_xlim(-0.5, 1.5)
    b.set_ylabel("power in 0.5 s after the change,\nrelative to passive [dB]")
    b.set_title("each trained policy (lines pair seeds)", fontsize=8)
    fig.tight_layout(w_pad=1.2)
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=7)
    fig.savefig(os.path.join(R10, "fig_delaychange.png"), dpi=260, bbox_inches="tight")
    print("figure written")
