"""Plan 6 pre-specified analysis (ANALYSIS_PLAN_6.md, sections 6-8) of results_ext6/eval/eval_{interp,extsev}.npz.

Primary: uncapped transmitted-force power pooled over seeds and profiles of the interpolation bank,
D = 10 log10(M_A / M_B); eight hypotheses with 99.375 % crossed (seed ID x profile) percentile bootstrap intervals,
100,000 resamples, RNG seed 61051, Monte Carlo standard errors of the endpoints from ten batches; 1,000,000 resamples
with the same seed when an endpoint lies within two standard errors of its threshold, else "numerically unresolved".
Secondary and exploratory outputs (descriptive or unadjusted 95 %) are printed regardless of direction.
  python3 ext6/analyze.py            (EVAL6_DRY=1: the scratch dry run)"""
import itertools, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import CFG                                             # noqa: E402
from ext5.stats import boot_contrast                               # noqa: E402
from ext6.config6 import (ORDER, SEEDS, EVAL_DELAYS, D2, WINDOWS, HYP, ALPHA, MARGIN, NBOOT, NBOOT_BIG, BOOT_SEED,  # noqa: E402
                          MC_BATCHES, AMP_DB, R6, record_path, fsha)

DRY = os.environ.get("EVAL6_DRY") == "1"
D = os.path.join(R6, "dry" if DRY else "eval")
E = {}
for part in ("interp", "extsev"):
    with np.load(os.path.join(D, f"eval_{part}.npz")) as z:
        E.update({k: z[k] for k in z.files if k != "seeds"})
        seeds = z["seeds"]
NS = len(seeds)
REFS = ("fixed", "imcmem", "imcmem_rand")
NAMES = dict(F0="F0", FR="FR", H0="H0", HR="HR", fixed="Fixed-step FxLMS", imcmem="IMC + memory (nominal fit)",
             imcmem_rand="IMC + memory (refit over delays)", passive="Passive mount")
ms = lambda d: d * 1000.0 / CFG.fs
db = lambda x: 10 * np.log10(x)
g = lambda cond, d, name, k: E[f"{cond}|d{d}|{name}|{k}"]
fmt = lambda r: "{:+.2f} [{:+.2f}, {:+.2f}]".format(*r[:3])
S, L = dict(seeds=[int(s) for s in seeds], dry_run=DRY, alpha=ALPHA, margin_db=MARGIN), []

# ---------------------------------------------------------------- completeness
for cond, K in (("interp", None), ("extrap", None), ("sev", None)):
    for d in EVAL_DELAYS:
        for a in ORDER:
            for k in ("P", "J", "Ju"):
                X = g(cond, d, a, k)
                assert X.shape[0] == NS and np.isfinite(X).all() and (X > 0).all(), (cond, d, a, k)
        for r in REFS:
            assert np.isfinite(g(cond, d, r, "P")).all() and np.isfinite(g(cond, d, r, "J")).all(), (cond, d, r)
NK = g("interp", 0, "F0", "P").shape[1]
L += [f"# Plan 6 analysis{' — DRY RUN on the scratch bank (never reported)' if DRY else ''}", "",
      f"{NS} seeds per arm, {NK} interpolation profiles; all primary observations present, finite and positive.", ""]

# ---------------------------------------------------------------- primary
THR = dict(superiority=[(2, 0.0)], noninferiority=[(2, MARGIN)], **{"two-sided": [(1, 0.0), (2, 0.0)], "interaction": [(1, 0.0), (2, 0.0)]})


def near(r, kind):
    return any(abs(r[j] - t) < 2 * r[2 + j] for j, t in THR[kind])     # r = (pt, lo, hi, se_lo, se_hi)


def verdict(r, kind, arms):
    if kind == "superiority":
        return f"{arms[0]} lower power at 2 ms (superiority shown)" if r[2] < 0 else "superiority not shown"
    if kind == "noninferiority":
        return f"non-inferior within {MARGIN:g} dB" if r[2] < MARGIN else "non-inferiority not shown"
    if kind == "two-sided":
        return (f"{arms[0]} lower power" if r[2] < 0 else f"{arms[0]} higher power" if r[1] > 0 else "no difference detected")
    return ("randomisation lowers power more with history" if r[2] < 0 else
            "randomisation lowers power more without history" if r[1] > 0 else "no interaction detected")


L += ["## Primary: uncapped pooled transmitted-force power, interpolation bank", "",
      f"D = 10 log10(M_A / M_B) [dB], negative favours A; {100 * (1 - ALPHA):.3f} % crossed bootstrap intervals "
      f"({NBOOT:,} resamples, seed {BOOT_SEED}); X = (HR vs H0) - (FR vs F0).", "",
      "| ID | contrast | delay | test | estimate [interval] | MC s.e. lo / hi | resamples | verdict |", "|---|---|---|---|---|---|---|---|"]
for hid, arms, coefs, d, kind in HYP:
    arrays = [g("interp", d, a, "P") for a in arms]
    r, nb = boot_contrast(arrays, coefs, alpha=ALPHA, n=NBOOT, seed=BOOT_SEED, batches=MC_BATCHES), NBOOT
    if near(r, kind):
        r, nb = boot_contrast(arrays, coefs, alpha=ALPHA, n=NBOOT_BIG, seed=BOOT_SEED, batches=MC_BATCHES), NBOOT_BIG
    v = "numerically unresolved" if near(r, kind) else verdict(r, kind, arms)
    S[hid] = dict(arms=arms, coefs=coefs, delay_samples=d, test=kind, result=r, resamples=nb, verdict=v)
    lab = f"{arms[0]} vs {arms[1]}" if len(arms) == 2 else "interaction"
    L.append(f"| {hid} | {lab} | {ms(d):.0f} ms | {kind} | {fmt(r)} | {r[3]:.3f} / {r[4]:.3f} | {nb:,} | {v} |")
for arch, a, b in (("feedforward (F)", "R2-F", "N0-F"), ("history (H)", "R2-H", "N0-H")):
    # decided on the interval endpoints (the verdict text "non-inferiority not shown" also starts with "non-inferior";
    # correction recorded in results_ext6/DEVIATIONS.md)
    ok = (S[a]["verdict"] != "numerically unresolved" and S[b]["verdict"] != "numerically unresolved"
          and S[a]["result"][2] < 0 and S[b]["result"][2] < MARGIN)
    S[f"criterion|{arch}"] = bool(ok)
    L.append(f"\nRelative robustness criterion, {arch}: {'MET' if ok else 'not met'} (requires {a} and {b}).")

# ---------------------------------------------------------------- per arm, every delay (descriptive)
L += ["", "## Per controller and delay, interpolation bank (descriptive)", ""]
ALLN = ORDER + REFS
for d in EVAL_DELAYS:
    for name in ALLN + ("passive",):
        P = g("interp", d, name, "P")
        row = dict(pooled_rms_N=float(np.sqrt(P.mean())), mean_ep_rms_N=float(np.sqrt(P).mean()),
                   J_db=float(db(g("interp", d, name, "J").mean())), Ju_db=float(db(g("interp", d, name, "Ju").mean())),
                   cap_pct=float(100 * g("interp", d, name, "cap_frac").mean()), mean_peak_N=float(g("interp", d, name, "peak").mean()),
                   max_peak_N=float(g("interp", d, name, "peak").max()))
        if name != "passive":
            row.update(effort_rms_N=float(np.sqrt(g("interp", d, name, "Pu").mean())), act_pct=float(100 * g("interp", d, name, "act_frac").mean()))
        S[f"arm|{name}|{d}"] = row
hdr = "| controller | " + " | ".join(f"{ms(d):g} ms" for d in EVAL_DELAYS) + " |"
for title, key, f in (("Pooled RMS transmitted force [N]", "pooled_rms_N", "{:.2f}"), ("Mean episode RMS [N]", "mean_ep_rms_N", "{:.2f}"),
                      ("Capped cost J [dB]", "J_db", "{:.2f}"), ("Uncapped cost [dB]", "Ju_db", "{:+.2f}"),
                      ("Scored blocks at the cap [%]", "cap_pct", "{:.1f}"), ("Mean episode peak [N]", "mean_peak_N", "{:.0f}"),
                      ("Maximum observed peak [N] (sample statistic)", "max_peak_N", "{:.0f}")):
    L += [f"**{title}**", "", hdr, "|---|" + "---|" * len(EVAL_DELAYS)]
    for name in ALLN + ("passive",):
        L.append(f"| {NAMES[name]} | " + " | ".join(f.format(S[f'arm|{name}|{d}'][key]) for d in EVAL_DELAYS) + " |")
    L.append("")
L += ["**Actuator effort (pooled RMS command) [N] / projection activity or FxLMS resets [% of blocks]**", "", hdr, "|---|" + "---|" * len(EVAL_DELAYS)]
for name in ALLN:
    L.append(f"| {NAMES[name]} | " + " | ".join(f"{S[f'arm|{name}|{d}']['effort_rms_N']:.0f} / {S[f'arm|{name}|{d}']['act_pct']:.1f}" for d in EVAL_DELAYS) + " |")

# ---------------------------------------------------------------- seeds: amplification, IQM, tails
L += ["", "## Training seeds (interpolation bank): power ratio to passive per seed [dB], amplification count, IQM", "",
      "| arm | delay | per-seed ratios (seed order) | above passive (> 0.01 dB) | IQM | worst two | episodes above passive [%] (95 %) |",
      "|---|---|---|---|---|---|---|"]
iqm = lambda x: float((0.5 * x[2] + x[3:7].sum() + 0.5 * x[7]) / 5)
for d in EVAL_DELAYS:
    Pp = g("interp", d, "passive", "P")[0]
    for name in ALLN:
        P = g("interp", d, name, "P")
        ratios = db(P.mean(1) / Pp.mean())
        ep = (db(P / Pp[None]) > AMP_DB).astype(float)
        epr = boot_contrast([ep], (1,), alpha=0.05, n=20_000, seed=61053, scale="linear")
        row = dict(ratios_db=ratios.tolist(), above=int((ratios > AMP_DB).sum()), n=len(ratios), episodes_above_pct=[100 * x for x in epr[:3]])
        if name in ORDER:
            x = np.sort(ratios)
            row.update(iqm_db=iqm(x) if len(x) == 10 else float("nan"), worst_two_db=x[-2:][::-1].tolist())
        S[f"seeds|{name}|{d}"] = row
        L.append(f"| {NAMES[name]} | {ms(d):g} ms | " + ", ".join(f"{v:+.1f}" for v in ratios) + f" | {row['above']}/{row['n']} | "
                 + (f"{row['iqm_db']:+.2f} | " + ", ".join(f"{v:+.1f}" for v in row['worst_two_db']) if name in ORDER else "— | —")
                 + f" | {epr[0] * 100:.1f} [{epr[1] * 100:.1f}, {epr[2] * 100:.1f}] |")

# ---------------------------------------------------------------- secondary seed-consistency: exact paired sign flips
L += ["", "## Secondary: exact paired sign flips on the mean per-seed log power ratio (a different estimand; conditional on the bank)", "",
      "| ID | mean c_s [dB] | p-value | reference threshold | crosses |", "|---|---|---|---|---|"]
SIGNS = np.array(list(itertools.product((1.0, -1.0), repeat=NS)))
for hid, arms, coefs, d, kind in HYP:
    lp = [db(g("interp", d, a, "P").mean(1)) for a in arms]
    c = sum(cf * x for cf, x in zip(coefs, lp))
    if kind == "noninferiority":
        c = c - MARGIN
    obs, flips = c.mean(), SIGNS @ c / NS
    if kind in ("superiority", "noninferiority"):
        p, thr = float((flips <= obs + 1e-12).mean()), 0.05 / 8 / 2
    else:
        p, thr = float((np.abs(flips) >= abs(obs) - 1e-12).mean()), 0.05 / 8
    S[f"signflip|{hid}"] = dict(mean_db=float(c.mean() + (MARGIN if kind == "noninferiority" else 0)), c_db=c.tolist(), p=p, threshold=thr)
    L.append(f"| {hid} | {S[f'signflip|{hid}']['mean_db']:+.2f} | {p:.4f} | {thr:.6f} | {'yes' if p <= thr else 'no'} |")

# ---------------------------------------------------------------- exploratory contrasts at every delay (95 %, unadjusted)
PAIRS = (("FR vs F0", ("FR", "F0")), ("HR vs H0", ("HR", "H0")), ("H0 vs F0", ("H0", "F0")), ("HR vs FR", ("HR", "FR")))
XA, XC = ("HR", "H0", "FR", "F0"), (1, -1, -1, 1)
for key, title in (("P", "uncapped power"), ("J", "capped cost (original score)"), ("Ju", "uncapped force-plus-effort cost")):
    L += ["", f"## Exploratory: {title} contrasts at every delay, interpolation bank (95 %, unadjusted)", "",
          "| delay | " + " | ".join(p for p, _ in PAIRS) + " | X |", "|---|---|---|---|---|---|"]
    for d in EVAL_DELAYS:
        row = {p: boot_contrast([g("interp", d, a, key) for a in arms], (1, -1), alpha=0.05, n=20_000, seed=61054) for p, arms in PAIRS}
        row["X"] = boot_contrast([g("interp", d, a, key) for a in XA], XC, alpha=0.05, n=20_000, seed=61054)
        S[f"expl|{key}|{d}"] = row
        L.append(f"| {ms(d):g} ms | " + " | ".join(fmt(row[p]) for p in row) + " |")

# ---------------------------------------------------------------- extrapolation bank
L += ["", "## Extrapolation bank (3000-4800 rpm): pooled RMS [N] and capped J [dB] per delay", "", hdr, "|---|" + "---|" * len(EVAL_DELAYS)]
for name in ALLN + ("passive",):
    S[f"extrap|{name}"] = {d: dict(pooled_rms_N=float(np.sqrt(g("extrap", d, name, "P").mean())), J_db=float(db(g("extrap", d, name, "J").mean())))
                           for d in EVAL_DELAYS}
    L.append(f"| {NAMES[name]} | " + " | ".join(f"{S[f'extrap|{name}'][d]['pooled_rms_N']:.2f} / {S[f'extrap|{name}'][d]['J_db']:.1f}" for d in EVAL_DELAYS) + " |")
L += ["", "| delay | " + " | ".join(p for p, _ in PAIRS) + " |", "|---|---|---|---|---|"]
for d in (0, D2):
    row = {p: boot_contrast([g("extrap", d, a, "P") for a in arms], (1, -1), alpha=0.05, n=20_000, seed=61055) for p, arms in PAIRS}
    S[f"extrap_contrast|{d}"] = row
    L.append(f"| {ms(d):g} ms (power) | " + " | ".join(fmt(row[p]) for p in row) + " |")

# ---------------------------------------------------------------- windows
L += ["", "## Windows (interpolation bank; severity 20 ms-ramp subset; start-up at 0 ms)", "",
      "Passive-relative residual [dB] (mean over episodes with the window) and pooled absolute RMS in the window [N].", "",
      "| controller | delay | steady dB / N | run-up dB / N | post-switch dB / N | severity 20 ms post-switch dB | start-up dB |",
      "|---|---|---|---|---|---|---|"]
tau = E["sev_tau"]; fast = np.isclose(tau, 0.02)
cnt = {w: int(np.isfinite(g("interp", 0, "F0", f"Pwin_{w}")[0]).sum()) for w in ("steady", "runup", "switch")}
S["window_profiles"] = dict(cnt, sev20=int(fast.sum()))
for name in ALLN:
    for d in (0, D2, 6):
        row = {}
        for w, k in (("steady", "steady_db"), ("runup", "runup_db"), ("switch", "switch_db")):
            row[w] = (float(np.nanmean(g("interp", d, name, k))), float(np.sqrt(np.nanmean(g("interp", d, name, f"Pwin_{w}")))))
        row["sev20"] = float(np.nanmean(g("sev", d, name, "switch_db")[:, fast]))
        row["startup"] = float(np.mean(g("interp", 0, name, "startup_db")))
        S[f"win|{name}|{d}"] = row
        L.append(f"| {NAMES[name]} | {ms(d):g} ms | " + " | ".join(f"{row[w][0]:.1f} / {row[w][1]:.2f}" for w in ("steady", "runup", "switch"))
                 + f" | {row['sev20']:.1f} | {row['startup']:.1f} |")
L.append(f"\nProfiles with each window (interpolation): {cnt}; severity 20 ms-ramp profiles: {int(fast.sum())}.")


def strat_boot(arrays, coefs, strata, n=20_000, seed=61056, alpha=0.05):
    """Mean-difference contrast (linear, dB residuals) with profiles resampled within strata and seed IDs shared."""
    rng = np.random.default_rng(seed)
    S_, K = arrays[0].shape
    groups = [np.flatnonzero(strata == u) for u in np.unique(strata)]
    v = np.empty(n)
    for b in range(n):
        idx = np.concatenate([rng.choice(gk, len(gk)) for gk in groups])
        si = rng.integers(0, S_, S_)
        v[b] = sum(cf * X[np.ix_(si, idx)].mean() for cf, X in zip(coefs, arrays))
    pt = sum(cf * X.mean() for cf, X in zip(coefs, arrays))
    lo, hi = np.percentile(v, (50 * alpha, 100 - 50 * alpha))
    return float(pt), float(lo), float(hi)


strata = np.round(E["sev_a1"][fast]).astype(int) * 1000 + np.round(1000 * tau[fast]).astype(int)
L += ["", "Severity 20 ms-ramp subset, post-switch residual contrast of means [dB] (strata resampled within, 95 %):", ""]
for d in (0, D2):
    for p, (a, b) in PAIRS[:2]:
        r = strat_boot([g("sev", d, a, "switch_db")[:, fast], g("sev", d, b, "switch_db")[:, fast]], (1, -1), strata, n=5_000)
        S[f"sev20|{p}|{d}"] = r
        L.append(f"- {p} at {ms(d):g} ms: {fmt(r)}")

# ---------------------------------------------------------------- delay step within an episode
L += ["", "## Exploratory: delay step within an episode (interpolation bank; 95 %, unadjusted)", "",
      "Excess = 10 log10(mean after the step / mean of the same episodes held at the post-step delay), for capped cost J "
      "and uncapped power P. Neither measures recovery time or shows online delay identification.", "",
      "| arm | 0→2 ms J: 0.5 s / 1 s | 0→2 ms P: 0.5 s / 1 s | 2→0 ms J: 0.5 s / 1 s | 2→0 ms P: 0.5 s / 1 s |", "|---|---|---|---|---|"]
st = lambda a, dd, tag, q, w: E[f"step|{a}|{dd}|{tag}|{q}|w{w}"]
for a in ORDER:
    row = {f"{dd}|{q}|w{w}": boot_contrast([st(a, dd, "step", q, w), st(a, dd, "const", q, w)], (1, -1), alpha=0.05, n=20_000, seed=61057)
           for dd in (f"0to{D2}", f"{D2}to0") for q in ("J", "P") for w in WINDOWS}
    S[f"step|{a}"] = row
    L.append(f"| {a} | " + " | ".join(" / ".join(fmt(row[f'{dd}|{q}|w{w}']) for w in WINDOWS) for dd in (f"0to{D2}", f"{D2}to0") for q in ("J", "P")) + " |")
for a, b in (("HR", "FR"), ("H0", "F0")):
    row = {f"{dd}|{q}|w{w}": boot_contrast([st(a, dd, "step", q, w), st(a, dd, "const", q, w), st(b, dd, "step", q, w), st(b, dd, "const", q, w)],
                                           (1, -1, -1, 1), alpha=0.05, n=20_000, seed=61058)
           for dd in (f"0to{D2}", f"{D2}to0") for q in ("J", "P") for w in WINDOWS}
    S[f"step_diff|{a}-{b}"] = row
    L.append(f"| excess {a} − {b} | " + " | ".join(" / ".join(fmt(row[f'{dd}|{q}|w{w}']) for w in WINDOWS) for dd in (f"0to{D2}", f"{D2}to0") for q in ("J", "P")) + " |")

# ---------------------------------------------------------------- training records
if not DRY:
    L += ["", "## Training (two jobs on a two-core machine)", "", "| arm | minutes per run (mean, range) | interactions | attempts | mean training reward, last rollout |", "|---|---|---|---|---|"]
    for a in ORDER:
        R = [json.load(open(record_path(a, s))) for s in SEEDS]
        S[f"train|{a}"] = dict(minutes=[r["seconds"] / 60 for r in R], steps=[r["steps"] for r in R], attempts=[r["attempt"] for r in R],
                               last_reward=[r["train_reward_per_rollout"][-1] for r in R], delay_counts=[r["delay_counts"] for r in R])
        m = np.array(S[f"train|{a}"]["minutes"])
        L.append(f"| {a} | {m.mean():.1f} ({m.min():.1f}–{m.max():.1f}) | {sorted(set(S[f'train|{a}']['steps']))} | "
                 f"{sorted(set(S[f'train|{a}']['attempts']))} | {np.mean(S[f'train|{a}']['last_reward']):.4f} |")
    S["eval_npz_sha256"] = {p: fsha(os.path.join(D, f"eval_{p}.npz")) for p in ("interp", "extsev")}

json.dump(S, open(os.path.join(D, "summary.json"), "w"), indent=1)
open(os.path.join(D, "summary.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
