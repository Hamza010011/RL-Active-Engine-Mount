"""Plan 6 evaluation on the reserved bank (ANALYSIS_PLAN_6.md, sections 5, 7, 8; procedure step 5), run once.

Every controller (the 40 final PPO policies, passive, fixed-step FxLMS, nominal IMC + memory and the delay-refitted
IMC + memory) runs on the same profiles and sensor-noise realisations at extra delays 0, 0.5, 1, 1.5, 2, 2.5, 3 and
4 ms. Per episode it stores capped cost J, the uncapped force-plus-effort cost Ju, the mean squared true transmitted
force P (primary endpoint input), the passive power, effort, share of blocks at the cap, peaks, projection activity
(watchdog resets for FxLMS) and the window metrics; on the interpolation bank also the raw per-block powers and flags
needed to recompute capped and uncapped outcomes. Parts (run in parallel, one per core):
  interp  - interpolation bank, all delays, raw blocks, start-up, and the within-episode delay steps
  extsev  - extrapolation and severity banks, all delays
Preconditions (asserted, study mode): the frozen plan and design manifest match the code; MANIFEST_6.json lists all
40 final policies, their 40 training records and the reference files with matching hashes; every original project
file is unchanged; the part has not been evaluated before (EVAL6_RERUN=1 only to reproduce).
EVAL6_DRY=1 evaluates development policies (--pol-dir) on a small scratch bank (seeds 99060x), never reported.
  python3 ext6/evaluate.py --part interp     python3 ext6/evaluate.py --part extsev"""
import argparse, json, os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import CFG, N_TEST, N_SEV, make_profiles, Fixed                # noqa: E402
from mount.sim import metrics, rollout                             # noqa: E402
from harmonic.direct import IMCMemory, rollout_direct, startup_db  # noqa: E402
from harmonic.policy import make_sim, warm_law                     # noqa: E402
from harmonic.ppo import PolicyN                                   # noqa: E402
from harmonic.fresh3 import StartSim                               # noqa: E402
from ext5.env import RandDelaySim, SeedHistPolicies, LAGSETS       # noqa: E402
from ext6.config6 import (ARMS, ORDER, SEEDS, TAU_E, BANK, SCRATCH, EVAL_DELAYS, D2, K_SW, WINDOWS, R6, PLAN, DESIGN,  # noqa: E402
                          MANIFEST, REF_FILES, code_hash, fsha, policy_path, record_path)

DRY = os.environ.get("EVAL6_DRY") == "1"
REFS = ("fixed", "imcmem", "imcmem_rand")


def check_preconditions(pol_dir):
    """Study mode: verify the frozen plan, both manifests, the policies and the unchanged original files."""
    D = json.load(open(DESIGN))
    assert fsha(PLAN) == D["plan_sha256"], "ANALYSIS_PLAN_6.md differs from the frozen plan"
    assert code_hash() == D["code_sha256"], "the code differs from the frozen code"
    M = json.load(open(MANIFEST))
    assert M["plan_sha256"] == D["plan_sha256"] and M["design_sha256"] == fsha(DESIGN), "MANIFEST_6.json refers to another design"
    files = [policy_path(a, s, pol_dir) for a in ORDER for s in SEEDS] + [record_path(a, s, pol_dir) for a in ORDER for s in SEEDS] + REF_FILES
    assert len(M["files"]) == 83 and [os.path.relpath(f, ROOT) for f in files] == list(M["files"]), "manifest file list"
    assert all(fsha(f) == M["files"][os.path.relpath(f, ROOT)] for f in files), "a frozen artefact differs from MANIFEST_6.json"
    for a in ORDER:                                                    # configuration equality within architecture
        R = [json.load(open(record_path(a, s, pol_dir))) for s in SEEDS]
        assert all(r["steps"] >= 3_000_000 and r["finite"] and r["checkpoint"] == "final" and r["hp"] == R[0]["hp"]
                   and r["lags"] == ARMS[a]["lags"] and r["delay"] == ARMS[a]["delay"] and r["plan_sha256"] == D["plan_sha256"]
                   for r in R), a
    bad = []
    for line in open(os.path.join(R6, "original_sha256.txt")):
        h, f = line.rstrip("\n").split("  ", 1)
        if not os.path.exists(os.path.join(ROOT, f)) or fsha(os.path.join(ROOT, f)) != h:
            bad.append(f)
    assert not bad, f"original project files changed: {bad[:5]}"
    return D, M


def load_arm(arm, pol_dir, seeds):
    return [PolicyN.load(policy_path(arm, s, pol_dir)) for s in seeds]


def episode_metrics(s, out, n, K, fxlms=False, raw_blocks=False, windows_abs=False):
    """Per-episode arrays (n, K). The uncapped cost removes only the cap (same normaliser, effort, reset penalty)."""
    i, pre = s.idx, CFG.pre
    Pd, Pbar = s.Pd[pre:, i], s.Pbar[i]
    raw = (out["Pe"] + CFG.lam * out["Pu"]) / Pbar
    pen = CFG.c_wd * out["wd"] if fxlms else 0.0
    J = (np.minimum(raw, CFG.cost_clip) + pen).mean(0)
    assert np.allclose(J, out["cost"].mean(0), rtol=1e-12, atol=1e-12), "cost recomputation"
    m = metrics(s, out)
    r = dict(J=J, Ju=(raw + pen).mean(0), P=out["Pe"].mean(0), Ppass=Pd.mean(0), Pu=out["Pu"].mean(0),
             cap_frac=(raw >= CFG.cost_clip).mean(0), peak=out["peak"].max(0), peak_pass=s.Dpk[pre:, i].max(0),
             act=out["wd"].sum(0), act_frac=out["wd"].mean(0), steady_db=m["steady_db"], runup_db=m["runup_db"],
             switch_db=m["switch_db"], effort_N=m["effort_N"])
    if windows_abs:                                                    # absolute window powers (NaN if the window is empty)
        for w, key in (("steady", "steady"), ("runup", "ramp"), ("switch", "post")):
            mk = s.prof[key][pre:, i]
            cnt = mk.sum(0)
            r[f"Pwin_{w}"] = np.where(cnt > 0, (out["Pe"] * mk).sum(0) / np.maximum(cnt, 1), np.nan)
            r[f"Pwin_pass_{w}"] = np.where(cnt > 0, (Pd * mk).sum(0) / np.maximum(cnt, 1), np.nan)
    r = {k: v.reshape(n, K) for k, v in r.items()}
    if raw_blocks:
        for q in ("Pe", "Pu", "wd"):
            r[f"blk_{q}"] = out[q].astype(np.float32).reshape(-1, n, K)
    return r


def passive_metrics(s, K):
    i, pre = s.idx[:K], CFG.pre
    rel = s.Pd[pre:, i] / s.Pbar[i]
    return dict(J=np.minimum(rel, CFG.cost_clip).mean(0)[None], Ju=rel.mean(0)[None], P=s.Pd[pre:, i].mean(0)[None],
                cap_frac=(rel >= CFG.cost_clip).mean(0)[None], peak=s.Dpk[pre:, i].max(0)[None])


def evaluate_bank(prof, noise, delay, pol_dir, seeds, raw=False, startup=False):
    K, R = prof["K"], {}
    base = json.load(open(REF_FILES[0]))
    fm, fr = (json.load(open(f)) for f in REF_FILES[1:])
    s = StartSim(CFG, prof, delay=delay, rep=1, noise_seed=noise)
    out = rollout(s, Fixed(base["fixed"]["mu_J"]))
    out["startup_Pe"] = np.array(s.startup)
    R["fixed"] = episode_metrics(s, out, 1, K, fxlms=True, raw_blocks=raw, windows_abs=raw)
    if startup:
        R["fixed"]["startup_db"] = startup_db(s, out).reshape(1, K)
    R["passive"] = passive_metrics(s, K)
    for name, p in (("imcmem", fm), ("imcmem_rand", fr)):
        s = make_sim("residual", CFG, prof, rep=1, noise_seed=noise, tau_e=TAU_E, delay=delay)
        out = rollout_direct(s, IMCMemory(p["alpha"], CFG.lam, p["p"]), warm=warm_law("residual", CFG))
        R[name] = episode_metrics(s, out, 1, K, raw_blocks=raw, windows_abs=raw)
        if startup:
            R[name]["startup_db"] = startup_db(s, out).reshape(1, K)
    for arm in ORDER:                                                  # own start-up from zero coefficients
        pols = load_arm(arm, pol_dir, seeds)
        n = len(pols)
        s = make_sim("modelfree", CFG, prof, rep=n, noise_seed=noise, tau_e=TAU_E, delay=delay)
        out = rollout_direct(s, SeedHistPolicies(CFG, pols, K, LAGSETS[ARMS[arm]["lags"]]), warm=warm_law("modelfree", CFG))
        R[arm] = episode_metrics(s, out, n, K, raw_blocks=raw, windows_abs=raw)
        if startup:
            R[arm]["startup_db"] = startup_db(s, out).reshape(n, K)
    return R


def rollout_switch(sim, ctrl, k_sw, d1):
    """Own start-up; every environment's delay set to d1 before scored block k_sw (None: never). Cost and power."""
    m, n = sim.reset(ctrl), sim.cfg.nb - sim.cfg.pre
    cost, Pe = np.empty((n, sim.B)), np.empty((n, sim.B))
    for k in range(n):
        if k == k_sw:
            sim.set_delays(np.full(sim.B, d1))
        m, cost[k], info = sim.step_ctrl(ctrl, m)
        Pe[k] = info["Pe"]
    return cost, Pe


def delay_step(prof, noise, pol_dir, seeds):
    """0 -> 2 ms and 2 -> 0 ms at scored block K_SW, against the same episodes held at the post-step delay."""
    K, R = prof["K"], {}
    for arm in ORDER:
        pols = load_arm(arm, pol_dir, seeds)
        n = len(pols)
        for d0, d1 in ((0, D2), (D2, 0)):
            for tag, start, k_sw in (("step", d0, K_SW), ("const", d1, None)):
                s = RandDelaySim(CFG, prof, np.full(n * K, D2), rep=n, noise_seed=noise, tau_e=TAU_E, ff=False)
                s.set_delays(np.full(s.B, start))
                c, P = rollout_switch(s, SeedHistPolicies(CFG, pols, K, LAGSETS[ARMS[arm]["lags"]]), k_sw, d1)
                for q, X in (("J", c), ("P", P)):
                    R[f"{arm}|{d0}to{d1}|{tag}|{q}|before"] = X[K_SW - 25:K_SW].mean(0).reshape(n, K)
                    for w in WINDOWS:
                        R[f"{arm}|{d0}to{d1}|{tag}|{q}|w{w}"] = X[K_SW:K_SW + w].mean(0).reshape(n, K)
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("interp", "extsev"), required=True)
    ap.add_argument("--pol-dir", default=None)
    args = ap.parse_args()
    pol_dir = args.pol_dir or os.path.join(R6, "train")
    if DRY:
        seeds_cfg, nt, nsv, seeds = SCRATCH, 8, 16, sorted(int(f.split("_")[1]) for f in os.listdir(os.path.join(pol_dir, "policies")) if f.startswith("F0_"))
        out_dir = os.path.join(R6, "dry")
        info = dict(dry_run=True)
    else:
        assert args.pol_dir is None, "the study evaluates the manifest's policies"
        D, M = check_preconditions(pol_dir)
        seeds_cfg, nt, nsv, seeds = BANK, N_TEST, N_SEV, list(SEEDS)
        out_dir = os.path.join(R6, "eval")
        info = dict(dry_run=False, plan_sha256=D["plan_sha256"], code_sha256=D["code_sha256"], manifest_sha256=fsha(MANIFEST))
    os.makedirs(out_dir, exist_ok=True)
    fout = os.path.join(out_dir, f"eval_{args.part}.npz")
    assert DRY or not os.path.exists(fout) or os.environ.get("EVAL6_RERUN") == "1", \
        "this part of the reserved bank has already been evaluated (EVAL6_RERUN=1 only to reproduce)"
    noise = seeds_cfg["noise"]
    if args.part == "interp":
        sets = dict(interp=make_profiles(CFG, nt, "test_interp", seeds_cfg["interp"]))
    else:
        sets = dict(extrap=make_profiles(CFG, nt, "test_extrap", seeds_cfg["extrap"]),
                    sev=make_profiles(CFG, nsv, "test_sev", seeds_cfg["sev"]))
    E, t0 = {}, time.time()
    for cond, prof in sets.items():
        for d in EVAL_DELAYS:
            for name, met in evaluate_bank(prof, noise, d, pol_dir, seeds, raw=(cond == "interp"),
                                           startup=(cond == "interp" and d == 0)).items():
                for k, v in met.items():
                    E[f"{cond}|d{d}|{name}|{k}"] = v
            print(f"evaluated {cond} {d * 1000 / CFG.fs:.1f} ms ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if cond == "sev":
            E["sev_tau"], E["sev_a1"] = prof["meta"]["tau"], prof["meta"]["a1_2"]
        if cond == "interp":
            for k in ("rpm0", "rate"):
                if k in prof["meta"]:
                    E[f"interp_meta_{k}"] = np.asarray(prof["meta"][k])
    if args.part == "interp":
        for k, v in delay_step(sets["interp"], noise, pol_dir, seeds).items():
            E[f"step|{k}"] = v
        print(f"evaluated delay steps ({(time.time() - t0) / 60:.1f} min)", flush=True)
    E["seeds"] = np.array(seeds)
    np.savez_compressed(fout, **E)
    json.dump(dict(info, part=args.part, bank=seeds_cfg, profiles=dict(interp=nt, extrap=nt, sev=nsv), seeds=seeds,
                   delays_samples=list(EVAL_DELAYS), minutes=(time.time() - t0) / 60, npz_sha256=fsha(fout)),
              open(os.path.join(out_dir, f"eval_{args.part}.json"), "w"), indent=1)
    print("written", fout, flush=True)


if __name__ == "__main__":
    main()
