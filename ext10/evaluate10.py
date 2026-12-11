"""Extension D evaluation (ext10/PLAN_DELAYCHANGE.md, Section 4), run once on the fresh bank.

Both configurations (FR: the ten frozen Plan 6 policies; FRS: the ten FR-switch policies) run on the same 64 new
interpolation profiles, the same sensor noise and the same per-profile change blocks, under four conditions:
constant 0 ms, constant 2 ms, 0 -> 2 ms and 2 -> 0 ms. Every run starts from zero coefficients with the policy's own
law during the unscored start-up and is scored on the same blocks. Stored per episode (float64): window powers,
full-episode power, capped and uncapped cost and peaks, with the matched passive references; and the time-aligned
block powers (float32) for the curves.
  python3 ext10/evaluate10.py           # study: checks DESIGN.json and MANIFEST.json, evaluates the fresh bank once
  EVAL10_DRY=1 python3 ext10/evaluate10.py --pol-dir <dir> --dev-seeds 992402   # scratch bank, never reported"""
import argparse, json, os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import CFG                                             # noqa: E402
from harmonic.ppo import PolicyN                                   # noqa: E402
from ext5.env import RandDelaySim, SeedHistPolicies, make_profiles  # noqa: E402
from ext10.config10 import (SEEDS, TAU_E, D_MAX, K_CHANGE, CONDITIONS, POST, POST_LONG, PRE, CURVE, N_PROFILES,  # noqa: E402
                            BANK, SCRATCH, ARMS, R10, policy_path, fsha)
from ext10.env10 import rollout_sched, window                     # noqa: E402

DRY = os.environ.get("EVAL10_DRY") == "1"


def change_blocks(seed, K):
    """One change block per profile, 150..250 (3.00-5.00 s after episode start), held fixed across configurations,
    training seeds and both directions."""
    return np.random.default_rng(seed).integers(K_CHANGE[0], K_CHANGE[1] + 1, size=K)


def run_condition(prof, noise, kc, pols, d0, d1):
    K, n = prof["K"], len(pols)
    sim = RandDelaySim(CFG, prof, np.full(n * K, D_MAX), rep=n, noise_seed=noise, tau_e=TAU_E, ff=False)
    out = rollout_sched(sim, SeedHistPolicies(CFG, pols, K, ()), d0, d1, np.tile(kc, n))
    return sim, out


def summarise(sim, out, n, K, kc):
    """Per-episode arrays (n, K) and the matched passive references (K,)."""
    pre, nsc = CFG.pre, CFG.nb - CFG.pre
    kcB = np.tile(kc, n)
    cols = np.arange(n * K)
    pick = lambda X, start, length: X[window(kcB, pre, start, length, nsc), cols[None, :]]
    Pe, Pu, cost, peak = out["Pe"], out["Pu"], out["cost"], out["peak"]
    Pbar = sim.Pbar[sim.idx]
    r = dict(P_full=Pe.mean(0), J=cost.mean(0), Ju=((Pe + CFG.lam * Pu) / Pbar).mean(0),
             P_post=pick(Pe, 0, POST).mean(0), P_post50=pick(Pe, 0, POST_LONG).mean(0), P_pre=pick(Pe, -PRE, PRE).mean(0),
             J_post=pick(cost, 0, POST).mean(0), peak_post50=pick(peak, 0, POST_LONG).max(0), peak_full=peak.max(0),
             proj_full=out["wd"].mean(0))
    r = {k: v.reshape(n, K) for k, v in r.items()}
    r["curve"] = pick(Pe, CURVE[0], CURVE[1] - CURVE[0]).astype(np.float32).reshape(-1, n, K)
    Pd, Dpk = sim.Pd[pre:, :K], sim.Dpk[pre:, :K]                        # passive: the same for every copy
    pk = lambda X, start, length: X[window(kc, pre, start, length, nsc), np.arange(K)[None, :]]
    ref = dict(P_full=Pd.mean(0), P_post=pk(Pd, 0, POST).mean(0), P_post50=pk(Pd, 0, POST_LONG).mean(0),
               P_pre=pk(Pd, -PRE, PRE).mean(0), peak_post50=pk(Dpk, 0, POST_LONG).max(0), peak_full=Dpk.max(0),
               curve=pk(Pd, CURVE[0], CURVE[1] - CURVE[0]).astype(np.float32))
    return r, ref


def evaluate(prof, noise, kc, arms_pols):
    E = {}
    K = prof["K"]
    for arm, pols in arms_pols.items():
        for cond, (d0, d1) in CONDITIONS.items():
            t0 = time.time()
            sim, out = run_condition(prof, noise, kc, pols, d0, d1)
            r, ref = summarise(sim, out, len(pols), K, kc)
            for q, v in r.items():
                E[f"{arm}|{cond}|{q}"] = v
            for q, v in ref.items():                                     # identical for every arm and condition
                assert f"passive|{q}" not in E or np.array_equal(E[f"passive|{q}"], v), "passive reference differs"
                E[f"passive|{q}"] = v
            print(f"{arm} {cond}: {time.time() - t0:.0f} s", flush=True)
    return E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pol-dir", default=None)
    ap.add_argument("--dev-seeds", default=None)
    args = ap.parse_args()
    if DRY:
        bank, K, out_dir = SCRATCH, 8, os.path.join(R10, "dry")
        seeds = [int(s) for s in args.dev_seeds.split(",")]
        info = dict(dry_run=True)
    else:
        from ext10.freeze10 import check_design, check_manifest
        assert args.pol_dir is None and args.dev_seeds is None, "the study evaluates the manifest's policies"
        D = check_design()
        M = check_manifest()
        bank, K, out_dir, seeds = BANK, N_PROFILES, os.path.join(R10, "eval"), list(SEEDS)
        info = dict(dry_run=False, design_sha256=fsha(os.path.join(R10, "DESIGN.json")),
                    manifest_sha256=fsha(os.path.join(R10, "MANIFEST.json")), plan_sha256=D["plan_sha256"])
    os.makedirs(out_dir, exist_ok=True)
    fout = os.path.join(out_dir, "eval.npz")
    assert DRY or not os.path.exists(fout) or os.environ.get("EVAL10_RERUN") == "1", \
        "the fresh bank has already been evaluated (EVAL10_RERUN=1 only to reproduce)"
    t0 = time.time()
    prof = make_profiles(CFG, K, "test_interp", bank["interp"])
    kc = change_blocks(bank["change"], K)
    pols = {"FR": [PolicyN.load(policy_path("FR", s)) for s in (seeds if not DRY else SEEDS[:len(seeds)])],
            "FRS": [PolicyN.load(policy_path("FRS", s, args.pol_dir)) for s in seeds]}
    E = evaluate(prof, bank["noise"], kc, pols)
    E["kc"], E["seeds"] = kc, np.array(seeds)
    for q in ("rpm0", "rate"):
        if q in prof["meta"]:
            E[f"meta_{q}"] = np.asarray(prof["meta"][q])
    np.savez_compressed(fout, **E)
    json.dump(dict(info, bank=bank, profiles=K, seeds=seeds, conditions={c: list(v) for c, v in CONDITIONS.items()},
                   change_blocks=kc.tolist(), minutes=(time.time() - t0) / 60, npz_sha256=fsha(fout)),
              open(os.path.join(out_dir, "eval.json"), "w"), indent=1)
    print(f"evaluation written to {fout} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
