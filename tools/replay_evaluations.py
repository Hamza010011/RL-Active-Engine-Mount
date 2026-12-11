"""Rerun the evaluations of Stages 1-5 and of the extensions from the stored trained controllers, and compare the
result, array by array, with the stored evaluation files.

Each evaluation script refuses to evaluate its test bank a second time. This tool runs the same evaluation code (the
functions of each stage's or extension's evaluation script) on the same test banks (same seeds) with the stored
controllers, writes the arrays to a separate folder and compares them with the stored ones. Nothing stored is changed.

Needs the data archives (tools/assemble_data.py). Run from the package root:

  python tools/replay_evaluations.py stage1a        # Stage 1, first fresh bank     vs results/fresh/eval.npz
  python tools/replay_evaluations.py stage1b        # Stage 1, second fresh bank    vs results/fresh2/eval.npz
  python tools/replay_evaluations.py stage2         # Stage 2                       vs results_ext/fresh3/eval.npz
  python tools/replay_evaluations.py stage3         # Stage 3                       vs results_sac/fresh4/eval.npz
  python tools/replay_evaluations.py stage4         # Stage 4                       vs results_ext5/fresh5/eval.npz
  python tools/replay_evaluations.py stage5-interp  # Stage 5, interpolation        vs results_ext6/eval/eval_interp.npz
  python tools/replay_evaluations.py stage5-extsev  # Stage 5, extrapolation, sev.  vs results_ext6/eval/eval_extsev.npz
  python tools/replay_evaluations.py reinforce      # Extension R                   vs results_ext7/eval/eval_interp_re.npz
  python tools/replay_evaluations.py curves         # Extension L                   vs results_ext8/eval/eval_curves.npz
  python tools/replay_evaluations.py startup        # start-up check                vs results_ext9/eval.npz
  python tools/replay_evaluations.py delay-change   # Extension D                   vs results_ext10/eval/eval.npz
  python tools/replay_evaluations.py all            # all of the above, in order

Options: --out DIR (default replay_out/; one sub-folder per evaluation). Exit status 0 if every replayed array is
identical to the stored one."""
import argparse, glob, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "scripts"), ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)
for var in ("MOUNT_RES", "MOUNT_QUICK", "MOUNT_PLANT", "EVAL6_DRY", "EVAL10_DRY", "FRESH2_DRYRUN", "FRESH3_DRYRUN",
            "FRESH4_DRYRUN", "FRESH5_DRYRUN"):
    os.environ.pop(var, None)                            # the study configuration, never a smoke or dry run


def compare(stored, replayed):
    A, B = np.load(stored, allow_pickle=False), np.load(replayed, allow_pickle=False)
    keys = sorted(set(A.files) | set(B.files))
    bad = [k for k in keys if k not in A.files or k not in B.files or A[k].dtype != B[k].dtype or A[k].shape != B[k].shape
           or not np.array_equal(A[k], B[k], equal_nan=A[k].dtype.kind in "fc")]
    print(f"{len(keys) - len(bad)} of {len(keys)} arrays identical to {os.path.relpath(stored, ROOT)}"
          + (f"; differ: {bad[:5]}" if bad else ""), flush=True)
    return not bad


def save(out, name, E):
    np.savez_compressed(os.path.join(out, name), **E)


# ------------------------------------------------------------------ Stage 1 (supervising FxLMS)
def _stage1(seed, ctrls_of, out):
    from common import CFG, N_TEST, N_SEV, make_profiles
    from mount.sim import Sim, metrics, rollout
    sets = dict(interp=make_profiles(CFG, N_TEST, "test_interp", seed), extrap=make_profiles(CFG, N_TEST, "test_extrap", seed + 1),
                sev=make_profiles(CFG, N_SEV, "test_sev", seed + 2))
    E = {}
    for cond, prof in sets.items():
        K = prof["K"]
        for name, (ctrl, n, kw) in ctrls_of(K).items():
            sim = Sim(CFG, prof, rep=n, noise_seed=seed, **kw)
            for k, v in metrics(sim, rollout(sim, ctrl)).items():
                E[f"{cond}|{name}|{k}"] = v.reshape(n, K)
        print("evaluated", cond, flush=True)
    save(out, "eval.npz", E)


def stage1a(out):
    from common import CFG, RES, ALGOS, load_json, Fixed, Schedule, Policies
    from mount.rl import Pol
    base = load_json("baselines.json")
    pols = {n: [Pol.load(p) for p in sorted(glob.glob(os.path.join(RES, "policies", f"{n}_[0-9].npz")))] for n in ALGOS}
    assert all(len(p) == 10 for p in pols.values()), "ten policies per algorithm"

    def ctrls(K):
        c = dict(fixed_J=(Fixed(base["fixed"]["mu_J"]), 1, {}),
                 huang=(Fixed(CFG.mu_pre), 1, dict(vss=(base["huang"]["xi"], base["huang"]["eta"], base["huang"]["cap"]))),
                 ets=(Schedule(np.repeat(np.array(base["ets"]["params"]), K, 0)), len(base["ets"]["params"]), {}))
        c.update({n: (Policies(p), len(p), {}) for n, p in pols.items()})
        return c
    _stage1(40_001, ctrls, out)
    return os.path.join(RES, "fresh", "eval.npz")


def stage1b(out):
    from common import RES, SEEDS, load_json, Fixed, Schedule, Policies
    from mount.rl import Pol
    from mount.sim import Residual
    base = load_json("baselines.json")
    ets = np.array(base["ets"]["params"])[:len(SEEDS)]
    ets_h = np.array([load_json(os.path.join("arms", f"ets_hist_{s}.json"))["params"] for s in SEEDS])
    P = {n: [Pol.load(p) for p in sorted(glob.glob(os.path.join(RES, "policies", f"{n}_[0-9].npz")))]
         for n in ("ppo", "ppo_hist", "ppo_res", "ppo_matched")}
    assert all(len(v) == len(SEEDS) for v in P.values()) and len(ets_h) == len(SEEDS)

    def ctrls(K):
        return dict(fixed_J=(Fixed(base["fixed"]["mu_J"]), 1, {}),
                    ets=(Schedule(np.repeat(ets, K, 0)), len(ets), {}),
                    ets_hist=(Schedule(np.repeat(ets_h, K, 0)), len(ets_h), dict(hist=True)),
                    ppo=(Policies(P["ppo"]), len(SEEDS), {}),
                    ppo_hist=(Policies(P["ppo_hist"]), len(SEEDS), dict(hist=True)),
                    ppo_res=(Residual(P["ppo_res"], ets), len(SEEDS), {}),
                    ppo_matched=(Policies(P["ppo_matched"]), len(SEEDS), {}))
    _stage1(50_001, ctrls, out)
    return os.path.join(RES, "fresh2", "eval.npz")


# ------------------------------------------------------------------ Stages 2 and 3 (direct control)
def _stage23(mod, n_files, seed, delay_keys, out):
    files = mod.artefacts()
    assert len(files) == n_files and all(os.path.exists(f) for f in files), "stored controllers missing"
    CFG = mod.CFG
    sets = dict(interp=mod.make_profiles(CFG, mod.N_TEST, "test_interp", seed),
                extrap=mod.make_profiles(CFG, mod.N_TEST, "test_extrap", seed + 1),
                sev=mod.make_profiles(CFG, mod.N_SEV, "test_sev", seed + 2))
    E = {}
    for cond, prof in sets.items():
        for name, met in mod.evaluate(prof, seed, startup=(cond == "interp")).items():
            for k, v in met.items():
                E[f"{cond}|{name}|{k}"] = v
        print("evaluated", cond, flush=True)
    for d in mod.DELAYS_MS:
        for name, met in mod.evaluate(sets["interp"], seed, delay=int(round(d * 1e-3 * CFG.fs))).items():
            for k in delay_keys:
                E[f"interp_delay{d}ms|{name}|{k}"] = met[k]
        print("evaluated delay", d, "ms", flush=True)
    E["sev_tau"] = sets["sev"]["meta"]["tau"]
    save(out, "eval.npz", E)
    return os.path.join(mod.OUT, "eval.npz")


def stage2(out):
    import harmonic.fresh3 as F
    return _stage23(F, 2 + 10 + 10 * len(F.ARMS), F.FRESH3_SEED, ("J", "switch_db", "steady_db", "wd"), out)


def stage3(out):
    import harmonic.fresh4 as F
    return _stage23(F, 2 + 10 + 10 + 6 * 10, F.FRESH4_SEED, ("J", "switch_db", "steady_db", "rms_N", "rms_passive_N", "wd"), out)


# ------------------------------------------------------------------ Stage 4 (separately tuned designs)
def stage4(out):
    import ext5.fresh5 as F
    files = F.artefacts()
    assert len(files) == 105 and all(os.path.exists(f) for f in files), "stored controllers missing"
    seed, CFG = F.FRESH5_SEED, F.CFG
    sets = dict(interp=F.make_profiles(CFG, F.N_TEST, "test_interp", seed), extrap=F.make_profiles(CFG, F.N_TEST, "test_extrap", seed + 1),
                sev=F.make_profiles(CFG, F.N_SEV, "test_sev", seed + 2))
    E = {}
    for cond, prof in sets.items():
        for d in F.ALL_D:
            for name, met in F.evaluate(prof, seed, d, startup=(cond == "interp" and d == 0), bands=(cond == "interp")).items():
                for k, v in met.items():
                    E[f"{cond}|d{d}|{name}|{k}"] = v
            print("evaluated", cond, f"{F.ms(d):.1f} ms", flush=True)
    for k, v in F.delay_step(sets["interp"], seed).items():
        E[f"step|{k}"] = v
    print("evaluated delay step", flush=True)
    E["sev_tau"] = sets["sev"]["meta"]["tau"]
    save(out, "eval.npz", E)
    return os.path.join(F.OUT, "eval.npz")


# ------------------------------------------------------------------ Stage 5 (controlled 2 x 2)
def stage5(part, out):
    import ext6.evaluate as F
    pol_dir = os.path.join(F.R6, "train")
    assert all(os.path.exists(F.policy_path(a, s, pol_dir)) for a in F.ORDER for s in F.SEEDS), "stored policies missing"
    nt, nsv, seeds, CFG, bank = F.N_TEST, F.N_SEV, list(F.SEEDS), F.CFG, F.BANK
    noise = bank["noise"]
    if part == "interp":
        sets = dict(interp=F.make_profiles(CFG, nt, "test_interp", bank["interp"]))
    else:
        sets = dict(extrap=F.make_profiles(CFG, nt, "test_extrap", bank["extrap"]),
                    sev=F.make_profiles(CFG, nsv, "test_sev", bank["sev"]))
    E = {}
    for cond, prof in sets.items():
        for d in F.EVAL_DELAYS:
            for name, met in F.evaluate_bank(prof, noise, d, pol_dir, seeds, raw=(cond == "interp"),
                                             startup=(cond == "interp" and d == 0)).items():
                for k, v in met.items():
                    E[f"{cond}|d{d}|{name}|{k}"] = v
            print(f"evaluated {cond} {d * 1000 / CFG.fs:.1f} ms", flush=True)
        if cond == "sev":
            E["sev_tau"], E["sev_a1"] = prof["meta"]["tau"], prof["meta"]["a1_2"]
        if cond == "interp":
            for k in ("rpm0", "rate"):
                if k in prof["meta"]:
                    E[f"interp_meta_{k}"] = np.asarray(prof["meta"][k])
    if part == "interp":
        for k, v in F.delay_step(sets["interp"], noise, pol_dir, seeds).items():
            E[f"step|{k}"] = v
        print("evaluated delay steps", flush=True)
    E["seeds"] = np.array(seeds)
    save(out, f"eval_{part}.npz", E)
    return os.path.join(F.R6, "eval", f"eval_{part}.npz")


# ------------------------------------------------------------------ extensions
def reinforce(out):
    from common import CFG, N_TEST, make_profiles
    from harmonic.ppo import PolicyN
    from ext7.evaluate7 import eval_arm
    from ext7.config7 import ORDER7, SEEDS, BANK, EVAL_DELAYS, R7, final_policy
    prof, noise, E = make_profiles(CFG, N_TEST, "test_interp", BANK["interp"]), BANK["noise"], {}
    for arm in ORDER7:
        pols = [PolicyN.load(final_policy(arm, s)) for s in SEEDS]
        for d in EVAL_DELAYS:
            for k, v in eval_arm(pols, prof, noise, d).items():
                E[f"interp|d{d}|{arm}|{k}"] = v
            print(f"evaluated {arm} {d * 1000 / CFG.fs:.1f} ms", flush=True)
    E["seeds"] = np.array(SEEDS)
    save(out, "eval_interp_re.npz", E)
    return os.path.join(R7, "eval", "eval_interp_re.npz")


def curves(out):
    from common import CFG, N_TEST, make_profiles
    from harmonic.ppo import PolicyN
    from ext7.evaluate7 import eval_arm
    from ext8.config8 import ORDER8, SEEDS, CKPTS, DELAYS8, BANK, R8, ckpt_path
    prof, noise, E = make_profiles(CFG, N_TEST, "test_interp", BANK["interp"]), BANK["noise"], {}
    for arm in ORDER8:
        for n in CKPTS:
            pols = [PolicyN.load(ckpt_path(arm, s, n)) for s in SEEDS]
            for d in DELAYS8:
                for k, v in eval_arm(pols, prof, noise, d).items():
                    E[f"interp|d{d}|{arm}|c{n}|{k}"] = v
            print(f"evaluated {arm} at {n:,} interactions", flush=True)
    E["seeds"], E["checkpoints"], E["delays"] = np.array(SEEDS), np.array(CKPTS), np.array(DELAYS8)
    save(out, "eval_curves.npz", E)
    return os.path.join(R8, "eval", "eval_curves.npz")


def startup(out):
    import ext9.startup9 as F
    E = F.plan3()
    print("evaluated Stage 2 controllers", flush=True)
    E.update(F.plan6())
    print("evaluated Stage 5 controllers", flush=True)
    save(out, "eval.npz", E)
    return os.path.join(F.OUT, "eval.npz")


def delay_change(out):
    import ext10.evaluate10 as F
    from harmonic.ppo import PolicyN
    from ext10.config10 import SEEDS, BANK, N_PROFILES, R10, policy_path
    seeds, K = list(SEEDS), N_PROFILES
    prof = F.make_profiles(F.CFG, K, "test_interp", BANK["interp"])
    kc = F.change_blocks(BANK["change"], K)
    pols = {"FR": [PolicyN.load(policy_path("FR", s)) for s in seeds], "FRS": [PolicyN.load(policy_path("FRS", s)) for s in seeds]}
    E = F.evaluate(prof, BANK["noise"], kc, pols)
    E["kc"], E["seeds"] = kc, np.array(seeds)
    for q in ("rpm0", "rate"):
        if q in prof["meta"]:
            E[f"meta_{q}"] = np.asarray(prof["meta"][q])
    save(out, "eval.npz", E)
    return os.path.join(R10, "eval", "eval.npz")


RUNS = {"stage1a": stage1a, "stage1b": stage1b, "stage2": stage2, "stage3": stage3, "stage4": stage4,
        "stage5-interp": lambda out: stage5("interp", out), "stage5-extsev": lambda out: stage5("extsev", out),
        "reinforce": reinforce, "curves": curves, "startup": startup, "delay-change": delay_change}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("which", choices=list(RUNS) + ["all"])
    ap.add_argument("--out", default=os.path.join(ROOT, "replay_out"))
    a = ap.parse_args()
    ok = True
    for name in (list(RUNS) if a.which == "all" else [a.which]):
        out = os.path.join(a.out, name)
        os.makedirs(out, exist_ok=True)
        t0 = time.time()
        print(f"== {name}", flush=True)
        stored = RUNS[name](out)
        same = compare(stored, os.path.join(out, os.path.basename(stored)))
        print(f"{name}: {'REPRODUCED' if same else 'DIFFERENT'} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        ok &= same
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
