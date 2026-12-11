"""Extension S: own-law start-up check (ext9/PLAN_STARTUP.md). Exploratory, evaluation only; nothing is retrained.

Every controller runs its own law during the 100 unscored start-up blocks instead of the common warm-up (FxLMS:
fixed mu_pre; IMC + memory: shared IMC law). Scored blocks, banks, noise and controllers are those of Plans 3 and 6.
  python3 ext9/startup9.py --freeze     hash the plan and code into results_ext9/DESIGN.json (before evaluating)
  python3 ext9/startup9.py              check the freeze, evaluate, check reproduction, write results_ext9/
"""
import argparse, glob, hashlib, json, os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import CFG, RES, N_TEST, make_profiles, load_json, Fixed, Schedule, Policies   # noqa: E402
from mount.rl import Pol                                            # noqa: E402
from mount.sim import metrics, rollout                              # noqa: E402
from harmonic.direct import IMCMemory, rollout_direct, startup_db   # noqa: E402
from harmonic.policy import make_sim, warm_law                      # noqa: E402
from harmonic.ppo import PolicyN                                    # noqa: E402
from harmonic.fresh3 import StartSim, SeedPolicies, FRESH3_SEED, TAU_E as TAU3, PILOT   # noqa: E402
from ext6.config6 import BANK, EVAL_DELAYS, REF_FILES, ORDER, TAU_E as TAU6, R6       # noqa: E402
from ext6.evaluate import episode_metrics, passive_metrics          # noqa: E402
from ext5.stats import boot_contrast                                # noqa: E402

OUT = os.path.join(ROOT, "results_ext9")
PLAN = os.path.join(ROOT, "ext9", "PLAN_STARTUP.md")
CODE = [os.path.join(ROOT, p) for p in ("ext9/startup9.py", "mount/sim.py", "harmonic/direct.py", "harmonic/fresh3.py",
                                        "harmonic/policy.py", "ext6/evaluate.py", "ext6/config6.py", "ext5/stats.py",
                                        "scripts/common.py")]
P3_DELAYS_MS = (0, 1, 2)
THR = 10 ** (0.01 / 10)                                              # "above passive": more than 0.01 dB
NBOOT = 20_000
_num = lambda p: int(p.rsplit("_", 1)[1].split(".")[0])
fsha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()


class OwnStartSim(StartSim):
    """StartSim whose unscored start-up is run by `warm_ctrl` (None: the frozen common fixed step mu_pre)."""
    warm_ctrl = None

    def step(self, mu):
        if getattr(self, "_rec", False) and self.warm_ctrl is not None:
            mu = np.clip(self.warm_ctrl(self, self.measurements()), self.cfg.mu_min, self.cfg.mu_max)
        return super().step(mu)


def run_fxlms(prof, noise, delay, ctrl, n, own):
    s = OwnStartSim(CFG, prof, delay=delay, rep=n, noise_seed=noise)
    s.warm_ctrl = ctrl if own else None
    out = rollout(s, ctrl)
    out["startup_Pe"] = np.array(s.startup)
    return s, out


def run_direct(prof, noise, delay, arm, ctrl, n, tau_e, own):
    s = make_sim(arm, CFG, prof, rep=n, noise_seed=noise, tau_e=tau_e, delay=delay)
    out = rollout_direct(s, ctrl, warm=None if own else warm_law(arm, CFG))
    return s, out


# ---------------------------------------------------------------- Plan 3 bank
def plan3():
    prof = make_profiles(CFG, N_TEST, "test_interp", FRESH3_SEED)
    K, noise, base = prof["K"], FRESH3_SEED, load_json("baselines.json")
    ets = np.array(base["ets"]["params"])
    ppo = [Pol.load(p) for p in sorted(glob.glob(os.path.join(RES, "policies", "ppo_[0-9].npz")), key=_num)]
    mf = [PolicyN.load(p) for p in sorted(glob.glob(os.path.join(PILOT, "modelfree_[0-9].npz")), key=_num)]
    fx = (("fixed", lambda: Fixed(base["fixed"]["mu_J"]), 1), ("ets", lambda: Schedule(np.repeat(ets, K, 0)), len(ets)),
          ("ppo", lambda: Policies(ppo), len(ppo)))
    E = {}
    for dms in P3_DELAYS_MS:
        d = int(round(dms * 1e-3 * CFG.fs))
        for name, mk, n in fx:
            for proto in ("shared", "own"):
                s, out = run_fxlms(prof, noise, d, mk(), n, proto == "own")
                met = metrics(s, out)
                met["startup_db"] = startup_db(s, out)
                for k, v in met.items():
                    E[f"p3|{dms}ms|{name}|{proto}|{k}"] = v.reshape(n, K)
        s, out = run_direct(prof, noise, d, "modelfree", SeedPolicies("modelfree", mf, K), len(mf), TAU3, True)
        met = metrics(s, out)
        met["startup_db"] = startup_db(s, out)
        for k, v in met.items():
            E[f"p3|{dms}ms|modelfree|own|{k}"] = v.reshape(len(mf), K)
        print(f"plan 3 bank, {dms} ms done", flush=True)
    return E


def check_plan3(E):
    S = dict(np.load(os.path.join(ROOT, "results_ext", "fresh3", "eval.npz")))
    bad, n = [], 0
    for name, stored in (("fixed", "fixed"), ("ets", "ets"), ("ppo", "ppo"), ("modelfree", "rl_modelfree")):
        proto = "own" if name == "modelfree" else "shared"
        for dms in P3_DELAYS_MS:
            keys = [k for k in ("J", "atten_db", "rms_N", "rms_passive_N", "steady_db", "runup_db", "switch_db",
                                "effort_N", "wd", "startup_db") if dms == 0] if dms == 0 else ["J", "switch_db", "steady_db", "wd"]
            for k in keys:
                sk = f"interp|{stored}|{k}" if dms == 0 else f"interp_delay{dms}ms|{stored}|{k}"
                a, b = E[f"p3|{dms}ms|{name}|{proto}|{k}"], S[sk]
                n += 1
                if a.shape != b.shape or not np.array_equal(a, b, equal_nan=True):
                    bad.append(sk)
    return n, bad


# ---------------------------------------------------------------- Plan 6 bank
def plan6():
    prof = make_profiles(CFG, N_TEST, "test_interp", BANK["interp"])
    K, noise = prof["K"], BANK["noise"]
    base = json.load(open(REF_FILES[0]))
    fm, fr = (json.load(open(f)) for f in REF_FILES[1:])
    E = {}
    for d in EVAL_DELAYS:
        for proto in ("shared", "own"):
            s, out = run_fxlms(prof, noise, d, Fixed(base["fixed"]["mu_J"]), 1, proto == "own")
            r = episode_metrics(s, out, 1, K, fxlms=True)
            r["startup_db"] = startup_db(s, out).reshape(1, K)
            for k, v in r.items():
                E[f"p6|d{d}|fixed|{proto}|{k}"] = v
            for name, p in (("imcmem", fm), ("imcmem_rand", fr)):
                s, out = run_direct(prof, noise, d, "residual", IMCMemory(p["alpha"], CFG.lam, p["p"]), 1, TAU6, proto == "own")
                r = episode_metrics(s, out, 1, K)
                r["startup_db"] = startup_db(s, out).reshape(1, K)
                for k, v in r.items():
                    E[f"p6|d{d}|{name}|{proto}|{k}"] = v
        E[f"p6|d{d}|passive|P"] = passive_metrics(s, K)["P"]
        print(f"plan 6 bank, {d / CFG.fs * 1e3:.1f} ms done", flush=True)
    return E


def check_plan6(E):
    S = np.load(os.path.join(R6, "eval", "eval_interp.npz"))
    bad, n = [], 0
    for d in EVAL_DELAYS:
        for name in ("fixed", "imcmem", "imcmem_rand"):
            for k in ("J", "Ju", "P", "Ppass", "Pu", "cap_frac", "peak", "peak_pass", "act", "act_frac", "steady_db",
                      "runup_db", "switch_db", "effort_N") + (("startup_db",) if d == 0 else ()):
                a, b = E[f"p6|d{d}|{name}|shared|{k}"], S[f"interp|d{d}|{name}|{k}"]
                n += 1
                if a.shape != b.shape or not np.array_equal(a, b, equal_nan=True):
                    bad.append(f"d{d}|{name}|{k}")
        n += 1
        if not np.array_equal(E[f"p6|d{d}|passive|P"], S[f"interp|d{d}|passive|P"]):
            bad.append(f"d{d}|passive|P")
    return n, bad


# ---------------------------------------------------------------- summary
def summarise(E):
    S6 = np.load(os.path.join(R6, "eval", "eval_interp.npz"))
    J = {}
    db = lambda x: 10 * np.log10(x)
    L = ["# Extension S: own-law start-up check (exploratory, evaluation only)", "",
         "Each controller runs its own law during the 100 unscored start-up blocks (2 s from zero coefficients) instead "
         "of the common warm-up; the scored blocks, banks, noise and controllers are those of Plans 3 and 6. Both banks "
         "were already evaluated, so everything here is exploratory. Plan: `ext9/PLAN_STARTUP.md`.", ""]
    # Plan 3
    L += ["## Plan 3 interpolation bank (Stage 2): mean per-episode RMS force [N] / capped cost [dB]", "",
          "| controller | start-up | 0 ms | 1 ms | 2 ms | start-up residual, first 1.5 s at 0 ms [dB] |", "|---|---|---|---|---|---|"]
    names3 = dict(fixed="Fixed-step FxLMS", ets="ETS (FxLMS supervision)", ppo="PPO supervising FxLMS", modelfree="Direct PPO, model-free")
    for name in ("fixed", "ets", "ppo", "modelfree"):
        for proto in (("own",) if name == "modelfree" else ("shared", "own")):
            row = {}
            for dms in P3_DELAYS_MS:
                pre = f"p3|{dms}ms|{name}|{proto}|"
                row[dms] = (float(E[pre + "rms_N"].mean()), float(db(E[pre + "J"].mean())))
            su = float(E[f"p3|0ms|{name}|{proto}|startup_db"].mean())
            J[f"p3|{name}|{proto}"] = dict(rms_J={str(k): v for k, v in row.items()}, startup_db=su)
            lab = "own law" if proto == "own" else "common fixed step"
            L.append(f"| {names3[name]} | {lab} | " + " | ".join(f"{row[d][0]:.2f} / {row[d][1]:.2f}" for d in P3_DELAYS_MS)
                     + f" | {su:.1f} |")
    # Plan 6
    names6 = dict(fixed="Fixed-step FxLMS", imcmem="IMC + memory", imcmem_rand="IMC + memory, delay-refitted",
                  F0="F0", FR="FR", H0="H0", HR="HR")
    dl = [d / CFG.fs * 1e3 for d in EVAL_DELAYS]
    L += ["", "## Plan 6 interpolation bank (Stage 5): pooled RMS force [N]", "",
          "| controller | start-up | " + " | ".join(f"{x:g} ms" for x in dl) + " |", "|---|---|" + "---|" * len(dl)]
    rows6 = {}
    for name in ("fixed", "imcmem", "imcmem_rand", "F0", "FR", "H0", "HR"):
        for proto in (("shared", "own") if name in ("fixed", "imcmem", "imcmem_rand") else ("own",)):
            P = [E[f"p6|d{d}|{name}|{proto}|P"] if name in ("fixed", "imcmem", "imcmem_rand") else S6[f"interp|d{d}|{name}|P"]
                 for d in EVAL_DELAYS]
            Pp = [E[f"p6|d{d}|passive|P"] for d in EVAL_DELAYS]
            rows6[(name, proto)] = P
            rec = dict(pooled_rms_N=[float(np.sqrt(p.mean())) for p in P],
                       power_vs_passive_db=[float(db(p.mean() / q.mean())) for p, q in zip(P, Pp)],
                       episodes_above_passive_pct=[float(100 * (p > THR * q).mean()) for p, q in zip(P, Pp)])
            if name in ("fixed", "imcmem", "imcmem_rand"):
                rec["capped_J_db"] = [float(db(E[f"p6|d{d}|{name}|{proto}|J"].mean())) for d in EVAL_DELAYS]
                rec["startup_db_0ms"] = float(E[f"p6|d0|{name}|{proto}|startup_db"].mean())
            J[f"p6|{name}|{proto}"] = rec
            lab = "—" if proto == "own" and name not in ("fixed", "imcmem", "imcmem_rand") else ("own law" if proto == "own" else "common warm-up")
            L.append(f"| {names6[name]} | {lab} | " + " | ".join(f"{x:.2f}" for x in rec["pooled_rms_N"]) + " |")
    L.append(f"| Passive mount | — | " + " | ".join(f"{np.sqrt(E[f'p6|d{d}|passive|P'].mean()):.2f}" for d in EVAL_DELAYS) + " |")
    L += ["", "Learned arms (F0, FR, H0, HR) already ran their own start-up; their values are the stored Plan 6 ones.", "",
          "## Plan 6: classical references, own minus shared start-up", "",
          "| controller | measure | " + " | ".join(f"{x:g} ms" for x in dl) + " |", "|---|---|" + "---|" * len(dl)]
    for name in ("fixed", "imcmem", "imcmem_rand"):
        a, b = J[f"p6|{name}|own"], J[f"p6|{name}|shared"]
        L.append(f"| {names6[name]} | pooled power [dB] | " + " | ".join(f"{x - y:+.2f}" for x, y in zip(a["power_vs_passive_db"], b["power_vs_passive_db"])) + " |")
        L.append(f"| {names6[name]} | episodes above passive [%] | " + " | ".join(f"{y:.1f} → {x:.1f}" for x, y in zip(a["episodes_above_passive_pct"], b["episodes_above_passive_pct"])) + " |")
        L.append(f"| {names6[name]} | start-up residual at 0 ms [dB] | {b['startup_db_0ms']:.1f} → {a['startup_db_0ms']:.1f} |" + " |" * (len(dl) - 1))
    # contrasts
    L += ["", "## Fixed-step FxLMS minus learned arm, pooled power [dB], 95 % crossed bootstrap (exploratory, unadjusted)", "",
          "| contrast | delay | common warm-up (stored protocol) | own-law start-up |", "|---|---|---|---|"]
    J["contrasts"] = {}
    for arm in ("FR", "HR"):
        for d in (4, 6):
            i = EVAL_DELAYS.index(d)
            res = {}
            for proto in ("shared", "own"):
                X = rows6[("fixed", proto)][i]
                Y = rows6[(arm, "own")][i]
                res[proto] = boot_contrast([X, Y], [1, -1], n=NBOOT, seed=91 + d)
            J["contrasts"][f"fixed-{arm}|{d / CFG.fs * 1e3:g}ms"] = res
            f = lambda r: "{:+.2f} [{:+.2f}, {:+.2f}]".format(*r[:3])
            L.append(f"| Fixed-step FxLMS − {arm} | {d / CFG.fs * 1e3:g} ms | {f(res['shared'])} | {f(res['own'])} |")
    L += ["", "Negative: fixed-step FxLMS transmitted less force. Profiles resampled jointly, the learned arm's seeds "
          "resampled; the FxLMS row is deterministic.",
          "", "Caveat stated in the plan: the ETS and the PPO supervisor were fitted or trained on episodes that began after "
          "the common warm-up, so their own-law start-up is outside the conditions they were fitted for."]
    return J, L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    design = os.path.join(OUT, "DESIGN.json")
    if args.freeze:
        assert not os.path.exists(os.path.join(OUT, "eval.npz")), "already evaluated: the freeze must come first"
        json.dump(dict(written="before evaluation", plan_sha256=fsha(PLAN),
                       code={os.path.relpath(f, ROOT): fsha(f) for f in CODE}), open(design, "w"), indent=1)
        print("frozen:", design)
        return
    D = json.load(open(design))
    assert D["plan_sha256"] == fsha(PLAN), "the plan differs from the frozen plan"
    assert all(fsha(os.path.join(ROOT, f)) == h for f, h in D["code"].items()), "the code differs from the frozen code"
    t0 = time.time()
    E = plan3()
    E.update(plan6())
    n3, bad3 = check_plan3(E)
    n6, bad6 = check_plan6(E)
    print(f"reproduction: Plan 3 {n3 - len(bad3)}/{n3}, Plan 6 {n6 - len(bad6)}/{n6}", flush=True)
    assert not bad3 and not bad6, f"stored arrays not reproduced: {bad3[:5]} {bad6[:5]}"
    np.savez_compressed(os.path.join(OUT, "eval.npz"), **E)
    J, L = summarise(E)
    J.update(reproduction=dict(plan3=f"{n3}/{n3} arrays identical", plan6=f"{n6}/{n6} arrays identical"),
             minutes=(time.time() - t0) / 60, design_sha256=fsha(design))
    L[3:3] = [f"Check: the rerun of the stored protocol reproduced the stored arrays exactly (Plan 3: {n3}/{n3}; "
              f"Plan 6: {n6}/{n6}).", ""]
    json.dump(J, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
