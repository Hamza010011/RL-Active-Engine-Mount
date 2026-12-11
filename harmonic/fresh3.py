"""CONFIRMATORY evaluation of direct harmonic control (ANALYSIS_PLAN_3.md) on a new bank, run once.

Preconditions (asserted): ANALYSIS_PLAN_3.md exists and contains the hash of the current code; MANIFEST_3.json exists,
refers to that plan and every frozen controller still matches its hash; the bank has not been evaluated before
(FRESH3_RERUN=1 only to reproduce). FRESH3_DRYRUN=1 checks the code on a small scratch bank (seed 990101, never
reported) without plan or manifest. Writes results_ext/fresh3/{eval.npz, summary.json, summary.md}.
  python3 harmonic/fresh3.py"""
import glob, hashlib, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import CFG, RES, N_TEST, N_SEV, make_profiles, load_json, Fixed, Schedule, Policies   # noqa: E402
from mount.opt import _weights                                 # noqa: E402
from mount.rl import Pol                                       # noqa: E402
from mount.sim import metrics, rollout                         # noqa: E402
from harmonic.direct import DelaySim, IMC, IMCMemory, rollout_direct, startup_db   # noqa: E402
from harmonic.policy import Law, make_sim, warm_law, ARMS      # noqa: E402
from harmonic.ppo import PolicyN                               # noqa: E402

FRESH3_SEED = 60_001                                 # interpolation 60001, extrapolation 60002, severity 60003, noise 60001
TAU_E = 0.04                                         # shared estimator time constant (frozen)
COMPARISONS = [("D1", "imcmem", "ppo"), ("D2", "imcmem", "ets"),
               ("L1", "rl_residual", "imcmem"), ("L2", "rl_scratch", "imcmem"), ("L3", "rl_modelfree", "imcmem"),
               ("L4", "rl_residual", "ppo"), ("L5", "rl_scratch", "ppo"), ("L6", "rl_modelfree", "ppo")]
ALPHA = 0.05 / (2 * len(COMPARISONS))                # Bonferroni over 8 comparisons x 2 co-primary outcomes
NBOOT, BAND = 100_000, 0.01                          # resamples; endpoints within 0.01 dB of zero are inconclusive
DELAYS_MS = (1, 2)                                   # robustness (exploratory): extra actuator delay on the true plant
CODE_FILES = (sorted(glob.glob(os.path.join(ROOT, "mount", "*.py"))) + [os.path.join(ROOT, "scripts", "common.py")]
              + [os.path.join(ROOT, "harmonic", f) for f in ("direct.py", "policy.py", "ppo.py", "fresh3.py")])
PILOT = os.path.join(ROOT, "results_ext", "pilot", "policies")
DRY = os.environ.get("FRESH3_DRYRUN") == "1"
OUT = os.path.join(ROOT, "results_ext", "fresh3_dryrun" if DRY else "fresh3")
NAMES = dict(fixed="FxLMS, best fixed step", ets="ETS (FxLMS supervision)", ppo="PPO (FxLMS supervision)", imc="IMC",
             imcmem="IMC + memory", rl_residual="RL residual around IMC + memory", rl_scratch="RL from scratch, same information",
             rl_modelfree="RL model-free")
_h = lambda b: hashlib.sha256(b).hexdigest()
_num = lambda p: int(p.rsplit("_", 1)[1].split(".")[0])


def code_hash():
    return _h("".join(_h(open(f, "rb").read()) for f in CODE_FILES).encode())


def artefacts():
    """Every frozen controller entering the evaluation, in a fixed order."""
    files = [os.path.join(RES, "baselines.json"), os.path.join(ROOT, "harmonic", "dev", "fit_memory.json")]
    files += sorted(glob.glob(os.path.join(RES, "policies", "ppo_[0-9].npz")), key=_num)
    for arm in ARMS:
        files += sorted(glob.glob(os.path.join(PILOT, f"{arm}_[0-9].npz")), key=_num)
    return files


def boot(X, Y, stat, alpha=ALPHA, n=NBOOT, seed=0, chunk=20_000, batches=10):
    """Percentile bootstrap of A - B for X, Y (seeds, profiles) on the same profiles. stat 'diff': nanmean(X) -
    nanmean(Y) [dB values]; 'ratio': 10 log10(mean X / mean Y) (the paper's summary). Profiles resampled jointly for X
    and Y, seeds independently (no pairing: different training runs, or a deterministic controller with one row).
    Returns (point, lo, hi, mc_se_lo, mc_se_hi) with batch-means Monte Carlo errors of the endpoints."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    fx, fy = np.isfinite(X), np.isfinite(Y)
    X0, Y0 = np.where(fx, X, 0.0), np.where(fy, Y, 0.0)
    rng, v = np.random.default_rng(seed), []
    for c in range(0, n, chunk):
        m = min(chunk, n - c)
        P, Wx, Wy = _weights(rng, X.shape[1], m), _weights(rng, X.shape[0], m), _weights(rng, Y.shape[0], m)
        mx = np.einsum("bs,sk,bk->b", Wx, X0, P) / np.einsum("bs,sk,bk->b", Wx, fx.astype(float), P)
        my = np.einsum("bs,sk,bk->b", Wy, Y0, P) / np.einsum("bs,sk,bk->b", Wy, fy.astype(float), P)
        v.append(mx - my if stat == "diff" else 10 * np.log10(mx / my))
    v = np.concatenate(v)
    q = (50 * alpha, 100 - 50 * alpha)
    lo, hi = np.nanpercentile(v, q)
    se = np.array([np.nanpercentile(b, q) for b in np.array_split(v, batches)]).std(0, ddof=1) / np.sqrt(batches)
    pt = np.nanmean(X) - np.nanmean(Y) if stat == "diff" else 10 * np.log10(np.nanmean(X) / np.nanmean(Y))
    return float(pt), float(lo), float(hi), float(se[0]), float(se[1])


def verdict(r, a, b):
    lo, hi = r[1], r[2]
    if lo > BAND:
        return f"{b} better"
    if hi < -BAND:
        return f"{a} better"
    return "inconclusive" if (abs(lo) <= BAND or abs(hi) <= BAND) and (lo > 0 or hi < 0) else "no detected difference"


class StartSim(DelaySim):
    """FxLMS simulator that also records the transmitted power of the unscored warm-up (start-up from zero weights,
    common fixed step mu_pre for every FxLMS controller). delay=0 is mount.sim.Sim exactly."""
    def reset(self):
        self.startup, self._rec = [], True
        m = super().reset()
        self._rec = False
        return m

    def step(self, mu):
        r = super().step(mu)
        if getattr(self, "_rec", False):
            self.startup.append(r[2]["Pe"])
        return r


class SeedPolicies:
    """One deterministic direct policy per copy of the profile set (copy p = slice p*K:(p+1)*K)."""
    def __init__(self, arm, pols, K):
        self.law, self.pols, self.K = Law(arm, CFG), pols, K

    def __call__(self, sim, m):
        o = self.law.obs(m)
        return self.law(sim, m, np.concatenate([p(o[i * self.K:(i + 1) * self.K]) for i, p in enumerate(self.pols)]))


def evaluate(prof, seed, delay=0, startup=False):
    """Metrics (copies, K) of every controller on one profile set; delay in samples on the true plant."""
    K, base = prof["K"], load_json("baselines.json")
    ets = np.array(base["ets"]["params"])
    ppo = [Pol.load(p) for p in sorted(glob.glob(os.path.join(RES, "policies", "ppo_[0-9].npz")), key=_num)]
    fm = json.load(open(os.path.join(ROOT, "harmonic", "dev", "fit_memory.json")))
    R = {}
    for name, ctrl, n in (("fixed", Fixed(base["fixed"]["mu_J"]), 1), ("ets", Schedule(np.repeat(ets, K, 0)), len(ets)),
                          ("ppo", Policies(ppo), len(ppo))):
        s = StartSim(CFG, prof, delay=delay, rep=n, noise_seed=seed)
        out = rollout(s, ctrl)
        R[name] = {k: v.reshape(n, K) for k, v in metrics(s, out).items()}
        if startup:
            out["startup_Pe"] = np.array(s.startup)
            R[name]["startup_db"] = startup_db(s, out).reshape(n, K)
    direct = [("imc", "residual", IMC(0.5, CFG.lam), 1), ("imcmem", "residual", IMCMemory(fm["alpha"], CFG.lam, fm["p"]), 1)]
    for arm in ARMS:
        pols = [PolicyN.load(p) for p in sorted(glob.glob(os.path.join(PILOT, f"{arm}_[0-9].npz")), key=_num)]
        direct.append((f"rl_{arm}", arm, SeedPolicies(arm, pols, K), len(pols)))
    for name, arm, ctrl, n in direct:                  # imc, imcmem: same simulator as the residual arm (model + ff)
        s = make_sim(arm, CFG, prof, rep=n, noise_seed=seed, tau_e=TAU_E, delay=delay)
        out = rollout_direct(s, ctrl, warm=warm_law(arm, CFG))
        R[name] = {k: v.reshape(n, K) for k, v in metrics(s, out).items()}
        if startup:
            R[name]["startup_db"] = startup_db(s, out).reshape(n, K)
    return R


def fmt(r):
    return "{:+.2f} [{:+.2f}, {:+.2f}]".format(*r[:3])


if __name__ == "__main__":
    plan, man = os.path.join(ROOT, "ANALYSIS_PLAN_3.md"), os.path.join(ROOT, "MANIFEST_3.json")
    files = artefacts()
    if DRY:
        M = dict(plan_sha256="dry-run", files={os.path.relpath(f, ROOT): _h(open(f, "rb").read()) for f in files})
    else:
        assert os.path.exists(plan), "write and date ANALYSIS_PLAN_3.md first"
        assert code_hash() in open(plan).read(), "the code differs from the code hashed in ANALYSIS_PLAN_3.md"
        assert os.path.exists(man), "write MANIFEST_3.json (controller hashes) before this evaluation"
        M = json.load(open(man))
        assert M["plan_sha256"] == _h(open(plan, "rb").read()), "MANIFEST_3.json refers to another plan"
    assert len(files) == 2 + 10 + 10 * len(ARMS), f"expected 42 frozen files, found {len(files)}"
    assert [os.path.relpath(f, ROOT) for f in files] == list(M["files"]) and all(
        _h(open(f, "rb").read()) == M["files"][os.path.relpath(f, ROOT)] for f in files), "controllers differ from MANIFEST_3.json"
    os.makedirs(OUT, exist_ok=True)
    assert DRY or not os.path.exists(os.path.join(OUT, "eval.npz")) or os.environ.get("FRESH3_RERUN") == "1", \
        "the third fresh bank has already been evaluated; it is evaluated once (FRESH3_RERUN=1 only to reproduce)"

    seed0, nt, nsv = (990_101, 8, 16) if DRY else (FRESH3_SEED, N_TEST, N_SEV)
    sets = dict(interp=make_profiles(CFG, nt, "test_interp", seed0), extrap=make_profiles(CFG, nt, "test_extrap", seed0 + 1),
                sev=make_profiles(CFG, nsv, "test_sev", seed0 + 2))
    E = {}
    for cond, prof in sets.items():
        for name, met in evaluate(prof, seed0, startup=(cond == "interp")).items():
            for k, v in met.items():
                E[f"{cond}|{name}|{k}"] = v
        print("evaluated", cond, flush=True)
    for d in DELAYS_MS:                                # exploratory robustness, interpolation bank
        for name, met in evaluate(sets["interp"], seed0, delay=int(round(d * 1e-3 * CFG.fs))).items():
            for k in ("J", "switch_db", "steady_db", "wd"):
                E[f"interp_delay{d}ms|{name}|{k}"] = met[k]
        print("evaluated delay", d, "ms", flush=True)
    E["sev_tau"] = sets["sev"]["meta"]["tau"]
    np.savez_compressed(os.path.join(OUT, "eval.npz"), **E)

    # ---- pre-specified analysis (ANALYSIS_PLAN_3.md) ----
    tau = sets["sev"]["meta"]["tau"]
    fast = tau == 0.02
    S = dict(plan_sha256=M["plan_sha256"], code_sha256=code_hash(), fresh3_seed=seed0, alpha=ALPHA, dry_run=DRY)
    lines = [f"# Confirmatory evaluation (ANALYSIS_PLAN_3.md){' — DRY RUN, scratch bank' if DRY else ''}", "",
             f"Plan SHA-256 {M['plan_sha256']}; code {S['code_sha256']}; bank seed {seed0}; per-hypothesis alpha {ALPHA:.5f}.", "",
             "| ID | A vs B | overall cost J, interpolation [dB] | verdict | post-switch, 20 ms ramps [dB] | verdict |",
             "|---|---|---|---|---|---|"]
    for cid, A, B in COMPARISONS:
        oc = boot(E[f"interp|{A}|J"], E[f"interp|{B}|J"], "ratio", seed=21)
        sw = boot(E[f"sev|{A}|switch_db"][:, fast], E[f"sev|{B}|switch_db"][:, fast], "diff", seed=22)
        S[cid] = dict(A=A, B=B, overall=oc, overall_verdict=verdict(oc, A, B), switch=sw, switch_verdict=verdict(sw, A, B))
        lines.append(f"| {cid} | {NAMES[A]} vs {NAMES[B]} | {fmt(oc)} | {S[cid]['overall_verdict']} | {fmt(sw)} | {S[cid]['switch_verdict']} |")
        print(lines[-1], flush=True)

    # ---- exploratory (95 % intervals, unadjusted) ----
    names = list(NAMES)
    lines += ["", "## Exploratory (95 % intervals, unadjusted)", "",
              "| Controller | J interp [dB] | J extrap [dB] | vs FxLMS fixed (interp) | vs IMC + memory (extrap) | steady [dB] | "
              "post-switch 20/50/100/200 ms [dB] | start-up 1.5 s [dB] | J at +1 / +2 ms delay [dB] |", "|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        row = dict(J_interp=10 * np.log10(np.mean(E[f"interp|{n}|J"])), J_extrap=10 * np.log10(np.mean(E[f"extrap|{n}|J"])),
                   vs_fixed=boot(E[f"interp|{n}|J"], E["interp|fixed|J"], "ratio", alpha=0.05, seed=23) if n != "fixed" else None,
                   vs_imcmem_extrap=boot(E[f"extrap|{n}|J"], E["extrap|imcmem|J"], "ratio", alpha=0.05, seed=24) if n != "imcmem" else None,
                   steady=float(np.nanmean(E[f"interp|{n}|steady_db"])),
                   switch={str(t): float(np.nanmean(E[f"sev|{n}|switch_db"][:, tau == t])) for t in sorted(set(tau))},
                   startup=float(np.mean(E[f"interp|{n}|startup_db"])),
                   delay={d: 10 * np.log10(np.mean(E[f"interp_delay{d}ms|{n}|J"])) for d in DELAYS_MS},
                   projection_or_resets={c: int(np.nansum(E[f"{c}|{n}|wd"])) for c in ("interp", "extrap", "sev")})
        S[f"expl|{n}"] = row
        lines.append(f"| {NAMES[n]} | {row['J_interp']:.2f} | {row['J_extrap']:.2f} | {fmt(row['vs_fixed']) if row['vs_fixed'] else '—'} | "
                     f"{fmt(row['vs_imcmem_extrap']) if row['vs_imcmem_extrap'] else '—'} | {row['steady']:.2f} | "
                     + "/".join(f"{v:.2f}" for v in row["switch"].values()) + f" | {row['startup']:.2f} | "
                     + " / ".join(f"{v:.2f}" for v in row["delay"].values()) + " |")
    lines += ["", "wd counts blocks with a watchdog reset (FxLMS) or with the force bound active (direct controllers): "
              + "; ".join(f"{NAMES[n]}: {S[f'expl|{n}']['projection_or_resets']}" for n in names)]
    json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[-(len(names) + 4):]))
    print("fresh3 evaluation written to", OUT)
