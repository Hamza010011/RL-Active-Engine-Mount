"""CONFIRMATORY evaluation of plan 4 (ANALYSIS_PLAN_4.md): PPO, SAC and TD3 (model-free direct control, 504,000
interactions, ten seeds each) against fixed-step FxLMS and IMC + memory on a new bank, run once.

Preconditions (asserted): ANALYSIS_PLAN_4.md exists and contains the hash of the current code; MANIFEST_4.json refers to
that plan and every frozen controller matches its hash; the bank has not been evaluated before (FRESH4_RERUN=1 only to
reproduce). FRESH4_DRYRUN=1 checks the code on a small scratch bank (seed 990201, never reported) without plan or
manifest. Writes results_sac/fresh4/{eval.npz, summary.json, summary.md}.
  python3 harmonic/fresh4.py"""
import glob, hashlib, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import CFG, RES, N_TEST, N_SEV, make_profiles, load_json, Fixed, Policies   # noqa: E402
from mount.rl import Pol                                       # noqa: E402
from mount.sim import metrics, rollout                         # noqa: E402
from harmonic.direct import IMCMemory, rollout_direct, startup_db   # noqa: E402
from harmonic.policy import Law, make_sim, warm_law            # noqa: E402
from harmonic.ppo import PolicyN                               # noqa: E402
from harmonic.sac import PolicyS                               # noqa: E402
from harmonic.fresh3 import StartSim, boot, verdict, BAND, NBOOT   # noqa: E402  (same bootstrap and two-sided rule)

FRESH4_SEED = 70_001                                 # interpolation 70001, extrapolation 70002, severity 70003, noise 70001
TAU_E = 0.04
HYP = [("R1", "sac", "ppo05", "two-sided"), ("R2", "td3", "ppo05", "two-sided"),
       ("C1", "sac", "fixed", "noninferiority"), ("C2", "td3", "fixed", "noninferiority"),
       ("M1", "sac", "imcmem", "two-sided"), ("M2", "td3", "imcmem", "two-sided")]
ALPHA = 0.05 / len(HYP)                              # Bonferroni over six hypotheses (one primary outcome)
MARGIN = 1.0                                         # non-inferiority margin [dB] on 10 log10(mean J_A / mean J_B)
DELAYS_MS = (1, 2)
CODE_FILES = (sorted(glob.glob(os.path.join(ROOT, "mount", "*.py"))) + [os.path.join(ROOT, "scripts", "common.py")]
              + [os.path.join(ROOT, "harmonic", f) for f in ("direct.py", "policy.py", "ppo.py", "sac.py", "td3.py", "fresh3.py", "fresh4.py")])
RS = os.path.join(ROOT, "results_sac")
LEARNED = dict(ppo05=("final_ppo", "best"), sac=("final_sac", "best"), td3=("final_td3", "best"),
               ppo05_final=("final_ppo", "final"), sac_final=("final_sac", "final"), td3_final=("final_td3", "final"))
DRY = os.environ.get("FRESH4_DRYRUN") == "1"
OUT = os.path.join(RS, "fresh4_dryrun" if DRY else "fresh4")
NAMES = dict(fixed="FxLMS, best fixed step", imcmem="IMC + memory", ppo_sup="PPO supervising FxLMS (501,600)",
             ppo3m="PPO model-free, 3M (plan 3)", ppo05="PPO model-free, 504k", sac="SAC model-free, 504k",
             td3="TD3 model-free, 504k", ppo05_final="PPO 504k, final checkpoint", sac_final="SAC 504k, final checkpoint",
             td3_final="TD3 504k, final checkpoint")
_h = lambda b: hashlib.sha256(b).hexdigest()
_num = lambda p: int(os.path.basename(p).split("_")[1].split(".")[0])


def code_hash():
    return _h("".join(_h(open(f, "rb").read()) for f in CODE_FILES).encode())


def policy_files(name):
    d, ck = LEARNED[name]
    return sorted(glob.glob(os.path.join(RS, d, "policies", f"modelfree_[0-9]_{ck}.npz")), key=_num)


def artefacts():
    files = [os.path.join(RES, "baselines.json"), os.path.join(ROOT, "harmonic", "dev", "fit_memory.json")]
    files += sorted(glob.glob(os.path.join(RES, "policies", "ppo_[0-9].npz")), key=_num)
    files += sorted(glob.glob(os.path.join(ROOT, "results_ext", "pilot", "policies", "modelfree_[0-9].npz")), key=_num)
    for name in LEARNED:
        files += policy_files(name)
    return files


class SeedPolicies:
    def __init__(self, pols, K):
        self.law, self.pols, self.K = Law("modelfree", CFG), pols, K

    def __call__(self, sim, m):
        o = self.law.obs(m)
        return self.law(sim, m, np.concatenate([p(o[i * self.K:(i + 1) * self.K]) for i, p in enumerate(self.pols)]))


def evaluate(prof, seed, delay=0, startup=False):
    K, base = prof["K"], load_json("baselines.json")
    fm = json.load(open(os.path.join(ROOT, "harmonic", "dev", "fit_memory.json")))
    R = {}
    sup = [Pol.load(p) for p in sorted(glob.glob(os.path.join(RES, "policies", "ppo_[0-9].npz")), key=_num)]
    for name, ctrl, n in (("fixed", Fixed(base["fixed"]["mu_J"]), 1), ("ppo_sup", Policies(sup), len(sup))):
        s = StartSim(CFG, prof, delay=delay, rep=n, noise_seed=seed)
        out = rollout(s, ctrl)
        R[name] = {k: v.reshape(n, K) for k, v in metrics(s, out).items()}
        if startup:
            out["startup_Pe"] = np.array(s.startup)
            R[name]["startup_db"] = startup_db(s, out).reshape(n, K)
    s = make_sim("residual", CFG, prof, rep=1, noise_seed=seed, tau_e=TAU_E, delay=delay)
    out = rollout_direct(s, IMCMemory(fm["alpha"], CFG.lam, fm["p"]), warm=warm_law("residual", CFG))
    R["imcmem"] = {k: v.reshape(1, K) for k, v in metrics(s, out).items()}
    if startup:
        R["imcmem"]["startup_db"] = startup_db(s, out).reshape(1, K)
    learned = {"ppo3m": [PolicyN.load(p) for p in sorted(glob.glob(os.path.join(ROOT, "results_ext", "pilot", "policies",
                                                                                     "modelfree_[0-9].npz")), key=_num)]}
    for name in LEARNED:
        load = PolicyN.load if name.startswith("ppo") else PolicyS.load
        learned[name] = [load(p) for p in policy_files(name)]
    for name, pols in learned.items():                 # model-free: its own start-up from zero, no shared warm-up
        s = make_sim("modelfree", CFG, prof, rep=len(pols), noise_seed=seed, tau_e=TAU_E, delay=delay)
        out = rollout_direct(s, SeedPolicies(pols, K), warm=warm_law("modelfree", CFG))
        R[name] = {k: v.reshape(len(pols), K) for k, v in metrics(s, out).items()}
        if startup:
            R[name]["startup_db"] = startup_db(s, out).reshape(len(pols), K)
    return R


def fmt(r):
    return "{:+.2f} [{:+.2f}, {:+.2f}]".format(*r[:3])


if __name__ == "__main__":
    plan, man = os.path.join(ROOT, "ANALYSIS_PLAN_4.md"), os.path.join(ROOT, "MANIFEST_4.json")
    files = artefacts()
    if DRY:
        M = dict(plan_sha256="dry-run", files={os.path.relpath(f, ROOT): _h(open(f, "rb").read()) for f in files})
    else:
        assert os.path.exists(plan), "write and date ANALYSIS_PLAN_4.md first"
        assert code_hash() in open(plan).read(), "the code differs from the code hashed in ANALYSIS_PLAN_4.md"
        assert os.path.exists(man), "write MANIFEST_4.json (controller hashes) before this evaluation"
        M = json.load(open(man))
        assert M["plan_sha256"] == _h(open(plan, "rb").read()), "MANIFEST_4.json refers to another plan"
    assert len(files) == 2 + 10 + 10 + 6 * 10, f"expected 82 frozen files, found {len(files)}"
    assert [os.path.relpath(f, ROOT) for f in files] == list(M["files"]) and all(
        _h(open(f, "rb").read()) == M["files"][os.path.relpath(f, ROOT)] for f in files), "controllers differ from MANIFEST_4.json"
    os.makedirs(OUT, exist_ok=True)
    assert DRY or not os.path.exists(os.path.join(OUT, "eval.npz")) or os.environ.get("FRESH4_RERUN") == "1", \
        "the fourth fresh bank has already been evaluated; it is evaluated once (FRESH4_RERUN=1 only to reproduce)"

    seed0, nt, nsv = (990_201, 8, 16) if DRY else (FRESH4_SEED, N_TEST, N_SEV)
    sets = dict(interp=make_profiles(CFG, nt, "test_interp", seed0), extrap=make_profiles(CFG, nt, "test_extrap", seed0 + 1),
                sev=make_profiles(CFG, nsv, "test_sev", seed0 + 2))
    E = {}
    for cond, prof in sets.items():
        for name, met in evaluate(prof, seed0, startup=(cond == "interp")).items():
            for k, v in met.items():
                E[f"{cond}|{name}|{k}"] = v
        print("evaluated", cond, flush=True)
    for d in DELAYS_MS:
        for name, met in evaluate(sets["interp"], seed0, delay=int(round(d * 1e-3 * CFG.fs))).items():
            for k in ("J", "switch_db", "steady_db", "rms_N", "rms_passive_N", "wd"):
                E[f"interp_delay{d}ms|{name}|{k}"] = met[k]
        print("evaluated delay", d, "ms", flush=True)
    E["sev_tau"] = sets["sev"]["meta"]["tau"]
    np.savez_compressed(os.path.join(OUT, "eval.npz"), **E)
    # completeness: every primary observation present and finite (the bootstrap would skip non-finite values)
    for _, A, B, _k in HYP:
        for n in (A, B):
            J = E[f"interp|{n}|J"]
            assert J.shape == ((1 if n in ("fixed", "imcmem") else 10), nt) and np.isfinite(J).all() and (J > 0).all(), n

    # ---- pre-specified analysis (ANALYSIS_PLAN_4.md) ----
    S = dict(plan_sha256=M["plan_sha256"], code_sha256=code_hash(), fresh4_seed=seed0, alpha=ALPHA, margin_db=MARGIN, dry_run=DRY)
    lines = [f"# Confirmatory evaluation (ANALYSIS_PLAN_4.md){' — DRY RUN, scratch bank' if DRY else ''}", "",
             f"Plan SHA-256 {M['plan_sha256']}; code {S['code_sha256']}; bank seed {seed0}; per-hypothesis alpha {ALPHA:.5f} "
             f"({100 * (1 - ALPHA):.2f} % intervals); non-inferiority margin {MARGIN:.2f} dB. All primary observations present and finite.", "",
             "| ID | A vs B | test | overall cost J, interpolation [dB] | Monte Carlo error of endpoints [dB] | verdict |",
             "|---|---|---|---|---|---|"]
    for hid, A, B, kind in HYP:
        r = boot(E[f"interp|{A}|J"], E[f"interp|{B}|J"], "ratio", seed=31)
        v = verdict(r, A, B) if kind == "two-sided" else (
            "competitive (non-inferior within 1 dB)" if r[2] < MARGIN else "not shown to be competitive")
        S[hid] = dict(A=A, B=B, test=kind, overall=r, verdict=v)
        lines.append(f"| {hid} | {NAMES[A]} vs {NAMES[B]} | {kind} | {fmt(r)} | {r[3]:.3f} / {r[4]:.3f} | {v} |")
        print(lines[-1], flush=True)

    # ---- exploratory (95 %, unadjusted) ----
    tau = sets["sev"]["meta"]["tau"]; fast = tau == 0.02
    lines += ["", "## Exploratory (95 % intervals, unadjusted)", "", "Every hypothesis on other outcomes:", "",
              "| ID | A vs B | post-switch residual, 20 ms ramps, A - B [dB] | transmitted power, interpolation [dB] | J extrapolation [dB] |",
              "|---|---|---|---|---|"]
    for hid, A, B, kind in HYP:
        ex = dict(switch20=boot(E[f"sev|{A}|switch_db"][:, fast], E[f"sev|{B}|switch_db"][:, fast], "diff", alpha=0.05, n=20_000, seed=34),
                  power=boot(E[f"interp|{A}|rms_N"] ** 2, E[f"interp|{B}|rms_N"] ** 2, "ratio", alpha=0.05, n=20_000, seed=35),
                  J_extrap=boot(E[f"extrap|{A}|J"], E[f"extrap|{B}|J"], "ratio", alpha=0.05, n=20_000, seed=36))
        S[f"expl_hyp|{hid}"] = ex
        lines.append(f"| {hid} | {NAMES[A]} vs {NAMES[B]} | {fmt(ex['switch20'])} | {fmt(ex['power'])} | {fmt(ex['J_extrap'])} |")
    lines += ["", "Per controller:", "",
              "| Controller | J interp | J extrap | RMS interp [N] | vs fixed: J interp | vs fixed: post-switch 20 ms | steady | "
              "post-switch 20/50/100/200 ms | start-up | J +1 / +2 ms | seeds worse than passive (interp/extrap/+2 ms) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in NAMES:
        row = dict(J_interp=10 * np.log10(np.mean(E[f"interp|{n}|J"])), J_extrap=10 * np.log10(np.mean(E[f"extrap|{n}|J"])),
                   rms=float(np.mean(E[f"interp|{n}|rms_N"])),
                   per_seed_J_interp_db=[float(x) for x in 10 * np.log10(E[f"interp|{n}|J"].mean(1))],
                   vs_fixed=boot(E[f"interp|{n}|J"], E["interp|fixed|J"], "ratio", alpha=0.05, n=20_000, seed=32) if n != "fixed" else None,
                   vs_fixed_switch=boot(E[f"sev|{n}|switch_db"][:, fast], E["sev|fixed|switch_db"][:, fast], "diff", alpha=0.05,
                                        n=20_000, seed=33) if n != "fixed" else None,
                   steady=float(np.nanmean(E[f"interp|{n}|steady_db"])),
                   switch={str(t): float(np.nanmean(E[f"sev|{n}|switch_db"][:, tau == t])) for t in sorted(set(tau))},
                   startup=float(np.mean(E[f"interp|{n}|startup_db"])),
                   delay={d: 10 * np.log10(np.mean(E[f"interp_delay{d}ms|{n}|J"])) for d in DELAYS_MS},
                   worse_than_passive={c: int((10 * np.log10((E[f"{c}|{n}|rms_N"] ** 2).mean(1) / (E[f"{c}|{n}|rms_passive_N"] ** 2).mean(1))
                                               > BAND).sum()) for c in ("interp", "extrap", "interp_delay2ms")},
                   # mean transmitted power above the passive mount's by more than 0.01 dB (a zero-action policy is
                   # the passive mount up to rounding, about 1e-13 N^2)
                   projection_or_resets={c: int(np.nansum(E[f"{c}|{n}|wd"])) for c in ("interp", "extrap", "sev")})
        S[f"expl|{n}"] = row
        lines.append(f"| {NAMES[n]} | {row['J_interp']:.2f} | {row['J_extrap']:.2f} | {row['rms']:.2f} | "
                     f"{fmt(row['vs_fixed']) if row['vs_fixed'] else '—'} | {fmt(row['vs_fixed_switch']) if row['vs_fixed_switch'] else '—'} | "
                     f"{row['steady']:.2f} | " + "/".join(f"{v:.2f}" for v in row["switch"].values()) + f" | {row['startup']:.2f} | "
                     + " / ".join(f"{v:.2f}" for v in row["delay"].values()) + " | "
                     + "/".join(str(v) for v in row["worse_than_passive"].values()) + " |")
    json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[-(len(NAMES) + 4):]))
    print("fresh4 evaluation written to", OUT)
