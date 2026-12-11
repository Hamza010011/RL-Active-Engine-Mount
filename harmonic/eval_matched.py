"""Exploratory evaluation of the budget-matched rerun (harmonic/train_matched.py) on the public and the fresh (plan 3)
interpolation banks: transmitted RMS and J of each arm with {3M interactions, best validation checkpoint} (the pilot
policies), {501,600, best} and {501,600, final}, against fixed-step FxLMS and IMC + memory. 95 % percentile bootstrap,
profiles jointly, seeds independently (different training runs), 20,000 resamples. Also lists the validation J of the
3M runs at their final step (only the best 3M checkpoint was saved).
  python3 harmonic/eval_matched.py"""
import glob, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts"), os.path.join(ROOT, "harmonic", "dev")]
from _common import *                                          # noqa
from harmonic.policy import Law, make_sim, warm_law
from harmonic.ppo import PolicyN
from harmonic.direct import IMCMemory
import importlib.util
spec = importlib.util.spec_from_file_location("f3", os.path.join(ROOT, "harmonic", "fresh3.py")); f3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(f3)
OUT = os.path.join(ROOT, "results_ext", "matched")
fm = json.load(open(os.path.join(ROOT, "harmonic", "dev", "fit_memory.json")))
f = lambda r: "{:+.3f} [{:+.3f}, {:+.3f}]".format(*r[:3])


class Pols:
    def __init__(s, arm, pols, K): s.law, s.pols, s.K = Law(arm, CFG), pols, K
    def __call__(s, sim, m):
        o = s.law.obs(m); return s.law(sim, m, np.concatenate([p(o[i*s.K:(i+1)*s.K]) for i, p in enumerate(s.pols)]))


def run(arm, ctrl, n, prof, seed):
    s = make_sim(arm, CFG, prof, rep=n, noise_seed=seed, tau_e=TAU_E)
    m = metrics(s, rollout_direct(s, ctrl, warm=warm_law(arm, CFG)))
    return {k: m[k].reshape(n, -1) for k in ("rms_N", "J", "rms_passive_N")}


def load(pattern):
    return [PolicyN.load(p) for p in sorted(glob.glob(pattern), key=lambda q: int(os.path.basename(q).split("_")[1].split(".")[0]))]


VARIANTS = {"3M, best (pilot)": lambda a: load(f"{ROOT}/results_ext/pilot/policies/{a}_[0-9].npz"),
            "0.5M, best": lambda a: load(f"{OUT}/policies/{a}_[0-9]_best.npz"),
            "0.5M, final": lambda a: load(f"{OUT}/policies/{a}_[0-9]_final.npz")}
banks = dict(public=(test_sets()["interp"], TEST_SEED), fresh=(make_profiles(CFG, 64, "test_interp", 60001), 60001))
lines, store = ["# Budget-matched rerun (exploratory)", "",
    "Counted interactions = policy decisions during training. PPO scratch and PPO (FxLMS supervision) count only decisions "
    "after the conventional warm-up (IMC, resp. FxLMS at the common step), 16 x 275 per rollout: 501,600 = 114 rollouts. "
    "PPO model-free counts its own start-up too, 16 x 375 per rollout: 504,000 = 84 rollouts (369,600 after the first 2 s). "
    "Rows '0.5M': 501,600 interactions for scratch, 504,000 for model-free. "
    "The learning rate decays linearly over the requested budget, so a shorter budget also compresses the schedule; "
    "hyper-parameters are those selected at 1,000,000 interactions. 95 % paired bootstrap, profiles jointly, seeds independently.", ""], {}
for bn, (prof, seed) in banks.items():
    R = {"FxLMS, fixed step": run_fxlms(prof, seed, "fixed"), "PPO (FxLMS supervision)": run_fxlms(prof, seed, "ppo"),
         "IMC + memory": run("residual", IMCMemory(fm["alpha"], CFG.lam, fm["p"]), 1, prof, seed)}
    for arm in ("scratch", "modelfree"):
        for v, ld in VARIANTS.items():
            P = ld(arm); assert len(P) == 10, (arm, v, len(P))
            R[f"PPO {arm}, {v}"] = run(arm, Pols(arm, P, prof["K"]), 10, prof, seed)
    fx = R["FxLMS, fixed step"]
    lines += [f"## {bn} interpolation bank (64 profiles); passive RMS {fx['rms_passive_N'].mean():.2f} N", "",
              "| Controller | RMS [N] | J [dB] | RMS - fixed FxLMS [N] | RMS - same arm at 3M, best [N] | RMS - PPO (FxLMS sup.) [N] "
              "| J vs PPO (FxLMS sup.) [dB] |", "|---|---|---|---|---|---|---|"]
    sup = R["PPO (FxLMS supervision)"]
    for n, m in R.items():
        ref = R.get(n.split(",")[0] + ", 3M, best (pilot)") if n.startswith("PPO") else None
        lines.append(f"| {n} | {m['rms_N'].mean():.3f} | {10*np.log10(m['J'].mean()):.2f} | "
                     + ("—" if n.startswith("FxLMS") else f(f3.boot(m["rms_N"], fx["rms_N"], "diff", alpha=0.05, n=20_000, seed=51))) + " | "
                     + ("—" if ref is None or ref is m else f(f3.boot(m["rms_N"], ref["rms_N"], "diff", alpha=0.05, n=20_000, seed=52))) + " | "
                     + ("—" if m is sup else f(f3.boot(m["rms_N"], sup["rms_N"], "diff", alpha=0.05, n=20_000, seed=53))) + " | "
                     + ("—" if m is sup else f(f3.boot(m["J"], sup["J"], "ratio", alpha=0.05, n=20_000, seed=54))) + " |")
        for k in ("rms_N", "J", "rms_passive_N"):
            store[f"{bn}|{n}|{k}"] = m[k]
    lines.append("")
    print("\n".join(lines[-(len(R) + 4):]), flush=True)
lines += ["## Validation J of the 3M pilot runs: best checkpoint vs final step [dB]", ""]
for arm in ("scratch", "modelfree"):
    c = [json.load(open(p)) for p in sorted(glob.glob(f"{ROOT}/results_ext/pilot/{arm}_[0-9].json"))]
    lines.append(f"- {arm}: best " + ", ".join(f"{10*np.log10(d['best']):.2f}" for d in c) + "; final "
                 + ", ".join(f"{10*np.log10(d['curve'][-1][1]):.2f}" for d in c))
lines += ["", "## Learning-rate schedule at equal budget (validation J, dB, mean over seeds of per-seed dB)", "",
          "The 3M runs were scored at exactly the matched step count (501,600 scratch, 504,000 model-free) with their slow "
          "schedule; the matched runs end there with a fully decayed schedule. Same seeds, environment draws and hyper-parameters.", ""]
for arm in ("scratch", "modelfree"):
    at, fin = [], []
    for s in range(10):
        P = json.load(open(f"{ROOT}/results_ext/pilot/{arm}_{s}.json")); M = json.load(open(f"{OUT}/{arm}_{s}.json"))
        at.append(10 * np.log10(dict((int(n), v) for n, v in P["curve"])[M["steps"]])); fin.append(10 * np.log10(M["final"]))
    lines.append(f"- {arm}: 3M run at that step {np.mean(at):.2f} (per seed " + ", ".join(f"{x:.2f}" for x in at)
                 + f"); matched run final {np.mean(fin):.2f} (" + ", ".join(f"{x:.2f}" for x in fin) + ")")
print("\n".join(lines[-12:]))
np.savez(os.path.join(OUT, "eval_matched.npz"), **store)
open(os.path.join(OUT, "eval_matched.md"), "w").write("\n".join(lines) + "\n")
