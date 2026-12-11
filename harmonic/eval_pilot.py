"""Pilot evaluation (development, exploratory): learned coefficient laws (10 seeds per arm) against IMC + memory, IMC,
best fixed-step FxLMS and the archived FxLMS supervisors (ETS, PPO) on the earlier test banks (already public).
Paper summary: 10 log10(mean J_A / mean J_B), paired bootstrap (profiles jointly, seeds independently), 100k resamples.
  python3 harmonic/eval_pilot.py [--dir results_ext/pilot]"""
import argparse, glob, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts"), os.path.join(ROOT, "harmonic", "dev")]
from _common import *                                          # noqa: E402  CFG, test_sets, run_fxlms, run_direct, DIRECT ...
from mount.opt import boot_ratio_db                            # noqa: E402
from harmonic.policy import Law, make_sim, warm_law, ARMS      # noqa: E402
from harmonic.ppo import PolicyN                               # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.join(ROOT, "results_ext", "pilot"))
args = ap.parse_args()


class Policies:
    """One deterministic policy per copy of the profile set (copy p = slice p*K:(p+1)*K)."""
    def __init__(self, arm, pols, K):
        self.law, self.pols, self.K = Law(arm, CFG), pols, K

    def __call__(self, sim, m):
        o = self.law.obs(m)
        a = np.concatenate([p(o[i * self.K:(i + 1) * self.K]) for i, p in enumerate(self.pols)])
        return self.law(sim, m, a)


def run_arm(arm, prof, seed, pols):
    s = make_sim(arm, CFG, prof, rep=len(pols), noise_seed=seed, tau_e=TAU_E)
    out = rollout_direct(s, Policies(arm, pols, prof["K"]), warm=warm_law(arm, CFG))
    return {k: v.reshape(len(pols), -1) for k, v in metrics(s, out).items()}


pols = {arm: [PolicyN.load(p) for p in sorted(glob.glob(os.path.join(args.dir, "policies", f"{arm}_*.npz")),
                                                key=lambda q: int(q.rsplit("_", 1)[1][:-4]))] for arm in ARMS}
pols = {a: p for a, p in pols.items() if p}
banks = {k: v for k, v in test_sets().items() if k in ("interp", "extrap", "sev")}
res, lines, store = {}, [], {}
for bn, prof in banks.items():
    r = {"FxLMS fixed": run_fxlms(prof, TEST_SEED, "fixed"), "ETS (FxLMS sup.)": run_fxlms(prof, TEST_SEED, "ets"),
         "PPO (FxLMS sup.)": run_fxlms(prof, TEST_SEED, "ppo"), "IMC": run_direct(prof, TEST_SEED, DIRECT["IMC"]()),
         "IMC+memory": run_direct(prof, TEST_SEED, DIRECT["IMC+memory"]())}
    for arm, P in pols.items():
        r[f"RL {arm} ({len(P)} seeds)"] = run_arm(arm, prof, TEST_SEED, P)
    res[bn] = r
    for n, m in r.items():
        for q in ("J", "switch_db", "steady_db"):
            store[f"{bn}|{n}|{q}"] = m[q]
    lines += [f"### {bn} ({prof['K']} profiles)", "",
              "| Controller | J [dB] | vs FxLMS fixed | vs IMC+memory | vs PPO (FxLMS sup.) | steady [dB] | post-switch [dB] |",
              "|---|---|---|---|---|---|---|"]
    for n, m in r.items():
        cell = lambda ref: "—" if n == ref else "{:+.2f} [{:+.2f}, {:+.2f}]".format(*boot_ratio_db(m["J"], r[ref]["J"])[:3])
        lines.append(f"| {n} | {10*np.log10(m['J'].mean()):.2f} | {cell('FxLMS fixed')} | {cell('IMC+memory')} | {cell('PPO (FxLMS sup.)')}"
                     f" | {np.nanmean(m['steady_db']):.2f} | {np.nanmean(m['switch_db']):.2f} |")
    if bn == "sev":
        tau = prof["meta"]["tau"]
        lines += ["", "Post-switch residual by ramp time (dB): " + "; ".join(
            f"{n}: " + "/".join(f"{np.mean(m['switch_db'][:, tau == t]):.2f}" for t in sorted(set(tau))) for n, m in r.items())]
    lines.append("")
    print("\n".join(lines[-(len(r) + 6):]), flush=True)
np.savez(os.path.join(args.dir, "pilot_eval.npz"), **store)
open(os.path.join(args.dir, "pilot_eval.md"), "w").write("\n".join(lines) + "\n")
