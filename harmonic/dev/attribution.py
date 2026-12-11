"""EXPLORATORY attribution replay (severity set, existing controllers, no retraining).
Four variants of the same profiles and noise: the 4->2 switch ramps both order amplitudes (as in the study), only order 1,
only order 2, or neither. The mode command, switch times and every random draw are identical in all four.
Outcome: paired post-switch gap (dB) of PPO and ETS against the best fixed step, by ramp time."""
import os, sys, types, json
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import *                                      # CFG, RES, TEST_SEED, N_SEV, Fixed, Schedule, Policies, load_json
import mount.profiles as MP
from mount.rl import Pol
from mount.sim import Sim, metrics, rollout
import glob

src = open(MP.__file__).read()
old1, old2 = "    A1 = 10.0 + m * (a1_2 - 10.0)\n", "    A2 = a2_4 + m * (a2_2 - a2_4)\n"
assert src.count(old1) == 1 and src.count(old2) == 1
src = src.replace(old1, "    A1 = 10.0 + (1 not in HOLD) * m * (a1_2 - 10.0)\n").replace(old2, "    A2 = a2_4 + (2 not in HOLD) * m * (a2_2 - a2_4)\n")
def variant(hold):
    mod = types.ModuleType("prof_variant"); mod.__dict__["HOLD"] = set(hold); mod.__dict__["__file__"] = MP.__file__
    exec(compile(src, MP.__file__, "exec"), mod.__dict__)
    return mod.make_profiles(CFG, N_SEV, "test_sev", TEST_SEED + 2)

E = np.load(os.path.join(RES, "eval.npz"))
base = load_json("baselines.json")
mu_J, ets_p = base["fixed"]["mu_J"], np.array(base["ets"]["params"])
P = [Pol.load(p) for p in sorted(glob.glob(os.path.join(RES, "policies", "ppo_[0-9].npz")))]
orig = make_profiles(CFG, N_SEV, "test_sev", TEST_SEED + 2)

def run(prof, ctrl, n):
    sim = Sim(CFG, prof, rep=n, noise_seed=TEST_SEED)
    return {k: v.reshape(n, prof["K"]) for k, v in metrics(sim, rollout(sim, ctrl)).items()}

CASES = {"both orders switch (study)": (), "order 1 only": (2,), "order 2 only": (1,), "neither": (1, 2)}
rng = np.random.default_rng(0)
def boot(d, nb=20000):                                    # d: (seeds, profiles); resample seeds and profiles jointly
    S, K = d.shape
    si, pi = rng.integers(0, S, (nb, S)), rng.integers(0, K, (nb, K))
    m = np.array([d[si[b]][:, pi[b]].mean() for b in range(nb)])
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)
res, per = {}, {}
tau = orig["meta"]["tau"]
OUTD = os.path.join(ROOT, "results_ext", "dev"); os.makedirs(OUTD, exist_ok=True)
for name, hold in CASES.items():
    prof = variant(hold)
    if not hold:                                          # the unmodified variant must reproduce the study exactly
        assert np.array_equal(prof["F"], orig["F"])
    fx, et, pp = run(prof, Fixed(np.full(prof["K"], mu_J)), 1), run(prof, Schedule(np.repeat(ets_p, prof["K"], 0)), len(ets_p)), run(prof, Policies(P), len(P))
    if not hold:
        for k, m in (("fixed_J", fx), ("ets", et), ("ppo", pp)):
            assert np.allclose(m["switch_db"], E[f"sev|{k}|switch_db"], rtol=1e-6, atol=1e-9), k
    for lab, m in (("fixed", fx), ("ETS", et), ("PPO", pp)):
        per[f"{name}|{lab}|switch_db"] = m["switch_db"]
    win = prof["post"][CFG.pre:]
    res[name] = dict(passive_rms=float(np.sqrt((Sim(CFG, prof, noise_seed=TEST_SEED).Pd[CFG.pre:] * win).sum() / win.sum())))
    for lab, m in (("PPO", pp), ("ETS", et)):
        for tsel, tl in ((tau == 0.02, "20 ms"), (tau == 0.2, "200 ms"), (np.ones_like(tau, bool), "all")):
            d = m["switch_db"][:, tsel] - fx["switch_db"][:, tsel]
            res[name][f"{lab} {tl}"] = boot(d)
    res[name]["fixed abs 20ms"] = float(np.mean(fx["switch_db"][:, tau == 0.02]))
    print(name, json.dumps({k: (np.round(v, 2).tolist() if not isinstance(v, float) else round(v, 1)) for k, v in res[name].items()}), flush=True)
json.dump({k: {kk: (list(map(float, vv)) if not isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in res.items()},
          open(os.path.join(OUTD, "attribution.json"), "w"), indent=1)
np.savez(os.path.join(OUTD, "attribution_per_profile.npz"), tau=tau, **per)
