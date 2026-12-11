"""Clairvoyant reference: per-profile open-loop step-size sequence (one value per 100 ms), optimised by
the cross-entropy method with full knowledge of the profile and noise. Started from the trajectory of the
tuned schedule, so it bounds from above what schedule-like supervisors of mu leave on the table."""
import time
import numpy as np
from common import *
from mount.opt import cem
from mount.sim import Sim, rollout

HOLD = 5
base = load_json("baselines.json")
nk = (CFG.nb - CFG.pre) // HOLD
lo, hi = np.full(nk, np.log10(CFG.mu_min)), np.full(nk, np.log10(CFG.mu_max))
res = {}
for name in ("o_interp", "o_extrap"):
    t0 = time.time()
    prof = test_sets()[name]
    K = prof["K"]
    sim = Sim(CFG, prof, noise_seed=TEST_SEED)                     # start: schedule (seed 0) trajectory per knot
    x0 = np.log10(rollout(sim, Schedule(base["ets"]["params"][0]))["mu"]).reshape(nk, HOLD, K).mean(1).T

    def f(X):                                                      # X (pop, K, nk) -> J (pop, K)
        P = X.shape[0]
        lg = X.transpose(2, 0, 1).reshape(nk, P * K)
        return evaluate(CFG, prof, OpenLoop(lg, HOLD), rep=P, noise_seed=TEST_SEED)[0]["J"].reshape(P, K)

    x, J = cem(f, x0, 0.25, lo, hi, pop=64, iters=4 if QUICK else 120, groups=K, seed=0)
    res[name], res[name + "_J"] = x.T, J                           # (nk, K) log10 mu
    print(name, "oracle mean J %.4f   (%.0f s)" % (J.mean(), time.time() - t0), flush=True)
np.savez(os.path.join(RES, "oracle.npz"), **res)
