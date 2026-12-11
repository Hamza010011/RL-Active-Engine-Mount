"""Exploratory, public interpolation bank: share of the excess block cost of each learned arm over IMC + memory
that falls in post-switch, steady and other blocks (windows of mount.sim.metrics)."""
import glob, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts"), os.path.join(ROOT, "harmonic", "dev")]
from _common import *                                          # noqa
from harmonic.policy import Law, make_sim, warm_law, ARMS
from harmonic.ppo import PolicyN

class Pols:
    def __init__(s, arm, pols, K): s.law, s.pols, s.K = Law(arm, CFG), pols, K
    def __call__(s, sim, m):
        o = s.law.obs(m); return s.law(sim, m, np.concatenate([p(o[i*s.K:(i+1)*s.K]) for i, p in enumerate(s.pols)]))

prof = test_sets()["interp"]; K = prof["K"]
def run(arm, ctrl, n):
    s = make_sim(arm, CFG, prof, rep=n, noise_seed=TEST_SEED, tau_e=TAU_E)
    out = rollout_direct(s, ctrl, warm=warm_law(arm, CFG))
    pre, i = CFG.pre, s.idx
    masks = {w: prof[w][pre:, i] for w in ("post", "steady", "ramp")}
    return out["cost"], masks, s
from harmonic.direct import IMCMemory
import json
fm = json.load(open(os.path.join(ROOT, "harmonic", "dev", "fit_memory.json")))
cB, mB, _ = run("residual", IMCMemory(fm["alpha"], CFG.lam, fm["p"]), 1)
base = cB.reshape(cB.shape[0], 1, K)
for arm in ARMS:
    P = [PolicyN.load(p) for p in sorted(glob.glob(f"{ROOT}/results_ext/pilot/policies/{arm}_*.npz"), key=lambda q: int(q.rsplit('_',1)[1][:-4]))]
    cA, mA, s = run(arm, Pols(arm, P, K), len(P))
    A = cA.reshape(cA.shape[0], len(P), K)
    ex = A - base                                              # (T, seeds, K)
    post, steady = mA["post"].reshape(ex.shape), mA["steady"].reshape(ex.shape)
    other = ~post & ~steady
    tot = ex.sum()
    print(f"{arm:9s} J ratio {10*np.log10(A.mean()/base.mean()):+.3f} dB | excess share post {ex[post].sum()/tot:5.1%} steady {ex[steady].sum()/tot:5.1%} "
          f"other {ex[other].sum()/tot:5.1%} | overlap post&steady {int((post&steady).sum())} | block shares post {post.mean():.1%} steady {steady.mean():.1%}")
