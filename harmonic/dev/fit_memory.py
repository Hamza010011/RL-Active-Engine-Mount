"""Development: fit IMC + phase memory (9 memory parameters + alpha) by CEM on training profiles (J), estimator frozen."""
import os, sys, time, json
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import *
from mount.opt import cem
from harmonic.direct import DirectSim, IMC, IMCMemory, rollout_direct, metrics
TE = 0.04
tr = make_profiles(CFG, 64, "train", 90011)
POP = 32
sim = DirectSim(CFG, tr, rep=POP, noise_seed=778, tau_e=TE)
#        lnR1u  lnt1u   lnR2u lnt2u   lnR1d  lnt1d  lnR2d lnt2d  L    alpha
LO = np.array([0.0, np.log(.005), np.log(.3), np.log(.005), np.log(.01), np.log(.005), np.log(.5), np.log(.005), 0.0, 0.2])
HI = np.array([np.log(60), np.log(.3), np.log(2), np.log(.3), 0.0, np.log(.3), np.log(3), np.log(.3), 0.15, 1.0])
X0 = np.array([np.log(20), np.log(.08), np.log(.7), np.log(.08), np.log(.06), np.log(.08), np.log(1.4), np.log(.08), 0.04, 0.5])
def unpack(X):
    P = np.exp(X[:, :8]); return np.concatenate([P, X[:, 8:9]], 1), X[:, 9]
t0 = time.time()
def f(X):
    P, al = unpack(X[:, 0, :])
    ctrl = IMCMemory(np.repeat(al, tr["K"])[:, None], CFG.lam, np.repeat(P, tr["K"], 0))
    J = metrics(sim, rollout_direct(sim, ctrl, warm=IMC(0.5, CFG.lam)))["J"].reshape(POP, -1).mean(1)
    return J[:, None]
cb = lambda it, mean: print(f"it {it:2d}  mean alpha {mean[0,9]:.2f} R1u {np.exp(mean[0,0]):.1f} t1u {np.exp(mean[0,1])*1000:.0f}ms L {mean[0,8]*1000:.0f}ms ({time.time()-t0:.0f}s)", flush=True)
best, bf = cem(f, X0, (HI - LO) / 4, LO, HI, pop=POP, iters=20, seed=1, callback=cb)
P, al = unpack(best[None, 0]); print("best J", 10*np.log10(bf[0]), "dB; params", np.round(P[0], 4).tolist(), "alpha", round(float(al[0]), 3))
json.dump(dict(p=P[0].tolist(), alpha=float(al[0]), J=float(bf[0])), open(os.environ.get("FIT_OUT", "fit_memory.json"), "w"), indent=1)
