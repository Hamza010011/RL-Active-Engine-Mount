"""Development (exploratory): tune the inverse-model controller (tau_e, alpha; lam_e = cfg.lam) on TRAINING profiles,
then compare with best fixed-step FxLMS on validation and on the (already used) severity bank."""
import os, sys, time, json
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import *
from harmonic.direct import DirectSim, InverseModel, rollout_direct, metrics
from mount.sim import Fixed
base = load_json("baselines.json"); mu_J = base["fixed"]["mu_J"]
tr = make_profiles(CFG, 64, "train", 90001)
TAUS, ALPHAS = (0.015, 0.025, 0.04, 0.06, 0.09), (0.15, 0.25, 0.35, 0.5, 0.7, 0.9)
res = {}
t0 = time.time()
for te in TAUS:
    sim = DirectSim(CFG, tr, rep=len(ALPHAS), noise_seed=777, tau_e=te)
    al = np.repeat(np.array(ALPHAS), tr["K"])[:, None]
    ctrl = InverseModel(al, CFG.lam)
    met = metrics(sim, rollout_direct(sim, ctrl, warm=InverseModel(0.5, CFG.lam)))
    J = met["J"].reshape(len(ALPHAS), -1).mean(1)
    for a, j in zip(ALPHAS, J): res[(te, a)] = float(j)
    print(f"tau_e={te}: " + " ".join(f"a={a}:{10*np.log10(j):.2f}dB" for a, j in zip(ALPHAS, J)), f"({time.time()-t0:.0f}s)", flush=True)
best = min(res, key=res.get); print("best (tau_e, alpha):", best, f"{10*np.log10(res[best]):.2f} dB")
json.dump(dict(best=best, grid={f"{k[0]}|{k[1]}": v for k, v in res.items()}), open("tune_inverse.json", "w"), indent=1)
