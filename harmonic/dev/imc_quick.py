import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import *
from harmonic.direct import DirectSim, InverseModel, IMC, IMCMemory, rollout_direct, metrics
from mount.sim import Sim, Fixed, rollout
mu_J = load_json("baselines.json")["fixed"]["mu_J"]
tr = make_profiles(CFG, 64, "train", 90001)
AL = (0.2, 0.35, 0.5, 0.7, 0.85, 1.0)
for te in (0.025, 0.04, 0.06):
    sim = DirectSim(CFG, tr, rep=len(AL), noise_seed=777, tau_e=te)
    J = metrics(sim, rollout_direct(sim, IMC(np.repeat(np.array(AL), tr["K"])[:, None], CFG.lam), warm=IMC(0.5, CFG.lam)))["J"].reshape(len(AL), -1).mean(1)
    print(f"IMC train tau_e={te}: " + " ".join(f"a={a}:{10*np.log10(j):.2f}" for a, j in zip(AL, J)), flush=True)
