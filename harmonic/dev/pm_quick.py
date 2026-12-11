import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import *
from harmonic.direct import DirectSim, InverseModel, PhaseMemory, rollout_direct, metrics
from mount.sim import Sim, Fixed, rollout
mu_J = load_json("baselines.json")["fixed"]["mu_J"]
sev = test_sets()["sev"]; tau = sev["meta"]["tau"]
s1 = Sim(CFG, sev, noise_seed=TEST_SEED); fx = metrics(s1, rollout(s1, Fixed(mu_J)))["switch_db"]
W = InverseModel(0.5, CFG.lam)
# heuristic ratios from the generator: 4->2 order 1 x25 (10 N -> 100..400 N), order 2 x0.7; 2->4 the inverses
for tau_s in (0.02, 0.06, 0.11):
    pm = PhaseMemory(0.25, CFG.lam, (25, tau_s, 0.7, tau_s, 0.05, tau_s, 1.43, tau_s))
    s2 = DirectSim(CFG, sev, noise_seed=TEST_SEED, tau_e=0.04)
    sw = metrics(s2, rollout_direct(s2, pm, warm=W))["switch_db"]
    print(f"tau_s={tau_s}: " + "  ".join(f"{int(t*1000)}ms {sw[tau==t].mean():6.2f} ({np.mean(sw[tau==t]-fx[tau==t]):+.2f} vs FxLMS)" for t in sorted(set(tau))), flush=True)
