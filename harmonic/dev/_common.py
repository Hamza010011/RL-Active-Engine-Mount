"""Shared setup of the development scripts: paths, archived controllers, fitted direct controllers."""
import glob, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import *                                          # noqa: E402,F401  CFG, RES, val_set, test_sets, seeds ...
from mount.rl import Pol                                      # noqa: E402
from mount.sim import Sim, Fixed, Schedule, Policies, rollout  # noqa: E402,F401
from harmonic.direct import DirectSim, IMC, IMCMemory, InverseModel, rollout_direct, metrics  # noqa: E402,F401
OUT = os.path.join(ROOT, "results_ext", "dev")
os.makedirs(OUT, exist_ok=True)
TAU_E = 0.04                                                  # best estimator time constant on the development grid for J
BASE = load_json("baselines.json")
MU_J, ETS_P = BASE["fixed"]["mu_J"], np.array(BASE["ets"]["params"])
PPO = [Pol.load(p) for p in sorted(glob.glob(os.path.join(RES, "policies", "ppo_[0-9].npz")))]
FM = json.load(open(os.path.join(ROOT, "harmonic", "dev", "fit_memory.json")))
WARM = IMC(0.5, CFG.lam)                                      # shared warm-up law of the direct controllers
DIRECT = {"IMC": lambda: IMC(0.5, CFG.lam), "IMC+memory": lambda: IMCMemory(FM["alpha"], CFG.lam, FM["p"]),
          "inverse (residual)": lambda: InverseModel(0.25, CFG.lam)}


def run_fxlms(prof, seed, which, **kw):
    """Per-profile metrics of archived FxLMS supervisors; arrays reshaped to (copies, K)."""
    K = prof["K"]
    if which == "fixed":
        s = Sim(CFG, prof, noise_seed=seed, **kw); m = metrics(s, rollout(s, Fixed(MU_J)))
    elif which == "ets":
        s = Sim(CFG, prof, rep=len(ETS_P), noise_seed=seed, **kw); m = metrics(s, rollout(s, Schedule(np.repeat(ETS_P, K, 0))))
    else:
        s = Sim(CFG, prof, rep=len(PPO), noise_seed=seed, **kw); m = metrics(s, rollout(s, Policies(PPO)))
    return {k: v.reshape(-1, K) for k, v in m.items()}


def run_direct(prof, seed, ctrl, **kw):
    s = DirectSim(CFG, prof, noise_seed=seed, tau_e=kw.pop("tau_e", TAU_E), **kw)
    return {k: v.reshape(-1, prof["K"]) for k, v in metrics(s, rollout_direct(s, ctrl, warm=WARM)).items()}
