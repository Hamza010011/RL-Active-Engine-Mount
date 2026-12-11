import os, sys, json
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import *
from harmonic.direct import DirectSim, IMC, IMCMemory, rollout_direct, metrics
from mount.sim import Sim, Fixed, Schedule, Policies, rollout
from mount.rl import Pol
import glob
base = load_json("baselines.json"); mu_J = base["fixed"]["mu_J"]; ets_p = np.array(base["ets"]["params"])
fm = json.load(open("fit_memory.json"))
P = [Pol.load(p) for p in sorted(glob.glob(os.path.join(RES, "policies", "ppo_[0-9].npz")))]
W = IMC(0.5, CFG.lam)
ctrls = {"IMC": IMC(0.5, CFG.lam), "IMC+memory": IMCMemory(fm["alpha"], CFG.lam, fm["p"])}
for name, prof, seed in (("validation", val_set(), VAL_SEED), ("severity (old bank)", test_sets()["sev"], TEST_SEED)):
    K = prof["K"]; res = {}
    s = Sim(CFG, prof, noise_seed=seed); res["FxLMS fixed"] = metrics(s, rollout(s, Fixed(mu_J)))
    s = Sim(CFG, prof, rep=len(ets_p), noise_seed=seed); res["ETS (10 fits)"] = metrics(s, rollout(s, Schedule(np.repeat(ets_p, K, 0))))
    s = Sim(CFG, prof, rep=len(P), noise_seed=seed); res["PPO (10 seeds)"] = metrics(s, rollout(s, Policies(P)))
    for c, ctrl in ctrls.items():
        s = DirectSim(CFG, prof, noise_seed=seed, tau_e=0.04); res[c] = metrics(s, rollout_direct(s, ctrl, warm=W))
    ref = res["FxLMS fixed"]
    print(f"== {name}  (paired vs FxLMS fixed, dB; per-profile means)")
    for c, m in res.items():
        J = m["J"].reshape(-1, K); line = f"  {c:15s} J {10*np.log10(J.mean()):6.2f} ({np.mean(10*np.log10(J/ref['J'][None])):+.2f})"
        for q in ("steady_db", "switch_db"):
            a = m[q].reshape(-1, K); ok = np.isfinite(ref[q])
            line += f" | {q[:-3]} {np.nanmean(a[:, ok]):6.2f} ({np.nanmean(a[:, ok] - ref[q][None, ok]):+.2f})"
        if prof["split"] == "test_sev":
            tau = prof["meta"]["tau"]
            line += " | post by ramp " + " ".join(f"{int(t*1000)}:{np.mean(m['switch_db'].reshape(-1,K)[:, tau==t]):.2f}" for t in sorted(set(tau)))
        print(line, flush=True)
