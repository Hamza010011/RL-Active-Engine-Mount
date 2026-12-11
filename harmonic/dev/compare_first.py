"""Development (exploratory): tuned inverse-model controller vs best fixed-step FxLMS, same profiles and noise."""
import os, sys, json
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import *
from harmonic.direct import DirectSim, InverseModel, rollout_direct, metrics
from mount.sim import Sim, Fixed, rollout
base = load_json("baselines.json"); mu_J = base["fixed"]["mu_J"]
E = np.load(os.path.join(RES, "eval.npz"))
TE, AL = 0.04, 0.25
db = lambda x: 10 * np.log10(np.mean(x))
for name, prof, seed in (("validation", val_set(), VAL_SEED), ("severity (old bank)", test_sets()["sev"], TEST_SEED)):
    s1 = Sim(CFG, prof, noise_seed=seed); m1 = metrics(s1, rollout(s1, Fixed(mu_J)))
    s2 = DirectSim(CFG, prof, noise_seed=seed, tau_e=TE); m2 = metrics(s2, rollout_direct(s2, InverseModel(AL, CFG.lam), warm=InverseModel(0.5, CFG.lam)))
    print(f"== {name}: J  FxLMS {db(m1['J']):.2f} dB | inverse model {db(m2['J']):.2f} dB | paired {np.mean(10*np.log10(m2['J']/m1['J'])):+.2f} dB")
    for q in ("steady_db", "runup_db", "switch_db"):
        a, b = m1[q], m2[q]; ok = np.isfinite(a) & np.isfinite(b)
        print(f"   {q:10s} FxLMS {np.mean(a[ok]):6.2f}  inverse {np.mean(b[ok]):6.2f}  paired diff {np.mean(b[ok]-a[ok]):+.2f} dB")
    if "meta" in prof and prof["split"] == "test_sev":
        tau = prof["meta"]["tau"]
        for t in sorted(set(tau)):
            sel = tau == t
            print(f"   post-switch after {int(t*1000):3d} ms ramps: FxLMS {m1['switch_db'][sel].mean():6.2f}  inverse {m2['switch_db'][sel].mean():6.2f}"
                  f"  diff {np.mean(m2['switch_db'][sel]-m1['switch_db'][sel]):+.2f}  | PPO (archived) {E['sev|ppo|switch_db'][:, sel].mean():6.2f}"
                  f"  ETS {E['sev|ets|switch_db'][:, sel].mean():6.2f}")
        print(f"   effort RMS N: FxLMS {m1['effort_N'].mean():.0f}  inverse {m2['effort_N'].mean():.0f}; projections (block count) {m2['wd'].sum():.0f}")
