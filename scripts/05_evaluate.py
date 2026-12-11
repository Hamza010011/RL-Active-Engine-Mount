"""Final evaluation on the held-out sets, the stress tests and the ablations. Writes results/eval.npz with
keys '<condition>|<controller>|<metric>' -> array (n_seeds, n_profiles), and block traces for the figures."""
import glob, time
import numpy as np
from common import *
from mount.rl import Pol
from mount.sim import Sim, metrics, rollout

base = load_json("baselines.json")
import sys
CORE_ONLY = "--core-only" in sys.argv            # published-damping study: test sets only, no oracle/warning/stress
orc = np.load(os.path.join(RES, "oracle.npz")) if not CORE_ONLY else {}
pols = lambda name: [Pol.load(p) for p in sorted(glob.glob(os.path.join(RES, "policies", f"{name}_[0-9].npz")))]
RL = {n: pols(n) for n in ("sac", "td3", "ppo", "ppo_g0", "ppo_long", "ppo_dr", "ppo_lead")}
RL = {k: v for k, v in RL.items() if v}
E, TR = {}, {}


def run(cond, prof, name, ctrl, n=1, keep=False, **kw):
    sim = Sim(CFG, prof, rep=n, noise_seed=TEST_SEED, **kw)
    out = rollout(sim, ctrl)
    for k, v in metrics(sim, out).items():
        E[f"{cond}|{name}|{k}"] = v.reshape(n, prof["K"])
    if keep:                                    # seed-averaged block traces (geometric mean for mu)
        TR[f"{cond}|{name}|mu"] = np.exp(np.log(out["mu"]).reshape(-1, n, prof["K"]).mean(1))
        TR[f"{cond}|{name}|Pe"] = out["Pe"].reshape(-1, n, prof["K"]).mean(1)
        TR[f"{cond}|Pd"] = sim.Pd[CFG.pre:]


def run_all(cond, prof, names, keep=False, **kw):
    K = prof["K"]
    fx = base["fixed"]
    static = dict(fixed_J=(Fixed(fx["mu_J"]), {}), fixed_ss=(Fixed(fx["mu_ss"]), {}), fixed_tr=(Fixed(fx["mu_tr"]), {}),
                  huang=(Fixed(CFG.mu_pre), dict(vss=(base["huang"]["xi"], base["huang"]["eta"], base["huang"]["cap"]))))
    for name in names:
        if name in static:
            run(cond, prof, name, static[name][0], keep=keep, **static[name][1], **kw)
        elif name in ("ets", "ets_lead"):
            p = np.array(base[name]["params"])
            run(cond, prof, name, Schedule(np.repeat(p, K, 0)), n=len(p), keep=keep, **kw)
        elif name in RL:
            run(cond, prof, name, Policies(RL[name]), n=len(RL[name]), keep=keep, **kw)


t0 = time.time()
core = ["fixed_J", "fixed_ss", "fixed_tr", "huang", "ets"] + [n for n in ("sac", "td3", "ppo", "ppo_g0", "ppo_long", "ppo_dr") if n in RL]
sets = test_sets()
for cond, prof in sets.items():
    run_all(cond, prof, core, keep=cond in ("sev", "o_interp", "o_extrap"))
    if CORE_ONLY and cond.startswith("o_"):
        continue
    if not CORE_ONLY and cond in orc.files:
        run(cond, prof, "oracle", OpenLoop(orc[cond], 5), keep=True)
print("nominal done %.0f s" % (time.time() - t0), flush=True)

if CORE_ONLY:
    np.savez_compressed(os.path.join(RES, "eval.npz"), **E)
    np.savez_compressed(os.path.join(RES, "traces.npz"), **TR)
    print("core evaluation done: %d arrays, %.0f s" % (len(E), time.time() - t0))
    sys.exit(0)
# optional stage (i): 100 ms switch warning (same physical profiles and noise, earlier command signal)
for cond, prof in test_sets(lead=0.1).items():
    if cond in ("interp", "extrap", "sev"):
        run_all(cond + "_lead", prof, [n for n in ("ets_lead", "ppo_lead") if n == "ets_lead" or n in RL], keep=cond == "sev")

# stress tests on the interpolation set: plant corners with the nominal model, and imposed phase errors
stress = [n for n in core if n not in ("fixed_ss", "fixed_tr", "ppo_g0", "ppo_long")]
for m, k in ((0.7, 0.7), (0.7, 1.3), (1.3, 0.7), (1.3, 1.3)):
    run_all(f"plant_m{m}_k{k}", sets["interp"], stress, m_scale=m, k_scale=k)
for ph in (30, 60, 80, 100):
    run_all(f"phase_{ph}", sets["interp"], stress, phase_err_deg=float(ph))
np.savez_compressed(os.path.join(RES, "eval.npz"), **E)
np.savez_compressed(os.path.join(RES, "traces.npz"), **TR)
print("evaluation done: %d arrays, %.0f s" % (len(E), time.time() - t0))
