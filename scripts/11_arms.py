"""Revision 3: train the four new arms of ANALYSIS_PLAN_2.md (resumable: finished seeds are skipped).

  python scripts/11_arms.py ets_hist [--seeds 0-9]   schedule + history features (10 parameters, CEM, same configuration,
                                                     training draws and validation as the core schedule)
  python scripts/11_arms.py hist     [--seeds 0-9]   PPO + history features (10 observations), core budget
  python scripts/11_arms.py residual [--seeds 0-9]   residual PPO bounded to x1/4..x4 around core ETS fit i, core budget
  python scripts/11_arms.py matched  [--seeds 0-9]   PPO with the core observations, matched total budget (976,800)
PPO hyper-parameters are the core ones (results/hp_ppo.json) for every arm; the residual arm only starts its mean
correction at exactly zero (out_scale = 0). Development and debugging use validation data only."""
import argparse, os, time
import numpy as np
from common import *
from mount.env import MountVecEnv
from mount.opt import cem
from mount.rl import train
from mount.sim import Residual

ARMS_DIR = os.path.join(RES, "arms")
os.makedirs(ARMS_DIR, exist_ok=True)
ETS_CONFIG = (24, 8, 9, 8)                           # the core schedule's selected CEM configuration (pop, profiles, iters, box/std)
HIST_LO, HIST_HI, HIST_X0 = -2.0, 2.0, 0.0           # search box and start of the two history coefficients
MATCHED_STEPS = 976_800                              # 475,200 (one ETS fit) + 501,600 (one PPO run): 222 episodes of 4,400


def tune_schedule_hist(seed, pop, n_prof, iters, std_div):
    """As 02_baselines.tune_schedule, with two more parameters (p8, p9) and Sim(hist=True). The training draws and
    noise seeds are those of the core schedule's fit with the same seed."""
    val, hist, best = val_set(), [], (np.inf, None)
    lo, hi = np.r_[SCHED_LO, HIST_LO, HIST_LO], np.r_[SCHED_HI, HIST_HI, HIST_HI]
    x0 = np.r_[SCHED_X0, HIST_X0, HIST_X0]

    def f(X, it=[0]):
        pr = make_profiles(CFG, n_prof, "train", 1_000_000 * (seed + 1) + it[0])
        it[0] += 1
        return evaluate(CFG, pr, Schedule(np.repeat(X[:, 0], n_prof, 0)), rep=X.shape[0], noise_seed=seed * 1000 + it[0],
                        hist=True)[0]["J"].reshape(X.shape[0], n_prof).mean(1)[:, None]

    def cb(it, mean):
        nonlocal best
        v = val_J(Schedule(mean[0]), val, hist=True)
        hist.append(((it + 1) * pop * n_prof * (CFG.nb - CFG.pre), v))
        if v < best[0]:
            best = (v, mean[0].copy())

    cem(f, x0, (hi - lo) / std_div, lo, hi, pop=pop, iters=iters, seed=seed, callback=cb)
    return best[1], best[0], hist


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=("ets_hist", "hist", "residual", "matched"))
    ap.add_argument("--seeds", default=f"0-{len(SEEDS) - 1}")
    ap.add_argument("--steps", type=int, default=None)      # pilot only (validation); the plan fixes the budgets
    a = ap.parse_args()
    lo_s, hi_s = (int(x) for x in a.seeds.split("-"))
    val = val_set()
    if a.arm == "ets_hist":
        c = ETS_CONFIG if not QUICK else (8, 4, 3, 8)
        for seed in range(lo_s, hi_s + 1):
            out = os.path.join(ARMS_DIR, f"ets_hist_{seed}.json")
            if os.path.exists(out):
                continue
            t = time.time()
            p, v, curve = tune_schedule_hist(seed, *c)
            save_json(os.path.join("arms", f"ets_hist_{seed}.json"), dict(params=p, val_J=v, curve=curve, config=c,
                      steps=c[0] * c[1] * c[2] * (CFG.nb - CFG.pre), seconds=time.time() - t))
            print("ets_hist seed", seed, "val J %.4f  (%.0f s)" % (v, time.time() - t), "p8, p9 = %.3f, %.3f" % (p[8], p[9]), flush=True)
    else:
        hp = dict(load_json("hp_ppo.json")["best"])
        ets = np.array(load_json("baselines.json")["ets"]["params"])
        steps = a.steps or (MATCHED_STEPS if a.arm == "matched" else STEPS)
        if a.arm == "residual":
            hp["out_scale"] = 0.0
        name = dict(hist="ppo_hist", residual="ppo_res", matched="ppo_matched")[a.arm]
        for seed in range(lo_s, hi_s + 1):
            path = os.path.join(RES, "policies", f"{name}_{seed}.npz")
            if os.path.exists(path):
                continue
            t = time.time()
            if a.arm == "residual":                         # residual seed i is built on core ETS fit i (paired)
                env = MountVecEnv(CFG, 16, "train", seed=seed, base=ets[seed])
                score = lambda pol, s=seed: val_J(Residual([pol], ets[s][None]), val)
            else:
                env = MountVecEnv(CFG, 16, "train", seed=seed, obs_hist=a.arm == "hist")
                score = lambda pol: val_J(Policy(pol), val, hist=a.arm == "hist")
            pol, curve = train("ppo", env, steps, seed, hp=hp, eval_fn=score)
            n_exec = int(np.ceil(steps / (16 * (CFG.nb - CFG.pre)))) * 16 * (CFG.nb - CFG.pre)
            pol.save(path)
            save_json(os.path.join("policies", f"{name}_{seed}.json"),
                      dict(hp=hp, curve=curve, val_J=min(c[1] for c in curve), seconds=time.time() - t, steps=steps,
                           executed=n_exec, val_evals=len(curve), base_ets_seed=seed if a.arm == "residual" else None))
            print(name, "seed", seed, "val J %.4f  (%.0f s, %d interactions)" % (min(c[1] for c in curve), time.time() - t, n_exec),
                  flush=True)
