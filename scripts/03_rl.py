"""Train RL supervisors.
  python scripts/03_rl.py tune  <algo>                      4 hyper-parameter configurations, half budget
  python scripts/03_rl.py train <algo> [--seeds 0-9] [--tag T] [--mult M] [--gamma G] [--lead S] [--randomize R]
"""
import argparse, os, time
import numpy as np
from common import *
from mount.env import MountVecEnv
from mount.rl import train

GRID = dict(ppo=[dict(lr=lr, std0=sd) for lr in (3e-4, 1e-3) for sd in (0.5, 0.2)],
            td3=[dict(lr=lr, expl=ex) for lr in (3e-4, 1e-3) for ex in (0.2, 0.1)],
            sac=[dict(lr=lr, target_entropy=te) for lr in (3e-4, 1e-3) for te in (-1.0, -2.0)])

ap = argparse.ArgumentParser()
ap.add_argument("mode"), ap.add_argument("algo")
ap.add_argument("--seeds", default=f"0-{len(SEEDS) - 1}"), ap.add_argument("--tag", default="")
ap.add_argument("--mult", type=float, default=1.0), ap.add_argument("--gamma", type=float)
ap.add_argument("--lead", type=float, default=0.0), ap.add_argument("--randomize", type=float, default=0.0)
ap.add_argument("--obs-tau", action="store_true")      # ablation: observe the commanded ramp time
a = ap.parse_args()
val = val_set(lead=a.lead)
score = lambda pol: val_J(Policy(pol), val, obs_tau=a.obs_tau)

if a.mode == "tune":
    res = []
    for hp in GRID[a.algo]:
        t = time.time()
        _, curve = train(a.algo, MountVecEnv(CFG, 16, "train", seed=TUNE_SEED), STEPS // 2, TUNE_SEED, hp=hp, eval_fn=score)
        res.append(dict(hp=hp, best=min(c[1] for c in curve), curve=curve, seconds=time.time() - t))
        print(a.algo, hp, "best val J %.4f  (%.0f s)" % (res[-1]["best"], res[-1]["seconds"]), flush=True)
    save_json(f"hp_{a.algo}.json", dict(runs=res, best=min(res, key=lambda r: r["best"])["hp"]))
else:
    lo, hi = (int(x) for x in a.seeds.split("-"))
    steps = int(STEPS * a.mult)
    hp = dict(load_json(f"hp_{a.algo}.json")["best"])
    if a.gamma is not None:
        hp["gamma"] = a.gamma
        if a.algo == "ppo" and a.gamma == 0.0:
            hp["lam"] = 0.0
    name = a.algo + (f"_{a.tag}" if a.tag else "")
    for seed in range(lo, hi + 1):
        t = time.time()
        env = MountVecEnv(CFG, 16, "train", seed=seed, lead=a.lead, randomize=a.randomize, obs_tau=a.obs_tau)
        pol, curve = train(a.algo, env, steps, seed, hp=hp, eval_fn=score)
        pol.save(os.path.join(RES, "policies", f"{name}_{seed}.npz"))
        save_json(os.path.join("policies", f"{name}_{seed}.json"),
                  dict(hp=hp, curve=curve, val_J=min(c[1] for c in curve), seconds=time.time() - t, steps=steps))
        print(name, "seed", seed, "val J %.4f  (%.0f s)" % (min(c[1] for c in curve), time.time() - t), flush=True)
