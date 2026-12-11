"""Train TD3 on a direct-control arm (default: model-free) with the same environment draws, validation scoring and
checkpoint points as the PPO runs; keeps the best validation checkpoint and the final one, and records wall time
(training and evaluation separately, one core).
  python3 harmonic/train_td3.py modelfree --seeds 0-9 --steps 504000 --lr 3e-4 --expl 0.03 --updates 8 --out results_sac/final_td3"""
import argparse, json, os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import CFG, val_set, VAL_SEED                     # noqa: E402
from harmonic.policy import DirectVecEnv, PolicyCtrl, make_sim, warm_law, ARMS   # noqa: E402
from harmonic.direct import rollout_direct                    # noqa: E402
from harmonic.td3 import train                                # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("arm", choices=ARMS)
ap.add_argument("--seeds", default="0-9")
ap.add_argument("--steps", type=int, default=504_000)
ap.add_argument("--eval-every", type=int, default=100_000)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--expl", type=float, default=0.03, help="exploration noise standard deviation (action units)")
ap.add_argument("--updates", type=int, default=8, help="gradient steps per vector step of 16 interactions")
ap.add_argument("--start", type=int, default=5_000)
ap.add_argument("--out", default=os.path.join(ROOT, "results_sac", "final_td3"))
args = ap.parse_args()
a, b = (int(x) for x in args.seeds.split("-"))
os.makedirs(os.path.join(args.out, "policies"), exist_ok=True)
vsim = make_sim(args.arm, CFG, val_set(), noise_seed=VAL_SEED)
eval_fn = lambda pol: float(np.mean(rollout_direct(vsim, PolicyCtrl(args.arm, CFG, pol), warm=warm_law(args.arm, CFG))["cost"]))
hp = dict(lr=args.lr, expl=args.expl)
for seed in range(a, b + 1):
    env = DirectVecEnv(CFG, args.arm, B=16, seed=1000 * (ARMS.index(args.arm) + 1) + seed)   # same draws as PPO
    best, final, curve, n, t_train, t_eval = train(env, args.steps, seed, hp=hp, eval_fn=eval_fn, eval_every=args.eval_every,
                                                  start=args.start, updates=args.updates,
                                                  log=lambda s: print(f"[td3 {args.arm}] {s}", flush=True))
    tag = f"{args.arm}_{seed}"
    best.save(os.path.join(args.out, "policies", tag + "_best.npz"))
    final.save(os.path.join(args.out, "policies", tag + "_final.npz"))
    json.dump(dict(algo="td3", arm=args.arm, seed=seed, steps=n, **hp, updates=args.updates, start=args.start, curve=curve,
                   best=min(c[1] for c in curve), final=curve[-1][1], seconds_train=t_train, seconds_eval=t_eval),
              open(os.path.join(args.out, tag + ".json"), "w"), indent=1)
    print(f"[td3 {args.arm}] seed {seed}: {n} steps, val J best {10*np.log10(min(c[1] for c in curve)):.2f} dB, final "
          f"{10*np.log10(curve[-1][1]):.2f} dB, train {t_train:.0f} s, eval {t_eval:.0f} s", flush=True)
