"""Train learned coefficient update laws (arms: residual, scratch, modelfree) with the multi-action NumPy PPO.
Checkpoints are scored on the validation set (deterministic policy, mean J) and the best is kept, as in the study.
  python3 harmonic/train_arms.py <arm> --seeds 0-9 [--steps N] [--out results_ext/pilot] [--lr 1e-3] [--std0 0.2]"""
import argparse, json, os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import CFG, val_set, VAL_SEED                     # noqa: E402
from harmonic.policy import DirectVecEnv, PolicyCtrl, make_sim, warm_law, ARMS   # noqa: E402
from harmonic.direct import rollout_direct                    # noqa: E402
from harmonic.ppo import train                                # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("arm", choices=ARMS)
ap.add_argument("--seeds", default="0-0")
ap.add_argument("--steps", type=int, default=1_000_000)
ap.add_argument("--out", default=os.path.join(ROOT, "results_ext", "pilot"))
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--std0", type=float, default=0.2)
ap.add_argument("--eval-every", type=int, default=50_000)
args = ap.parse_args()
a, b = (int(x) for x in args.seeds.split("-"))
os.makedirs(os.path.join(args.out, "policies"), exist_ok=True)
vp = val_set()
vsim = make_sim(args.arm, CFG, vp, noise_seed=VAL_SEED)
def eval_fn(pol):
    out = rollout_direct(vsim, PolicyCtrl(args.arm, CFG, pol), warm=warm_law(args.arm, CFG))
    return float(np.mean(out["cost"]))                        # J = mean block cost over scored blocks and profiles
for seed in range(a, b + 1):
    t0 = time.time()
    env = DirectVecEnv(CFG, args.arm, B=16, seed=1000 * (ARMS.index(args.arm) + 1) + seed)
    pol, curve, n = train(env, args.steps, seed, hp=dict(lr=args.lr, std0=args.std0), eval_fn=eval_fn,
                          eval_every=args.eval_every, log=lambda s: print(f"[{args.arm}] {s}", flush=True))
    tag = f"{args.arm}_{seed}"
    pol.save(os.path.join(args.out, "policies", tag + ".npz"))
    json.dump(dict(arm=args.arm, seed=seed, steps=n, lr=args.lr, std0=args.std0, curve=curve, best=min(c[1] for c in curve),
                   prior=curve[0][1], seconds=time.time() - t0), open(os.path.join(args.out, tag + ".json"), "w"), indent=1)
    print(f"[{args.arm}] seed {seed}: best val J {10*np.log10(min(c[1] for c in curve)):.2f} dB (prior {10*np.log10(curve[0][1]):.2f} dB), "
          f"{n} steps, {time.time()-t0:.0f} s", flush=True)
