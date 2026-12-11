"""Train model-free direct PPO for plan 5 (validation data only): nominal or delay-randomised training, with or
without stacked history. Same NumPy PPO (harmonic/ppo.py, unchanged), environment seeds (3000 + seed, as plan 3) and
checkpoint points (start, every 100,000 interactions at episode ends, end). Validation: nominal arms at 0 ms; randomised
arms on every validation profile at each of the five delays (mean cost). Keeps the best and the final checkpoint and
the wall time (training and validation scoring separately, one core).
  python3 ext5/train.py --delay rand --lags dense12 --seeds 0-9 --steps 3000000 --lr 1e-3 --std0 0.02 --out results_ext5/final_hrand"""
import argparse, json, os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import CFG, val_set, VAL_SEED                          # noqa: E402
from harmonic.policy import make_sim                               # noqa: E402
from harmonic.direct import rollout_direct                         # noqa: E402
from harmonic.ppo import train                                     # noqa: E402
from ext5.env import ExtVecEnv, RandDelaySim, HistPolicyCtrl, LAGSETS, DELAYS   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--delay", choices=("nominal", "rand"), required=True)
ap.add_argument("--lags", choices=tuple(LAGSETS), default="none")
ap.add_argument("--seeds", default="0-9")
ap.add_argument("--steps", type=int, default=3_000_000)
ap.add_argument("--eval-every", type=int, default=100_000)
ap.add_argument("--lr", type=float, required=True)
ap.add_argument("--std0", type=float, required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
lags = LAGSETS[args.lags]
a, b = (int(x) for x in args.seeds.split("-"))
os.makedirs(os.path.join(args.out, "policies"), exist_ok=True)
vprof = val_set()
if args.delay == "rand":
    def vsim():
        return RandDelaySim(CFG, vprof, np.repeat(DELAYS, vprof["K"]), rep=len(DELAYS), noise_seed=VAL_SEED, ff=False)
else:
    def vsim():
        return make_sim("modelfree", CFG, vprof, noise_seed=VAL_SEED)
last = {"t_eval": 0.0}


def eval_fn(pol):                                                  # train() scores the final policy last
    last["pol"] = pol
    te = time.time()
    J = float(np.mean(rollout_direct(vsim(), HistPolicyCtrl(CFG, pol, lags))["cost"]))
    last["t_eval"] += time.time() - te
    return J


tag0 = f"{args.delay}_{args.lags}"
for seed in range(a, b + 1):
    t0, last["t_eval"] = time.time(), 0.0
    env = ExtVecEnv(CFG, B=16, seed=3000 + seed, delay=args.delay, lags=lags)
    best, curve, n = train(env, args.steps, seed, hp=dict(lr=args.lr, std0=args.std0), eval_fn=eval_fn,
                           eval_every=args.eval_every)
    assert curve[-1][0] == n, "the final policy was not the last one scored"
    tag = f"{tag0}_{seed}"
    best.save(os.path.join(args.out, "policies", tag + "_best.npz"))
    last["pol"].save(os.path.join(args.out, "policies", tag + "_final.npz"))
    T = time.time() - t0
    json.dump(dict(delay=args.delay, lags=args.lags, seed=seed, steps=n, lr=args.lr, std0=args.std0, obs_dim=env.obs_dim,
                   curve=curve, best=min(c[1] for c in curve), final=curve[-1][1], seconds=T,
                   seconds_train=T - last["t_eval"], seconds_eval=last["t_eval"]),
              open(os.path.join(args.out, tag + ".json"), "w"), indent=1)
    print(f"[{tag0}] seed {seed}: {n} steps, val J best {10*np.log10(min(c[1] for c in curve)):.2f} dB, "
          f"final {10*np.log10(curve[-1][1]):.2f} dB, train {T - last['t_eval']:.0f} s, eval {last['t_eval']:.0f} s", flush=True)
