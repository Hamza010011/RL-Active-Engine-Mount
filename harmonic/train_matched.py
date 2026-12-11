"""Budget-matched rerun (exploratory, 2 Dec 2026, after plan 3): the learned arms at a budget of 501,600
interactions, keeping BOTH the final checkpoint and the best validation checkpoint (the rule of the earlier runs).
Same NumPy PPO (harmonic/ppo.py, unchanged), hyper-parameters (results_ext/tune/selected_hp.json), environment seeds
and validation scoring as the pilot; the learning rate decays linearly over the shorter budget. Training stops at the
first whole rollout at or above the budget: 501,600 exactly for 'scratch' (114 rollouts of 16 x 275), 504,000 for
'modelfree' (84 rollouts of 16 x 375; its episodes include its own warm-up).
  python3 harmonic/train_matched.py <arm> --seeds 0-9 [--steps 501600] [--out results_ext/matched]"""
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
ap.add_argument("--seeds", default="0-9")
ap.add_argument("--steps", type=int, default=501_600)
ap.add_argument("--eval-every", type=int, default=100_000)
ap.add_argument("--out", default=os.path.join(ROOT, "results_ext", "matched"))
ap.add_argument("--lr", type=float, default=None, help="override the selected learning rate (plan-4 runs)")
ap.add_argument("--std0", type=float, default=None, help="override the selected initial standard deviation")
args = ap.parse_args()
hp = json.load(open(os.path.join(ROOT, "results_ext", "tune", "selected_hp.json")))[args.arm]
hp = dict(lr=args.lr if args.lr is not None else hp["lr"], std0=args.std0 if args.std0 is not None else hp["std0"])
a, b = (int(x) for x in args.seeds.split("-"))
os.makedirs(os.path.join(args.out, "policies"), exist_ok=True)
vsim = make_sim(args.arm, CFG, val_set(), noise_seed=VAL_SEED)
last = {"t_eval": 0.0}


def eval_fn(pol):                                             # train() scores the final policy last (n >= steps)
    last["pol"] = pol
    te = time.time()
    J = float(np.mean(rollout_direct(vsim, PolicyCtrl(args.arm, CFG, pol), warm=warm_law(args.arm, CFG))["cost"]))
    last["t_eval"] += time.time() - te
    return J


for seed in range(a, b + 1):
    t0, last["t_eval"] = time.time(), 0.0
    env = DirectVecEnv(CFG, args.arm, B=16, seed=1000 * (ARMS.index(args.arm) + 1) + seed)
    best, curve, n = train(env, args.steps, seed, hp=hp, eval_fn=eval_fn, eval_every=args.eval_every)
    assert curve[-1][0] == n, "the final policy was not the last one scored"
    tag = f"{args.arm}_{seed}"
    best.save(os.path.join(args.out, "policies", tag + "_best.npz"))
    last["pol"].save(os.path.join(args.out, "policies", tag + "_final.npz"))
    json.dump(dict(arm=args.arm, seed=seed, steps=n, **hp, curve=curve, best=min(c[1] for c in curve), final=curve[-1][1],
                   seconds=time.time() - t0, seconds_train=time.time() - t0 - last["t_eval"], seconds_eval=last["t_eval"]),
              open(os.path.join(args.out, tag + ".json"), "w"), indent=1)
    print(f"[{args.arm}] seed {seed}: {n} steps, val J best {10*np.log10(min(c[1] for c in curve)):.2f} dB, "
          f"final {10*np.log10(curve[-1][1]):.2f} dB, {time.time()-t0:.0f} s", flush=True)
