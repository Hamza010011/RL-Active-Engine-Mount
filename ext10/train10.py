"""Extension D training (ext10/PLAN_DELAYCHANGE.md, Section 1): the ten FR-switch runs, seeds 6100-6109, with Plan 6's
unchanged PPO (harmonic/ppo.py train, eval_fn=None: the FINAL policy after 3,000,000 interactions is kept; nothing is
scored, selected or stopped early). Only the training schedule differs from FR (ext10/env10.py SwitchVecEnv).
Runs are claimed through exclusive claim files so two workers can share a two-core machine; an interrupted run is
restarted from the beginning with the same seed (--reset-stale), and every attempt is logged.
  python3 ext10/train10.py --reset-stale
  python3 ext10/train10.py --worker A        # one worker per core
  python3 ext10/train10.py --dev --out <dir> --steps 18000 --seeds 992402   # development only"""
import argparse, datetime, json, os, platform, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import CFG                                             # noqa: E402
from harmonic.ppo import train                                     # noqa: E402
from ext10.config10 import SEEDS, ENV_SEED_OFFSET, STEPS, HP, TAU_E, R10, DEV_TRAIN_SEED, policy_path, record_path, fsha   # noqa: E402
from ext10.env10 import SwitchVecEnv, Track10                     # noqa: E402

utc = lambda: datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", default="A")
    ap.add_argument("--reset-stale", action="store_true")
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--out", default=os.path.join(R10, "train"))
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--seeds", default=None)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else ([DEV_TRAIN_SEED] if args.dev else list(SEEDS))
    if args.dev:
        assert os.path.abspath(args.out) != os.path.abspath(os.path.join(R10, "train")), "dev runs never go to the study folder"
        design_sha = "dev"
    else:
        from ext10.freeze10 import check_design
        assert args.steps == STEPS and set(seeds) <= set(SEEDS), "the study uses the prescribed budget and seeds"
        check_design()
        design_sha = fsha(os.path.join(R10, "DESIGN.json"))
    claims, logf = os.path.join(args.out, "claims"), os.path.join(args.out, "attempts.log")
    os.makedirs(os.path.join(args.out, "policies"), exist_ok=True)
    os.makedirs(claims, exist_ok=True)
    log = lambda msg: open(logf, "a").write(f"{utc()} [{args.worker}] {msg}\n")
    if args.reset_stale:
        for f in sorted(os.listdir(claims)):
            seed = int(f.split("_")[1].split(".")[0])
            if not os.path.exists(record_path("FRS", seed, args.out)):
                log(f"interrupted attempt of FRS seed {seed} reset; it restarts from the beginning")
                os.remove(os.path.join(claims, f))
        return
    for seed in seeds:
        if os.path.exists(record_path("FRS", seed, args.out)):
            continue
        try:
            fd = os.open(os.path.join(claims, f"FRS_{seed}.claim"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        os.write(fd, f"{args.worker} {utc()}\n".encode()); os.close(fd)
        n_prev = sum(1 for line in (open(logf).read().splitlines() if os.path.exists(logf) else []) if f" start FRS seed {seed} " in line)
        log(f"start FRS seed {seed} attempt {n_prev + 1}")
        t0 = time.time()
        env = Track10(SwitchVecEnv(CFG, B=16, seed=ENV_SEED_OFFSET + seed, tau_e=TAU_E, switch=True))
        pol, curve, n = train(env, args.steps, seed, hp=dict(HP), eval_fn=None)
        T = time.time() - t0
        assert curve == [] and n >= args.steps, "final policy after the full budget, no scoring"
        finite = bool(all(np.isfinite(w).all() for w in pol.net.p))
        pf = policy_path("FRS", seed, args.out)
        pol.save(pf)
        rec = dict(arm="FRS", seed=seed, env_seed=ENV_SEED_OFFSET + seed, delay="switch", lags="none", obs_dim=env.obs_dim,
                   steps=n, rollouts=len(env.rew), hp=HP, finite=finite, checkpoint="final",
                   policy_file=os.path.relpath(pf, ROOT), policy_sha256=fsha(pf), design_sha256=design_sha,
                   attempt=n_prev + 1, seconds=T, utc_end=utc(), worker=args.worker, python=platform.python_version(),
                   numpy=np.__version__, train_reward_per_rollout=env.rew, delay_occupancy=env.occupancy.tolist(),
                   change_block_counts=env.kc_counts.tolist(), delay_pairs=env.pairs.tolist())
        json.dump(rec, open(record_path("FRS", seed, args.out), "w"), indent=1)
        log(f"done FRS seed {seed}: {n} interactions, {T / 60:.1f} min, finite={finite}, last-rollout reward {env.rew[-1]:.4f}")
        print(f"[{args.worker}] FRS seed {seed}: {n} steps, {T / 60:.1f} min, finite {finite}", flush=True)


if __name__ == "__main__":
    main()
