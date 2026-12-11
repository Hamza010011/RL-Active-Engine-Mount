"""Plan 6 training worker (ANALYSIS_PLAN_6.md, sections 3-4). Trains the 40 prescribed runs (arms F0, FR, H0, HR x
seeds 6100-6109) with the unchanged NumPy PPO (harmonic/ppo.py train, eval_fn=None: the FINAL policy is returned and
kept; nothing is scored, selected or stopped early). Runs are claimed from a shared queue through exclusive claim
files, so two workers can share a two-core machine. A worker starts a run only if its time budget allows it to finish;
a run interrupted by infrastructure is restarted from the beginning with the identical seed and configuration
(--reset-stale), and every attempt is logged.

Learning diagnostics (mean training reward per rollout, delay counts) are saved but never used for any decision.
  python3 ext6/train.py --reset-stale                 # before (re)starting workers
  python3 ext6/train.py --worker A --budget-min 112   # one worker per core
  python3 ext6/train.py --dev --out <dir> --steps 12000 --worker A   # development check (no design manifest needed)"""
import argparse, datetime, json, os, platform, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import CFG                                             # noqa: E402
from harmonic.ppo import train                                     # noqa: E402
from ext5.env import ExtVecEnv, LAGSETS                            # noqa: E402
from ext6.config6 import (ARMS, ORDER, SEEDS, ENV_SEED_OFFSET, STEPS, HP, TAU_E, DEV_TRAIN_SEED, R6, PLAN, DESIGN,  # noqa: E402
                          code_hash, fsha, run_tag, policy_path, record_path)

EST_MIN = {"none": 10.0, "dense12": 17.0}     # conservative minutes per run with two jobs on two cores


class Track:
    """Pass-through wrapper recording the mean training reward of each rollout and the delays drawn (diagnostics)."""

    def __init__(self, env):
        self.env, self.B, self.obs_dim, self.act_dim = env, env.B, env.obs_dim, env.act_dim
        self.rew, self.delay_counts, self._r, self._n = [], np.zeros(9, int), 0.0, 0

    def reset(self):
        self._r, self._n = 0.0, 0
        o = self.env.reset()
        self.delay_counts += np.bincount(self.env.last_delays, minlength=9)
        return o

    def step(self, a):
        s, r, done, info = self.env.step(a)
        self._r, self._n = self._r + float(r.sum()), self._n + r.size
        if done:
            self.rew.append(self._r / self._n)
        return s, r, done, info


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def queue(arms, seeds):
    """History runs first (longest), seeds interleaved, so the two workers finish at similar times."""
    return [(a, s) for s in seeds for a in arms if ARMS[a]["lags"] != "none"] + \
           [(a, s) for s in seeds for a in arms if ARMS[a]["lags"] == "none"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", default="A")
    ap.add_argument("--budget-min", type=float, default=1e9)
    ap.add_argument("--reset-stale", action="store_true")
    ap.add_argument("--dev", action="store_true", help="development check: other output folder, any step count")
    ap.add_argument("--out", default=os.path.join(R6, "train"))
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--arms", default=",".join(ORDER))
    ap.add_argument("--seeds", default=None, help="comma list; default 6100-6109 (dev: the dev seed)")
    args = ap.parse_args()
    arms = args.arms.split(",")
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else ([DEV_TRAIN_SEED] if args.dev else list(SEEDS))
    claims, logf = os.path.join(args.out, "claims"), os.path.join(args.out, "attempts.log")
    os.makedirs(os.path.join(args.out, "policies"), exist_ok=True)
    os.makedirs(claims, exist_ok=True)
    log = lambda msg: open(logf, "a").write(f"{utc()} [{args.worker}] {msg}\n")
    if args.dev:
        assert os.path.abspath(args.out) != os.path.abspath(os.path.join(R6, "train")), "dev runs never go to the study folder"
        plan_sha, chash = "dev", code_hash()
    else:
        assert args.steps == STEPS and set(seeds) <= set(SEEDS), "the study uses the prescribed budget and seeds"
        assert os.path.exists(PLAN) and os.path.exists(DESIGN), "freeze ANALYSIS_PLAN_6.md and write MANIFEST_6_DESIGN.json first"
        D = json.load(open(DESIGN))
        plan_sha, chash = D["plan_sha256"], code_hash()
        assert fsha(PLAN) == plan_sha, "ANALYSIS_PLAN_6.md differs from the frozen plan"
        assert chash == D["code_sha256"], "the code differs from the code hashed in MANIFEST_6_DESIGN.json"
    if args.reset_stale:
        for f in sorted(os.listdir(claims)):
            arm, seed = f[:-6].split("_")
            if not os.path.exists(record_path(arm, int(seed), args.out)):
                log(f"interrupted attempt of {arm} seed {seed} (claim without a record) reset; it restarts from the beginning")
                os.remove(os.path.join(claims, f))
        return
    t_start = time.time()
    for arm, seed in queue(arms, seeds):
        if os.path.exists(record_path(arm, seed, args.out)):
            continue
        elapsed = (time.time() - t_start) / 60
        if elapsed + EST_MIN[ARMS[arm]["lags"]] > args.budget_min:
            continue                                                   # a shorter run may still fit
        try:
            fd = os.open(os.path.join(claims, run_tag(arm, seed) + ".claim"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue                                                   # the other worker has it
        os.write(fd, f"{args.worker} {utc()}\n".encode()); os.close(fd)
        n_prev = sum(1 for line in (open(logf).read().splitlines() if os.path.exists(logf) else [])
                     if f" start {arm} seed {seed} " in line)
        log(f"start {arm} seed {seed} attempt {n_prev + 1}")
        lags = LAGSETS[ARMS[arm]["lags"]]
        t0 = time.time()
        env = Track(ExtVecEnv(CFG, B=16, seed=ENV_SEED_OFFSET + seed, tau_e=TAU_E, delay=ARMS[arm]["delay"], lags=lags))
        pol, curve, n = train(env, args.steps, seed, hp=dict(HP), eval_fn=None)
        T = time.time() - t0
        assert curve == [] and n >= args.steps, "final policy after the full budget, no scoring"
        finite = bool(all(np.isfinite(w).all() for w in pol.net.p))
        pf = policy_path(arm, seed, args.out)
        pol.save(pf)
        rec = dict(arm=arm, seed=seed, env_seed=ENV_SEED_OFFSET + seed, delay=ARMS[arm]["delay"], lags=ARMS[arm]["lags"],
                   obs_dim=env.obs_dim, steps=n, rollouts=len(env.rew), hp=HP, finite=finite, checkpoint="final",
                   policy_file=os.path.relpath(pf, ROOT), policy_sha256=fsha(pf), plan_sha256=plan_sha, code_sha256=chash,
                   attempt=n_prev + 1, seconds=T, utc_end=utc(), worker=args.worker, python=platform.python_version(),
                   numpy=np.__version__, train_reward_per_rollout=env.rew, delay_counts=env.delay_counts[:5].tolist())
        json.dump(rec, open(record_path(arm, seed, args.out), "w"), indent=1)
        log(f"done {arm} seed {seed}: {n} interactions, {T / 60:.1f} min, finite={finite}, "
            f"last-rollout reward {env.rew[-1]:.4f}")
        print(f"[{args.worker}] {arm} seed {seed}: {n} steps, {T / 60:.1f} min, finite {finite}", flush=True)


if __name__ == "__main__":
    main()
