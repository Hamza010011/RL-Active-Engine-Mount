"""Training worker of extension R (ext7/PLAN_REINFORCE.md, sections 5-6). Runs are claimed from a shared queue through
exclusive claim files, so two workers can share a two-core machine.
  python ext7/freeze7.py design                       # once, before the first tuning run
  python ext7/train7.py --stage tune --worker A       # and --worker B: the 24 tuning runs (plus the edge extension)
  python ext7/select7.py                              # choose the learning rates (or ask for the edge extension)
  python ext7/train7.py --stage final --worker A      # and --worker B: the 20 final runs
  python ext7/train7.py --stage final --dev --out <dir> --steps 12000 --seeds 7999   # development check only"""
import argparse, datetime, json, os, platform, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import CFG, val_set, VAL_SEED                          # noqa: E402
from harmonic.policy import make_sim                               # noqa: E402
from harmonic.direct import rollout_direct                         # noqa: E402
from ext5.env import ExtVecEnv, RandDelaySim, HistPolicyCtrl, DELAYS   # noqa: E402
from ext7.reinforce import train                                   # noqa: E402
from ext7.config7 import (ARMS7, ORDER7, SEEDS, ENV_SEED_OFFSET, STEPS, TAU_E, HP_FIXED, TUNE_STEPS, TUNE_EVAL_EVERY,  # noqa: E402
                          R7, PLAN7, DESIGN7, SELECTED7, TRAIN_CODE, fsha, code_hash, tune_jobs, tune_path, final_path,
                          final_policy, rel)


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class Track:
    """Pass-through wrapper recording the mean training reward of each batch and the delays drawn (diagnostics)."""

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


def make_eval_fn(delay, clock):
    """Validation cost (Plan 5 tuning): nominal arms at 0 ms; randomised arms the mean over 0-2 ms."""
    vprof = val_set()
    if delay == "rand":
        vsim = lambda: RandDelaySim(CFG, vprof, np.repeat(DELAYS, vprof["K"]), rep=len(DELAYS), noise_seed=VAL_SEED,
                                    ff=False, tau_e=TAU_E)
    else:
        vsim = lambda: make_sim("modelfree", CFG, vprof, noise_seed=VAL_SEED, tau_e=TAU_E)

    def eval_fn(pol):
        t = time.time()
        J = float(np.mean(rollout_direct(vsim(), HistPolicyCtrl(CFG, pol, ()))["cost"]))
        clock["eval"] += time.time() - t
        return J
    return eval_fn


def check_design(dev):
    if dev:
        return "dev", code_hash(TRAIN_CODE)
    assert os.path.exists(DESIGN7), "freeze the design first: python ext7/freeze7.py design"
    D = json.load(open(DESIGN7))
    assert fsha(PLAN7) == D["plan_sha256"], "ext7/PLAN_REINFORCE.md differs from the frozen plan"
    assert code_hash(TRAIN_CODE) == D["train_code_sha256"], "the training code differs from the code hashed in DESIGN.json"
    return D["plan_sha256"], D["train_code_sha256"]


def run(arm, seed, lr, steps, eval_every, out_json, out_pol, extra, plan_sha, chash, worker):
    clock = {"eval": 0.0}
    eval_fn = make_eval_fn(ARMS7[arm]["delay"], clock) if eval_every else None
    t0 = time.time()
    env = Track(ExtVecEnv(CFG, B=16, seed=ENV_SEED_OFFSET + seed, tau_e=TAU_E, delay=ARMS7[arm]["delay"], lags=()))
    pol, curve, n, ag = train(env, steps, seed, dict(HP_FIXED, lr=lr), eval_fn=eval_fn, eval_every=eval_every or 10 ** 12)
    T = time.time() - t0
    assert n >= steps and ag.po.t == len(env.rew) == n // 6000, "one actor step per batch of 6,000 interactions"
    finite = bool(all(np.isfinite(w).all() for w in pol.net.p))
    os.makedirs(os.path.dirname(out_pol), exist_ok=True)
    pol.save(out_pol)
    d = ag.diag
    rec = dict(extra, arm=arm, algorithm="REINFORCE with a learned value baseline", seed=seed,
               env_seed=ENV_SEED_OFFSET + seed, delay=ARMS7[arm]["delay"], lags="none", obs_dim=env.obs_dim, steps=n,
               batches=len(env.rew), actor_steps=ag.po.t, value_steps=ag.vo.t, hp=dict(HP_FIXED, lr=lr), finite=finite,
               checkpoint="final", policy_file=rel(out_pol), policy_sha256=fsha(out_pol), plan_sha256=plan_sha,
               code_sha256=chash, seconds=T, seconds_train=T - clock["eval"], seconds_val_scoring=clock["eval"],
               utc_end=utc(), worker=worker, python=platform.python_version(), numpy=np.__version__,
               val_curve=curve, val_final=curve[-1][1] if curve else None,
               train_reward_per_batch=env.rew, delay_counts=env.delay_counts[:5].tolist(),
               diag_actor_grad_norm=[x["actor_grad_norm"] for x in d], diag_clipped_frac=float(np.mean([x["clipped"] for x in d])),
               diag_baseline_ev=[x["baseline_ev"] for x in d], diag_std=[x["std"] for x in d])
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    json.dump(rec, open(out_json, "w"), indent=1)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("tune", "final"), required=True)
    ap.add_argument("--worker", default="A")
    ap.add_argument("--dev", action="store_true", help="development check: other output folder, any step count")
    ap.add_argument("--out", default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seeds", default=None, help="dev only: comma list")
    args = ap.parse_args()
    plan_sha, chash = check_design(args.dev)
    if args.dev:
        assert args.out and not os.path.abspath(args.out).startswith(os.path.abspath(R7)), "dev runs never go to results_ext7"
    base = args.out or os.path.join(R7, args.stage if args.stage == "tune" else "train")
    if args.stage == "tune":
        jobs = [(arm, lr, s, tune_path(arm, lr, s, base)) for arm, lr, s in tune_jobs()]
        steps, every = args.steps or TUNE_STEPS, TUNE_EVAL_EVERY
    else:
        if args.dev:
            lrs = {arm: 1e-3 for arm in ORDER7}
            seeds = [int(s) for s in (args.seeds or "7999").split(",")]
        else:
            assert os.path.exists(SELECTED7), "select the learning rates first: python ext7/select7.py"
            lrs, seeds = {a: json.load(open(SELECTED7))[a]["lr"] for a in ORDER7}, list(SEEDS)
        jobs = [(arm, lrs[arm], s, final_path(arm, s, base)) for s in seeds for arm in ORDER7]
        steps, every = args.steps or STEPS, 0
    assert args.dev or steps == (TUNE_STEPS if args.stage == "tune" else STEPS), "the extension uses the declared budgets"
    claims = os.path.join(base, "claims")
    os.makedirs(claims, exist_ok=True)
    logf = os.path.join(base, "attempts.log")
    log = lambda msg: open(logf, "a").write(f"{utc()} [{args.worker}] {msg}\n")
    for arm, lr, seed, out_json in jobs:
        if os.path.exists(out_json):
            continue
        tag = f"{arm}_lr{lr:g}_s{seed}"
        try:
            fd = os.open(os.path.join(claims, tag + ".claim"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue                                                   # the other worker has it
        os.write(fd, f"{args.worker} {utc()}\n".encode()); os.close(fd)
        log(f"start {tag}")
        out_pol = out_json[:-5] + "_final.npz" if args.stage == "tune" else final_policy(arm, seed, base)
        rec = run(arm, seed, lr, steps, every, out_json, out_pol, dict(stage=args.stage), plan_sha, chash, args.worker)
        msg = (f"done {tag}: {rec['steps']} interactions, {rec['seconds'] / 60:.1f} min"
               + (f", final validation J {10 * np.log10(rec['val_final']):.2f} dB" if rec["val_final"] else ""))
        log(msg)
        print(f"[{args.worker}] {msg}", flush=True)


if __name__ == "__main__":
    main()
