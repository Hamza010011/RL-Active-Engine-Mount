"""Reruns of extension L (ext8/PLAN_CURVES.md, section 3): FR (PPO) and RER (REINFORCE) x seeds 6100-6109, the same
code path, seed and settings as the original runs, saving the deterministic policy at the declared batch boundaries
and the elapsed wall time there. The loops below repeat harmonic.ppo.train (eval_fn=None) and ext7.reinforce.train
call for call; saving a copy of the weights draws no random numbers. Each 3M checkpoint is compared array for array
with the stored final policy. Two workers share the queue through claim files.
  python ext8/freeze8.py design
  python ext8/rerun8.py --worker A        # and --worker B in a second terminal"""
import argparse, json, os, platform, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import CFG                                             # noqa: E402
from harmonic.ppo import PPON, PolicyN                             # noqa: E402
from ext5.env import ExtVecEnv                                     # noqa: E402
from ext7.reinforce import ReinforceN                              # noqa: E402
from ext7.train7 import Track, utc                                 # noqa: E402
from ext8.config8 import (ARMS8, ORDER8, SEEDS, ENV_SEED_OFFSET, STEPS, TAU_E, HP_PPO, HP_FIXED, LR_RER, CKPTS, R8,  # noqa: E402
                          PLAN8, DESIGN8, RERUN_CODE, fsha, code_hash, rel, ckpt_path, record_path, stored_final)


def same_policy(a, b):
    return str(a.net.act) == str(b.net.act) and len(a.net.p) == len(b.net.p) and \
        all(np.array_equal(x, y) for x, y in zip(a.net.p, b.net.p))


def rerun(arm, seed, steps=STEPS, ckpts=CKPTS, path_fn=ckpt_path):
    env = Track(ExtVecEnv(CFG, B=16, seed=ENV_SEED_OFFSET + seed, tau_e=TAU_E, delay=ARMS8[arm]["delay"], lags=()))
    if ARMS8[arm]["algo"] == "ppo":
        agent, hp = PPON(env.obs_dim, env.act_dim, seed, **dict(HP_PPO)), dict(HP_PPO)
    else:
        hp = dict(HP_FIXED, lr=LR_RER)
        agent = ReinforceN(env.obs_dim, env.act_dim, seed, **hp)
    n, t0, ck = 0, time.time(), []
    while n < steps:                                               # = harmonic.ppo.train / ext7.reinforce.train loop
        s, done, S, A, R = env.reset(), False, [], [], []
        while not done:
            a = agent.act(s)
            s2, r, done, _ = env.step(np.clip(a, -1, 1))
            S.append(s); A.append(a); R.append(r)
            s, n = s2, n + env.B
        agent.anneal(n / steps)
        if ARMS8[arm]["algo"] == "ppo":
            agent.update(np.array(S), np.array(A), np.array(R), s)
        else:
            agent.update(np.array(S), np.array(A), np.array(R))
        if n in ckpts:
            el = time.time() - t0
            p = path_fn(arm, seed, n)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            agent.policy().save(p)
            ck.append(dict(interactions=n, elapsed_s=el, policy_file=rel(p), policy_sha256=fsha(p)))
    assert [c["interactions"] for c in ck] == list(ckpts), "every declared checkpoint saved"
    final = PolicyN.load(path_fn(arm, seed, steps))
    equal = same_policy(final, PolicyN.load(stored_final(arm, seed))) if steps == STEPS else None
    return dict(arm=arm, seed=seed, algo=ARMS8[arm]["algo"], hp=hp, steps=n, seconds=time.time() - t0, checkpoints=ck,
                final_equals_stored=equal, stored_final=rel(stored_final(arm, seed)),
                train_reward_per_batch=env.rew, delay_counts=env.delay_counts[:5].tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", default="A")
    args = ap.parse_args()
    D = json.load(open(DESIGN8))
    assert fsha(PLAN8) == D["plan_sha256"] and code_hash(RERUN_CODE) == D["rerun_code_sha256"], \
        "the plan or the rerun code differs from results_ext8/DESIGN.json"
    claims, logf = os.path.join(R8, "runs", "claims"), os.path.join(R8, "runs", "attempts.log")
    os.makedirs(claims, exist_ok=True)
    log = lambda msg: open(logf, "a").write(f"{utc()} [{args.worker}] {msg}\n")
    for seed in SEEDS:
        for arm in ORDER8:
            if os.path.exists(record_path(arm, seed)):
                continue
            try:
                fd = os.open(os.path.join(claims, f"{arm}_{seed}.claim"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                continue
            os.write(fd, f"{args.worker} {utc()}\n".encode()); os.close(fd)
            log(f"start {arm} seed {seed}")
            rec = rerun(arm, seed)
            rec.update(worker=args.worker, utc_end=utc(), plan_sha256=D["plan_sha256"], code_sha256=D["rerun_code_sha256"],
                       python=platform.python_version(), numpy=np.__version__)
            json.dump(rec, open(record_path(arm, seed), "w"), indent=1)
            msg = (f"done {arm} seed {seed}: {rec['steps']} interactions, {rec['seconds'] / 60:.1f} min, "
                   f"final equals stored: {rec['final_equals_stored']}")
            log(msg)
            print(f"[{args.worker}] {msg}", flush=True)


if __name__ == "__main__":
    main()
