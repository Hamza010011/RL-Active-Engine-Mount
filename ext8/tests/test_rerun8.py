"""The rerun loop of ext8/rerun8.py gives exactly the policy of the original training functions (small budget)."""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import CFG                                             # noqa: E402
from harmonic.ppo import PolicyN, train as ppo_train               # noqa: E402
from ext5.env import ExtVecEnv                                     # noqa: E402
from ext7.reinforce import train as re_train                       # noqa: E402
from ext8.config8 import HP_PPO, HP_FIXED, LR_RER, CKPTS, ENV_SEED_OFFSET, TAU_E   # noqa: E402
from ext8.rerun8 import rerun, same_policy                         # noqa: E402


def test_declared_checkpoints_are_complete_batch_boundaries():
    assert CKPTS == (102_000, 252_000, 504_000, 1_002_000, 2_004_000, 3_000_000)
    assert all(c % 6000 == 0 for c in CKPTS)


def test_rerun_loop_reproduces_the_original_training_functions(tmp_path):
    seed, steps = 7997, 18_000
    path = lambda arm, s, n: str(tmp_path / f"{arm}_{s}_{n}.npz")
    env = lambda: ExtVecEnv(CFG, B=16, seed=ENV_SEED_OFFSET + seed, tau_e=TAU_E, delay="rand", lags=())
    for arm, ref in (("FR", lambda: ppo_train(env(), steps, seed, hp=dict(HP_PPO))[0]),
                     ("RER", lambda: re_train(env(), steps, seed, dict(HP_FIXED, lr=LR_RER))[0])):
        rec = rerun(arm, seed, steps=steps, ckpts=(6000, steps), path_fn=path)
        assert [c["interactions"] for c in rec["checkpoints"]] == [6000, steps]
        assert same_policy(PolicyN.load(path(arm, seed, steps)), ref()), arm
        assert not same_policy(PolicyN.load(path(arm, seed, 6000)), PolicyN.load(path(arm, seed, steps)))


def test_analysis_mcnemar_matches_hand_values():
    import ast
    src = os.path.join(ROOT, "ext8", "analyze8.py")
    tree = ast.parse(open(src).read())
    ns = {"np": np, "math": __import__("math")}
    exec(compile(ast.Module([n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "mcnemar_p"], type_ignores=[]),
                 src, "exec"), ns)
    f = lambda *x: np.array(x, bool)
    p, b, c = ns["mcnemar_p"](f(1, 1, 1, 1, 1, 0, 0), f(0, 0, 0, 0, 0, 0, 0))
    assert (b, c) == (5, 0) and abs(p - 2 / 32) < 1e-15
    assert ns["mcnemar_p"](f(0, 0), f(0, 0))[0] == 1.0
