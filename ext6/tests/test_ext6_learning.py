"""Development test added after the Plan 6 evaluation (not part of the frozen code: ext6/tests/ is outside CODE_FILES).

It replaces the limitation of test_final_checkpoint_and_determinism, whose single 6,000-interaction rollout is updated
with a zero learning rate (the learner anneals before each update), so it compared unchanged initial networks.
Here two rollouts (12,000 interactions) give one update at learning rate lr0/2. The test asserts that this update
changed the actor (including its zero-initialised output layer), that the returned policy is the final one, and that two runs with the
same seed agree exactly. Development seed only; nothing here touches the reserved bank."""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import CFG                                             # noqa: E402
from harmonic.ppo import train, PPON                               # noqa: E402
from ext5.env import ExtVecEnv, LAGSETS                            # noqa: E402
from ext6 import config6 as C                                      # noqa: E402

STEPS = 12_000          # two rollouts of 16 x 375: the first update uses lr0 * (1 - 0.5); the second rollout is not updated


def _run(arm):
    env = ExtVecEnv(CFG, B=16, seed=C.ENV_SEED_OFFSET + C.DEV_TRAIN_SEED, tau_e=C.TAU_E,
                    delay=C.ARMS[arm]["delay"], lags=LAGSETS[C.ARMS[arm]["lags"]])
    pol, curve, n = train(env, STEPS, C.DEV_TRAIN_SEED, hp=dict(C.HP), eval_fn=None)
    return pol, curve, n, env.obs_dim


def test_learning_changes_actor_and_is_reproducible():
    for arm in ("FR", "HR"):
        a, curve, n, dim = _run(arm)
        b, _, _, _ = _run(arm)
        init = PPON(dim, 12, C.DEV_TRAIN_SEED, **C.HP).policy()    # the learner's initial policy for this seed
        assert curve == [] and n == STEPS
        changed = [not np.array_equal(w0, w1) for w0, w1 in zip(init.net.p, a.net.p)]
        assert any(changed), f"{arm}: the update did not change the actor"
        assert not np.array_equal(init.net.p[-2], a.net.p[-2]), f"{arm}: the zero-initialised output layer is unchanged"
        assert all(np.array_equal(x, y) for x, y in zip(a.net.p, b.net.p)), f"{arm}: repeated runs differ"
        assert all(np.isfinite(w).all() for w in a.net.p)
