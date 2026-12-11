"""Tests of the REINFORCE learner (ext7/reinforce.py).   python -m pytest -q ext7/tests"""
import copy, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from harmonic.ppo import PPON                                      # noqa: E402
from ext7.reinforce import ReinforceN, mc_returns, train           # noqa: E402


def batch(rng, T=375, B=16, obs=39, act=12):
    return rng.normal(size=(T, B, obs)), 0.02 * rng.normal(size=(T, B, act)), -np.abs(rng.normal(size=(T, B)))


def test_mc_returns_complete_episodes_no_bootstrap():
    rng = np.random.default_rng(0)
    R = rng.normal(size=(7, 3))
    G = mc_returns(R, 0.9)
    for t in range(7):
        assert np.allclose(G[t], sum(0.9 ** k * R[t + k] for k in range(7 - t)))
    assert np.allclose(G[-1], R[-1])


def test_same_initialisation_as_ppo():
    a, b = PPON(39, 12, 6100, lr=1e-3, std0=0.02), ReinforceN(39, 12, 6100, lr=1e-3, std0=0.02)
    assert all(np.array_equal(x, y) for x, y in zip(a.pi.p, b.pi.p))
    assert all(np.array_equal(x, y) for x, y in zip(a.vf.p, b.vf.p))
    assert np.array_equal(a.ls, b.ls) and np.array_equal(a.rng.random(5), b.rng.random(5))
    assert not b.pi.p[-2].any(), "zero-initialised last actor layer (the initial policy outputs 0)"


def test_actor_gradient_matches_finite_differences():
    rng = np.random.default_rng(1)
    ag = ReinforceN(6, 3, 0, lr=1e-3, std0=0.3)
    for p in ag.pi.p:                                              # nonzero weights everywhere for a meaningful check
        p[...] = 0.3 * rng.normal(size=p.shape)
    s, a, ad = rng.normal(size=(40, 6)), rng.normal(size=(40, 3)), rng.normal(size=40)
    loss = lambda: float(-(ad * ag.logp(s, a)[0]).mean())
    g = ag.actor_grad(s, a, ad)
    params = ag.pi.p + [ag.ls]
    for gi, p in zip(g, params):
        for idx in [tuple(rng.integers(0, d) for d in p.shape) for _ in range(4)]:
            old = p[idx]
            p[idx] = old + 1e-6; up = loss()
            p[idx] = old - 1e-6; dn = loss()
            p[idx] = old
            assert abs((up - dn) / 2e-6 - gi[idx]) < 1e-6 * max(1.0, abs(gi[idx]))


def test_one_actor_step_per_batch_and_value_passes_like_ppo():
    rng = np.random.default_rng(2)
    ag = ReinforceN(39, 12, 3, lr=1e-3)
    S, A, R = batch(rng)
    ag.update(S, A, R)
    assert ag.po.t == 1, "exactly one actor step per batch"
    assert ag.vo.t == 10 * (6000 // 512), "value network: 10 epochs x 11 minibatches, as PPO's critic"


def test_baseline_is_the_value_before_the_fit_and_no_bootstrap():
    rng = np.random.default_rng(3)
    ag = ReinforceN(39, 12, 4, lr=1e-3)
    S, A, R = batch(rng)
    vf0, twin = copy.deepcopy(ag.vf), copy.deepcopy(ag)
    seen = {}
    orig = ag.actor_grad
    ag.actor_grad = lambda s, a, ad: (seen.setdefault("ad", ad), orig(s, a, ad))[1]
    ag.update(S, A, R, s_last=np.zeros((16, 39)))
    twin.update(S, A, R, s_last=rng.normal(size=(16, 39)) * 100)     # the last state must not matter
    assert all(np.array_equal(x, y) for x, y in zip(ag.pi.p + ag.vf.p, twin.pi.p + twin.vf.p))
    G = mc_returns(R, 0.99).reshape(-1)
    adv = G - vf0(S.reshape(6000, -1))[:, 0]
    assert np.allclose(seen["ad"], (adv - adv.mean()) / (adv.std() + 1e-8))


def test_training_loop_runs_on_the_plan6_environment():
    from common import CFG
    from ext5.env import ExtVecEnv
    env = ExtVecEnv(CFG, B=16, seed=3000 + 7999, delay="rand", lags=())
    pol, curve, n, ag = train(env, 12_000, 7999, dict(lr=1e-2, std0=0.02))
    assert n == 12_000 and curve == [] and ag.po.t == 2
    assert all(np.isfinite(w).all() for w in pol.net.p)
    assert ag.diag[-1]["lr"] == 0.0, "linear decay to zero at the end, as PPO"
