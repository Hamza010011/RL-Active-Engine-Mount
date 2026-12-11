"""Tests of the multi-action SAC (harmonic/sac.py)."""
import numpy as np
from harmonic.sac import SACN, PolicyS


def _agent():
    rng = np.random.default_rng(3)
    ag = SACN(7, 3, seed=4, h_per_dim=-1.0)
    for i in range(len(ag.pi.p)):                     # non-zero heads for a meaningful check
        ag.pi.p[i] = ag.pi.p[i] + 0.2 * rng.standard_normal(ag.pi.p[i].shape)
    return ag, rng


def test_actor_gradient_matches_finite_differences():
    ag, rng = _agent()
    s, eps, alpha = rng.normal(size=(16, 7)), rng.normal(size=(16, 3)), 0.05
    loss, _, grads = ag.actor_loss_grad(s, eps, alpha)
    for (pi, idx) in ((0, (2, 5)), (2, (10, 3)), (4, (7, 1)), (4, (40, 4)), (5, (2,)), (5, (5,))):
        P, e = ag.pi.p[pi], 1e-6
        P[idx] += e; lp = ag.actor_loss_grad(s, eps, alpha)[0]; P[idx] -= 2 * e
        lm = ag.actor_loss_grad(s, eps, alpha)[0]; P[idx] += e
        assert abs((lp - lm) / (2 * e) - grads[pi][idx]) < 1e-5 * max(1, abs(grads[pi][idx])), (pi, idx)


def test_initial_policy_holds_and_exports():
    ag = SACN(9, 12, seed=0, h_per_dim=-2.0)
    s = np.random.default_rng(1).normal(size=(5, 9))
    assert np.array_equal(ag.act(s, deterministic=True), np.zeros((5, 12)))          # zero correction at the start
    std = np.exp(ag.pi(s)[:, 12:])
    assert np.allclose(std, np.exp(-2.0 - 1.4189385332), rtol=1e-9)                  # entropy -2 nats per dimension
    pol = ag.policy(); assert np.array_equal(pol(s), np.zeros((5, 12)))
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        pol.save(os.path.join(d, "p.npz")); q = PolicyS.load(os.path.join(d, "p.npz"))
        x = np.random.default_rng(2).normal(size=(4, 9))
        ag.pi.p[-1][:12] = 0.3; pol2 = ag.policy(); pol2.save(os.path.join(d, "p2.npz"))
        assert np.allclose(PolicyS.load(os.path.join(d, "p2.npz"))(x), np.tanh(ag.pi(x)[:, :12]))


def test_td3_actor_gradient_and_zero_start():
    from harmonic.td3 import TD3N
    rng = np.random.default_rng(5)
    ag = TD3N(7, 3, seed=6)
    s = rng.normal(size=(6, 7))
    assert np.array_equal(ag.act(s, deterministic=True), np.zeros((6, 3)))           # holds the coefficients at the start
    for i in range(len(ag.pi.p)):
        ag.pi.p[i] = ag.pi.p[i] + 0.2 * rng.standard_normal(ag.pi.p[i].shape)
    s = rng.normal(size=(16, 7))
    loss, grads = ag.actor_loss_grad(s)
    for (pi, idx) in ((0, (2, 5)), (2, (10, 3)), (4, (7, 1)), (5, (2,))):
        P, e = ag.pi.p[pi], 1e-6
        P[idx] += e; lp = ag.actor_loss_grad(s)[0]; P[idx] -= 2 * e; lm = ag.actor_loss_grad(s)[0]; P[idx] += e
        assert abs((lp - lm) / (2 * e) - grads[pi][idx]) < 1e-5 * max(1, abs(grads[pi][idx])), (pi, idx)
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:                                          # same file format as SAC
        ag.policy().save(os.path.join(d, "t.npz"))
        assert np.allclose(PolicyS.load(os.path.join(d, "t.npz"))(s), np.tanh(ag.pi(s)))
