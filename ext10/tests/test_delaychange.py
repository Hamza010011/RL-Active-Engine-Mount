"""Development checks 1-6 of ext10/PLAN_DELAYCHANGE.md (Section 6). Scratch profiles and seeds only; nothing reported."""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import CFG                                             # noqa: E402
from harmonic.direct import DirectSim                              # noqa: E402
from harmonic.ppo import train                                     # noqa: E402
from ext5.env import ExtVecEnv, RandDelaySim, HistLaw, make_profiles   # noqa: E402
from ext10.config10 import DELAYS, D_MAX, K_CHANGE, HP, TAU_E, SCRATCH   # noqa: E402
from ext10.env10 import SwitchVecEnv, Track10, rollout_sched, window     # noqa: E402

K = 4
PROF = make_profiles(CFG, K, "test_interp", SCRATCH["interp"])
A = np.clip(0.3 * np.random.default_rng(7).standard_normal((CFG.nb, K, 12)), -1, 1)   # fixed action sequence


class FixedActions:
    """Deterministic controller: the model-free law driven by a fixed action sequence indexed by the block."""
    def __init__(self):
        self.law = HistLaw(CFG, ())

    def __call__(self, sim, m):
        return self.law(sim, m, A[sim.k])


def run(sim, schedule, nblocks=CFG.nb):
    """reset_state, then nblocks blocks; schedule(k) gives the delays before block k. Returns Pe (nblocks, B)."""
    sim.reset_state()
    sim._D_prev, sim._C_prev = np.zeros((sim.B, 2), complex), np.zeros((sim.B, 2), complex)
    ctrl, m, Pe = FixedActions(), sim.measurements(), []
    for k in range(nblocks):
        if schedule is not None:
            sim.set_delays(schedule(k))
        m, _, info = sim.step_ctrl(ctrl, m)
        Pe.append(info["Pe"])
    return np.array(Pe)


def sim4(**kw):
    return RandDelaySim(CFG, PROF, np.full(K, D_MAX), noise_seed=SCRATCH["noise"], tau_e=TAU_E, ff=False, **kw)


# ---- check 1: with changes disabled, the larger buffer reproduces the constant-delay simulators exactly
def test_capacity_four_reproduces_constant_delay_simulators():
    for d in (0, 2, 4):
        ref = run(DirectSim(CFG, PROF, delay=d, noise_seed=SCRATCH["noise"], tau_e=TAU_E, ff=False), None, 60)
        s = sim4(); s.set_delays(np.full(K, d))
        assert np.array_equal(ref, run(s, None, 60)), d
    mixed = np.array([0, 1, 3, 4])
    ref = run(RandDelaySim(CFG, PROF, mixed, noise_seed=SCRATCH["noise"], tau_e=TAU_E, ff=False), None, 60)
    s = sim4(); s.set_delays(mixed)
    assert np.array_equal(ref, run(s, None, 60))


def test_switch_env_without_changes_is_the_FR_environment():
    a = ExtVecEnv(CFG, B=K, seed=3_000 + 99, tau_e=TAU_E, delay="rand")
    b = SwitchVecEnv(CFG, B=K, seed=3_000 + 99, tau_e=TAU_E, switch=False)
    for episode in range(2):
        oa, ob = a.reset(), b.reset()
        assert np.array_equal(oa, ob) and np.array_equal(a.last_delays, b.d0)
        for k in range(CFG.nb):
            ra, rb = a.step(A[k]), b.step(A[k])
            assert all(np.array_equal(x, y) for x, y in zip(ra[:3], rb[:3])), (episode, k)


# ---- check 2: a change to the same delay changes nothing; a real change leaves every pre-change sample unchanged
def test_same_delay_change_is_a_no_op_and_real_change_is_causal():
    kc = 200
    const = run(sim4(), lambda k: np.full(K, 1), 260)
    same = run(sim4(), lambda k: np.full(K, 1) if k < kc else np.full(K, 1), 260)
    assert np.array_equal(const, same)
    up = run(sim4(), lambda k: np.full(K, 1) if k < kc else np.full(K, 4), 260)
    assert np.array_equal(const[:kc], up[:kc]) and not np.array_equal(const[kc:], up[kc:])


# ---- check 3: the plant receives exactly u[n - 1 - d(n)]: one sample of base latency, no reset, no future command
def test_plant_input_is_the_delayed_command_in_both_directions():
    for d0, d1 in ((0, 4), (4, 0), (1, 3)):
        kc, nblk = 12, 25
        s = sim4(trace=True)
        delay_of_block = lambda k: np.full(K, d0 if k < kc else d1)
        run(s, delay_of_block, nblk)
        E, U = np.concatenate(s.tr["e"]), np.concatenate(s.tr["u"])           # (samples, B)
        x, ns = np.zeros((K, 5)), CFG.ns
        for n in range(nblk * ns):
            dn = delay_of_block(n // ns)
            assert np.allclose(E[n], s.d[n, s.idx] + x @ s.c, rtol=0, atol=1e-9), (d0, d1, n)
            src = n - 1 - dn                                                  # never >= n: causal
            u = np.where(src >= 0, U[np.maximum(src, 0), np.arange(K)], 0.0)
            x = x @ s.AT + u[:, None] * s.bu


# ---- check 4: per-environment change times, units, windows, and no delay or change indicator in the observation
def test_change_times_units_windows_and_observation():
    assert [d * 1000 / CFG.fs for d in DELAYS] == [0.0, 0.5, 1.0, 1.5, 2.0]
    assert CFG.nb == 375 and CFG.pre == 100 and CFG.ns * 1000 // CFG.fs == 20
    assert (K_CHANGE[0] * 0.02, K_CHANGE[1] * 0.02) == (3.0, 5.0)
    assert (CFG.t_block(K_CHANGE[0]), CFG.t_block(K_CHANGE[1])) == (1.5, 3.5)        # profile clock
    w = window(np.array([150, 250]), CFG.pre, 0, 25, CFG.nb - CFG.pre)
    assert w[0].tolist() == [50, 150] and w[-1].tolist() == [74, 174]
    a = SwitchVecEnv(CFG, B=K, seed=3_000 + 98, tau_e=TAU_E, switch=True)
    b = SwitchVecEnv(CFG, B=K, seed=3_000 + 98, tau_e=TAU_E, switch=False)
    oa, ob = a.reset(), b.reset()
    assert oa.shape == (K, 39) and np.array_equal(oa, ob)
    first = int(a.kc.min())
    for k in range(first + 3):
        assert np.array_equal(a.current_delays(), np.where(k >= a.kc, a.d1, a.d0))
        oa, ob = a.step(A[k])[0], b.step(A[k])[0]
        assert np.array_equal(a.sim.delays, np.where(k >= a.kc, a.d1, a.d0))
        if k < first:
            assert np.array_equal(oa, ob)                  # before any change the observations are identical


# ---- check 5: random-stream isolation and the intended distributions
def test_streams_are_isolated_and_distributions_as_intended():
    a = ExtVecEnv(CFG, B=K, seed=3_000 + 97, tau_e=TAU_E, delay="rand")
    b = SwitchVecEnv(CFG, B=K, seed=3_000 + 97, tau_e=TAU_E, switch=True)
    for _ in range(2):
        a.reset(); b.reset()
        assert np.array_equal(a.last_delays, b.d0)
        assert np.array_equal(a.sim.d, b.sim.d) and np.array_equal(a.sim.sn, b.sim.sn)
    e = SwitchVecEnv(CFG, B=16, seed=1234, tau_e=TAU_E, switch=True)
    d0, d1, kc = (np.concatenate(x) for x in zip(*[e.draw() for _ in range(3000)]))
    n = len(d0)
    assert (d1 != d0).all() and set(np.unique(d1)) == set(DELAYS)
    assert np.abs(np.bincount(d0, minlength=5) / n - 0.2).max() < 0.01
    assert np.abs(np.bincount(d1, minlength=5) / n - 0.2).max() < 0.01
    for v in DELAYS:                                          # d1 | d0 uniform over the other four values
        f = np.bincount(d1[d0 == v], minlength=5) / (d0 == v).sum()
        assert f[v] == 0 and np.abs(np.delete(f, v) - 0.25).max() < 0.02
    assert kc.min() == 150 and kc.max() == 250
    assert np.abs(np.bincount(kc - 150, minlength=101) / n - 1 / 101).max() < 0.004
    assert abs(np.corrcoef(kc, d0)[0, 1]) < 0.02 and abs(np.corrcoef(kc, d1)[0, 1]) < 0.02


# ---- check 6: a short training run with two effective updates moves the actor and replays exactly
def test_short_training_updates_and_replays():
    pols = []
    for _ in range(2):
        env = Track10(SwitchVecEnv(CFG, B=16, seed=3_000 + 96, tau_e=TAU_E, switch=True))
        pol, curve, n = train(env, 18_000, 96, hp=dict(HP), eval_fn=None)   # lr factors 2/3, 1/3, then 0
        assert n == 18_000 and curve == [] and len(env.rew) == 3
        pols.append(pol)
    W = [p.net.p for p in pols]
    assert all(np.array_equal(x, y) for x, y in zip(W[0], W[1])), "deterministic replay"
    assert np.abs(W[0][-2]).max() > 0 or np.abs(W[0][-1]).max() > 0, "the zero-initialised output layer moved"
