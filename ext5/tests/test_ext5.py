"""Tests of the plan-5 extension (ext5/env.py). Run: python3 -m pytest -q ext5/tests
(kept apart from tests/, whose count belongs to the frozen plans)."""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from mount import Cfg                                               # noqa: E402
from mount.profiles import make_profiles                            # noqa: E402
from harmonic.direct import DirectSim, rollout_direct               # noqa: E402
from harmonic.policy import Law, DirectVecEnv                       # noqa: E402
from ext5.env import RandDelaySim, HistLaw, ExtVecEnv, LAGSETS, PER_LAG, BASE_DIM, hist_dim   # noqa: E402

CFG = Cfg()
KEYS = ("cost", "Pe", "Pu", "peak", "wd", "startup_Pe")


class Lin:
    """A non-trivial model-free-style law: C_fb <- 0.9 C_fb - 0.4 e^{i 0.3} E_hat (stable on most profiles)."""
    def __call__(self, sim, m):
        return 0.9 * m["Cfb"] - 0.4 * np.exp(0.3j) * m["E"], np.zeros_like(m["Cfb"])


def test_equal_delays_reproduce_directsim():
    prof = make_profiles(CFG, 4, "train", 21)
    for d in (0, 2, 4):
        a = rollout_direct(DirectSim(CFG, prof, delay=d, noise_seed=5, ff=False), Lin())
        b = rollout_direct(RandDelaySim(CFG, prof, np.full(4, d), noise_seed=5, ff=False), Lin())
        for q in KEYS:
            assert np.array_equal(a[q], b[q]), (d, q)


def test_mixed_delays_match_each_environment():
    prof = make_profiles(CFG, 5, "train", 22)
    dl = np.array([0, 4, 1, 3, 2])
    b = rollout_direct(RandDelaySim(CFG, prof, dl, noise_seed=6, ff=False), Lin())
    for d in set(dl.tolist()):
        a = rollout_direct(DirectSim(CFG, prof, delay=d, noise_seed=6, ff=False), Lin())
        cols = dl == d
        for q in KEYS:
            assert np.allclose(a[q][:, cols], b[q][:, cols], rtol=1e-12, atol=1e-12), (d, q)


def test_extvecenv_nominal_without_history_is_directvecenv():
    e0, e1 = DirectVecEnv(CFG, "modelfree", B=4, seed=3007), ExtVecEnv(CFG, B=4, seed=3007)
    rng = np.random.default_rng(0)
    for _ in range(2):                                              # two episodes: same profile/noise stream
        o0, o1 = e0.reset(), e1.reset()
        assert np.array_equal(o0, o1)
        for _ in range(30):
            a = rng.uniform(-0.3, 0.3, (4, 12))
            r0, r1 = e0.step(a), e1.step(a)
            assert np.array_equal(r0[0], r1[0]) and np.array_equal(r0[1], r1[1])


def test_randomised_env_keeps_profile_stream_and_draws_all_delays():
    e0, e1 = DirectVecEnv(CFG, "modelfree", B=16, seed=3001), ExtVecEnv(CFG, B=16, seed=3001, delay="rand")
    seen = set()
    for _ in range(3):
        e0.reset(); e1.reset()
        assert np.array_equal(e0.sim.d, e1.sim.d) and np.array_equal(e0.sim.sn, e1.sim.sn)
        seen |= set(e1.last_delays.tolist())
    assert seen == {0, 1, 2, 3, 4}


def _m_seq(n, B=3, seed=0, rot=(0.0, 0.0)):
    """Synthetic measurement sequence; every phasor of order k rotated by the constant angle rot[k]."""
    rng = np.random.default_rng(seed)
    z = lambda: (rng.normal(size=(B, 2)) + 1j * rng.normal(size=(B, 2))) * 80.0
    R = np.exp(1j * np.asarray(rot))[None, :]
    out = []
    for k in range(n):
        out.append(dict(Cfb=z() * R, E=z() * R, C_lat=z() * R, has_lat=rng.random(B) > 0.3, rpm=rng.uniform(1000, 3000, B),
                        rate=rng.normal(0, 500, B), mode=(rng.random(B) > 0.5).astype(float), since=rng.random(B),
                        lat_dir=np.sign(rng.normal(size=B)), rms=rng.uniform(1, 50, B)))
    return out


def _run(law, ms, seed=1):
    rng, obs = np.random.default_rng(seed), []
    for m in ms:
        obs.append(law.obs(m))
        law(None, m, rng.uniform(-1, 1, (len(m["rpm"]), 12)))
    return obs


def test_history_without_lags_is_law():
    ms = _m_seq(6)
    a, b = _run(Law("modelfree", CFG), ms), _run(HistLaw(CFG, ()), ms)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_history_features_are_rotation_invariant():
    for lags in (LAGSETS["dense12"], LAGSETS["spaced"]):
        a = _run(HistLaw(CFG, lags), _m_seq(30, seed=4))
        b = _run(HistLaw(CFG, lags), _m_seq(30, seed=4, rot=(1.1, -2.3)))
        assert all(np.allclose(x, y, atol=1e-10) for x, y in zip(a, b))
        assert a[-1].shape == (3, hist_dim(lags))


def test_history_keeps_phase_evolution_across_lags():
    """Rotating only the past frames (not a common rotation) must change the cross-lag features."""
    lags = (1, 2)
    ms = _m_seq(3, seed=7)
    ms_rot = [dict(m) for m in ms]
    for k in (0, 1):
        for q in ("Cfb", "E", "C_lat"):
            ms_rot[k][q] = ms[k][q] * np.exp(0.8j)
    a, b = _run(HistLaw(CFG, lags), ms), _run(HistLaw(CFG, lags), ms_rot)
    cross = slice(BASE_DIM + BASE_DIM, BASE_DIM + BASE_DIM + 8)       # lag 1 cross-lag block
    assert np.allclose(a[2][:, :BASE_DIM + BASE_DIM], b[2][:, :BASE_DIM + BASE_DIM])   # per-frame features unchanged
    assert not np.allclose(a[2][:, cross], b[2][:, cross])


def test_padding_validity_and_double_obs():
    law, ms = HistLaw(CFG, (1, 3)), _m_seq(5, seed=9)
    o = law.obs(ms[0])
    assert np.all(o[:, BASE_DIM:] == 0.0)                            # no past frames yet
    law.obs(ms[0])                                                   # a second obs() must not push a frame
    law(None, ms[0], np.zeros((3, 12)))
    o = law.obs(ms[1])
    v1, v3 = BASE_DIM + PER_LAG - 1, BASE_DIM + 2 * PER_LAG - 1
    assert np.all(o[:, v1] == 1.0) and np.all(o[:, v3] == 0.0)
    for k in (1, 2):
        law(None, ms[k], np.zeros((3, 12)))
        o = law.obs(ms[k + 1])
    assert np.all(o[:, v3] == 1.0) and len(law.hist) == 3
    assert np.array_equal(o[:, BASE_DIM:2 * BASE_DIM], law.hist[-1][0])   # lag 1 = the previous decision's features


def test_boot_contrast_matches_frozen_bootstrap_and_interaction():
    from harmonic.fresh3 import boot
    from ext5.stats import boot_contrast
    rng = np.random.default_rng(3)
    X, Y = rng.uniform(0.02, 0.2, (10, 16)), rng.uniform(0.02, 0.2, (1, 16))
    a = boot(X, Y, "ratio", alpha=0.05, n=20_000, seed=9)
    b = boot_contrast([X, Y], [1, -1], alpha=0.05, n=20_000, seed=9, seeds="independent")
    assert np.allclose(a, b, rtol=0, atol=1e-9)
    # interaction of four arrays: point estimate is the difference of the two dB ratios
    A, B, C, D = (rng.uniform(0.02, 0.2, (10, 16)) for _ in range(4))
    r = boot_contrast([A, B, C, D], [1, -1, -1, 1], n=2_000, seed=1)
    db = lambda Z: 10 * np.log10(Z.mean())
    assert np.isclose(r[0], (db(A) - db(B)) - (db(C) - db(D))) and r[1] < r[0] < r[2]


def test_boot_contrast_pairs_seed_ids_across_arrays():
    """Paired seeds: one draw of seed IDs for every multi-seed array. If Y = c X element-wise, every paired resample
    gives exactly 10 log10(1/c); independent seed draws do not. Single-row arrays keep their row; unequal seed counts
    are refused; the linear scale gives differences of means."""
    import pytest
    from ext5.stats import boot_contrast
    rng = np.random.default_rng(5)
    X = rng.uniform(0.02, 0.2, (10, 16)) * rng.uniform(0.5, 2.0, (10, 1))      # strong seed effect
    r = boot_contrast([X, 2 * X], [1, -1], n=4_000, seed=2)
    assert np.allclose(r[:3], -10 * np.log10(2), atol=1e-9)
    ri = boot_contrast([X, 2 * X], [1, -1], n=4_000, seed=2, seeds="independent")
    assert ri[2] - ri[1] > 1.0
    # a deterministic reference (one row) against a multi-seed arm, and the interaction of four arms
    R = rng.uniform(0.02, 0.2, (1, 16))
    assert boot_contrast([X, R], [1, -1], n=2_000, seed=3)[1] < boot_contrast([X, R], [1, -1], n=2_000, seed=3)[2]
    r4 = boot_contrast([X, 2 * X, 3 * X, 6 * X], [1, -1, -1, 1], n=2_000, seed=4)
    assert np.allclose(r4[:3], 0.0, atol=1e-9)
    with pytest.raises(AssertionError):
        boot_contrast([X, X[:9]], [1, -1], n=100)
    # linear scale: difference of means, values may be zero or negative
    Z = X - 0.1
    rl = boot_contrast([Z, Z + 0.25], [1, -1], n=2_000, seed=5, scale="linear")
    assert np.allclose(rl[:3], -0.25, atol=1e-12)


def test_seed_history_policies_without_lags_match_frozen_evaluation():
    """FF arms are evaluated with SeedHistPolicies(lags=()); it must equal plan 4's SeedPolicies exactly."""
    from harmonic.ppo import PolicyN
    from harmonic.fresh4 import SeedPolicies
    from ext5.env import SeedHistPolicies
    prof = make_profiles(CFG, 4, "train", 31)
    pols = [PolicyN.load(os.path.join(ROOT, "results_ext", "pilot", "policies", f"modelfree_{i}.npz")) for i in (0, 1)]
    for d in (0, 4):
        a = rollout_direct(DirectSim(CFG, prof, rep=2, delay=d, noise_seed=8, ff=False), SeedPolicies(pols, 4))
        b = rollout_direct(DirectSim(CFG, prof, rep=2, delay=d, noise_seed=8, ff=False), SeedHistPolicies(CFG, pols, 4, ()))
        for q in KEYS:
            assert np.array_equal(a[q], b[q]), (d, q)


def test_delay_step_rollout():
    from harmonic.ppo import PolicyN
    from ext5.env import SeedHistPolicies
    from ext5.fresh5 import rollout_switch
    prof = make_profiles(CFG, 4, "train", 32)
    pol = [PolicyN.load(os.path.join(ROOT, "results_ext", "pilot", "policies", "modelfree_0.npz"))]
    ctrl = lambda: SeedHistPolicies(CFG, pol, 4, ())

    def run(start, k_sw, d1):
        s = RandDelaySim(CFG, prof, np.full(4, 4), noise_seed=9, ff=False)
        s.set_delays(np.full(4, start))
        return rollout_switch(s, ctrl(), k_sw, d1)
    ref = rollout_direct(DirectSim(CFG, prof, delay=0, noise_seed=9, ff=False), ctrl())["cost"]
    c0 = run(0, None, 4)
    assert np.allclose(c0, ref, rtol=1e-12, atol=1e-12) and c0.max() < 1   # buffer of 4 samples, delay 0 = DirectSim(0)
    assert np.array_equal(run(0, 50, 0), c0)                           # a "step" to the same delay changes nothing
    c = run(0, 50, 4)
    assert np.array_equal(c[:50], c0[:50]) and np.abs(c[50:] - c0[50:]).max() > 1e-3
    assert np.array_equal(run(4, None, 0), rollout_direct(DirectSim(CFG, prof, delay=4, noise_seed=9, ff=False), ctrl())["cost"])
