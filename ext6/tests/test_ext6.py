"""Development checks for Plan 6 (scratch seeds only; never the reserved bank)."""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import CFG, make_profiles                              # noqa: E402
from harmonic.direct import DirectSim, rollout_direct              # noqa: E402
from harmonic.policy import make_sim                               # noqa: E402
from harmonic.ppo import train, PPON                               # noqa: E402
from ext5.env import ExtVecEnv, RandDelaySim, SeedHistPolicies, LAGSETS, hist_dim   # noqa: E402
from ext6 import config6 as C                                      # noqa: E402
from ext6.evaluate import episode_metrics, passive_metrics        # noqa: E402

PROF = make_profiles(CFG, 4, "test_interp", C.SCRATCH["interp"])


def _zero_pol(dim):
    return PPON(dim, 12, 0, std0=0.02).policy()


def test_config():
    assert C.ORDER == ("F0", "FR", "H0", "HR") and len(C.SEEDS) == 10 and C.SEEDS[0] == 6100 and C.SEEDS[-1] == 6109
    assert C.ARMS["H0"]["lags"] == C.ARMS["HR"]["lags"] == "dense12" and C.ARMS["F0"]["lags"] == C.ARMS["FR"]["lags"] == "none"
    assert hist_dim(LAGSETS["dense12"]) == 615 and hist_dim(()) == 39
    assert C.EVAL_DELAYS == (0, 1, 2, 3, 4, 5, 6, 8) and C.D2 == 4 and abs(C.ALPHA - 0.00625) < 1e-15
    assert C.HP == dict(lr=1e-3, std0=0.02) and C.STEPS == 3_000_000
    assert not set(C.BANK.values()) & set(C.SCRATCH.values())
    assert all(os.path.basename(f) in {"config6.py", "train.py", "evaluate.py", "analyze.py", "freeze.py", "__init__.py"}
               for f in C.CODE_FILES if "/ext6/" in f)


def test_policy_sizes():
    for lags, n in (("none", 7_500), ("dense12", 44_364)):
        p = PPON(hist_dim(LAGSETS[lags]), 12, 0).pi
        assert sum(w.size for w in p.p) == n


def test_delay_buffer_up_to_4ms():
    """RandDelaySim with every delay d equals DirectSim(delay=d), through 8 samples (4 ms)."""
    for d in (0, 1, 5, 8):
        pol = [_zero_pol(39)]
        rng = np.random.default_rng(d)
        for w in pol[0].net.p:
            w += 0.05 * rng.standard_normal(w.shape)              # a non-trivial deterministic policy
        a = RandDelaySim(CFG, PROF, np.full(4, d), rep=1, noise_seed=7, ff=False)
        b = make_sim("modelfree", CFG, PROF, rep=1, noise_seed=7, delay=d)
        oa = rollout_direct(a, SeedHistPolicies(CFG, pol, 4))
        ob = rollout_direct(b, SeedHistPolicies(CFG, pol, 4))
        assert np.array_equal(oa["cost"], ob["cost"]) and np.array_equal(oa["Pe"], ob["Pe"]), d


def test_zero_start_is_passive():
    """The initial deterministic policy outputs zero; from zero coefficients the mount stays passive at any delay."""
    for d in (0, 8):
        s = make_sim("modelfree", CFG, PROF, rep=1, noise_seed=3, delay=d)
        out = rollout_direct(s, SeedHistPolicies(CFG, [_zero_pol(615)], 4, LAGSETS["dense12"]))
        assert np.allclose(out["Pe"], s.Pd[CFG.pre:, s.idx], rtol=1e-12, atol=1e-9) and (out["Pu"] == 0).all()


def test_metrics_against_arrays():
    s = make_sim("modelfree", CFG, PROF, rep=2, noise_seed=3, delay=2)
    out = rollout_direct(s, SeedHistPolicies(CFG, [_zero_pol(39), _zero_pol(39)], 4))
    r = episode_metrics(s, out, 2, 4, raw_blocks=True, windows_abs=True)
    assert np.allclose(r["P"], out["Pe"].mean(0).reshape(2, 4)) and np.allclose(r["P"], r["Ppass"])
    assert np.allclose(r["Ju"], r["P"] / s.Pbar[s.idx].reshape(2, 4)) and r["blk_Pe"].shape == (CFG.nb - CFG.pre, 2, 4)
    pm = passive_metrics(s, 4)
    assert np.allclose(pm["P"][0], r["Ppass"][0]) and np.allclose(pm["J"][0], r["J"][0])


def test_paired_streams_and_seed_mapping():
    """Same seed ID: identical profiles and sensor noise with or without delay randomisation or history."""
    envs = [ExtVecEnv(CFG, B=4, seed=C.ENV_SEED_OFFSET + 6100, delay=dl, lags=LAGSETS[lg])
            for dl, lg in (("nominal", "none"), ("rand", "none"), ("nominal", "dense12"), ("rand", "dense12"))]
    for e in envs:
        e.reset()
    for e in envs[1:]:
        assert np.array_equal(e.sim.prof["F"], envs[0].sim.prof["F"]) and np.array_equal(e.sim.sn, envs[0].sim.sn)
    assert (envs[0].last_delays == 0).all() and envs[1].last_delays.max() <= 4
    assert np.array_equal(envs[1].last_delays, envs[3].last_delays)


def test_final_checkpoint_and_determinism():
    """eval_fn=None returns the final policy after the full budget, without scoring; reruns are identical."""
    runs = []
    for _ in range(2):
        env = ExtVecEnv(CFG, B=16, seed=C.ENV_SEED_OFFSET + C.DEV_TRAIN_SEED, delay="rand")
        pol, curve, n = train(env, 6000, C.DEV_TRAIN_SEED, hp=dict(C.HP), eval_fn=None)
        assert curve == [] and n == 6000
        runs.append(pol)
    assert all(np.array_equal(a, b) for a, b in zip(runs[0].net.p, runs[1].net.p))


def test_iqm_and_signflip_enumeration():
    x = np.arange(1.0, 11.0)
    assert (0.5 * x[2] + x[3:7].sum() + 0.5 * x[7]) / 5 == 5.5
    import itertools
    S = np.array(list(itertools.product((1.0, -1.0), repeat=10)))
    c = np.full(10, -1.0)
    assert len(S) == 1024 and ((S @ c / 10) <= c.mean() + 1e-12).mean() == 1 / 1024
