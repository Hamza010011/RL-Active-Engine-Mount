"""Run with: python -m pytest -q   (about 5 s)."""
import numpy as np
import pytest
from dataclasses import replace
from mount import Cfg, plant
from mount.analysis import floquet_limit, floquet_radius, stability_limit
from mount.env import ActiveMountEnv, MountVecEnv
from mount.profiles import block_measurements, make_profiles
from mount.rl import MLP, PPO, SAC, TD3
from mount.sim import Fixed, OpenLoop, Sim, evaluate, rollout

cfg = Cfg()


def steady(c, rpm, m0, **kw):
    n = len(rpm)
    return make_profiles(c, n, "train", 0, steady=dict(rpm0=rpm, m0=np.full(n, m0)), **kw)


def test_modes_match_closed_form():
    eig = np.linalg.eigvals(plant.continuous(replace(cfg, bm=0.0, bs=0.0))[0])
    num = np.unique(np.round(np.abs(eig.imag[np.abs(eig.imag) > 1]) / (2 * np.pi), 6))
    assert np.allclose(num, plant.undamped_modes(cfg), rtol=1e-6)


def test_passive_response_matches_analytical_transmissibility():
    c = replace(cfg, cov=0.0, sens_std=0.0, t_ep=8.0)
    rpm = np.array([1020.0, 1620.0, 2400.0, 3360.0])    # whole numbers of cycles in the 1 s window
    prof = steady(c, rpm, 1)
    sim = Sim(c, prof)
    d = sim.d[-c.fs:]                                    # last second: start-up transient has decayed
    for j, r in enumerate(rpm):
        th = prof["theta"][-c.fs:, j]
        amp = [2 * abs(np.mean(d[:, j] * np.exp(-1j * k * th))) for k in (1, 2)]
        ref = np.abs(plant.passive_transmissibility(c, np.array([1, 2]) * r / 60) * prof["Fc0"][:, j])
        assert np.allclose(amp, ref, rtol=0.02), (r, amp, ref)


def test_warm_up_from_zero_weights_converges_without_privileged_start():
    c = replace(cfg, cov=0.0, sens_std=0.0)
    prof = steady(c, np.array([1200.0, 2000.0, 3000.0]), 1)
    sim = Sim(c, prof, m_scale=0.7, k_scale=1.3)
    assert (sim.w0 == 0).all()                       # default start: zero weights, no true-plant information
    m, out = evaluate(c, prof, Fixed(5e-4))
    assert (m["atten_db"] < -35).all() and out["wd"].sum() == 0    # floor: cross-order weight ripple


def test_adaptation_time_constant_is_one_over_mu():
    """From zero weights, the residual amplitude of one order decays as exp(-mu n) at high speed."""
    c = replace(cfg, cov=0.0, sens_std=0.0, t_warm=0.0, pre0=0, mu_min=1e-6)
    prof = steady(c, np.array([3000.0]), 0)
    sim = Sim(c, prof)
    mu = 2e-3
    out = rollout(sim, Fixed(mu))
    t = (np.arange(c.nb) + 0.5) * c.ns / c.fs
    sel = (t > 0.3) & (t < 1.0)
    slope = np.polyfit(t[sel], np.log(out["Pe"][sel, 0]), 1)[0]        # power decays at 2 mu fs
    assert slope == pytest.approx(-2 * mu * c.fs, rel=0.15)


def test_step_range_spans_the_stability_limit():
    lim = stability_limit(cfg, [1000.0, 3400.0])
    assert cfg.mu_min < lim[0] < cfg.mu_max and lim[1] > lim[0]
    assert lim[0] == pytest.approx(7.3e-3, rel=0.2)


def test_phase_error_beyond_90_degrees_diverges():
    prof = make_profiles(cfg, 4, "val", 1)
    ok = evaluate(cfg, prof, Fixed(2e-3), phase_err_deg=60.0)[0]
    bad = evaluate(cfg, prof, Fixed(2e-3), phase_err_deg=100.0)[0]
    assert ok["wd"].sum() == 0 and (ok["atten_db"] < 0).all()
    assert bad["wd"].sum() > 0 or (bad["atten_db"] > 0).all()


def test_copies_share_data_and_runs_are_deterministic():
    prof = make_profiles(cfg, 3, "val", 2)
    a = evaluate(cfg, prof, Fixed(3e-3), rep=2)[0]["J"]
    b = evaluate(cfg, prof, Fixed(3e-3))[0]["J"]
    assert np.allclose(a[:3], a[3:]) and np.allclose(a[:3], b)


def test_splits_hold_out_speeds_and_rates():
    tr = make_profiles(cfg, 200, "train", 0)["meta"]
    ti = make_profiles(cfg, 200, "test_interp", 0)["meta"]
    te = make_profiles(cfg, 200, "test_extrap", 0)["meta"]
    held = lambda r: ((r >= 1500) & (r <= 1700)) | ((r >= 2300) & (r <= 2500))
    assert not held(tr["rpm0"]).any() and held(ti["rpm0"]).all() and (te["rpm0"] >= 3000).all()
    r = tr["rate"][tr["rate"] > 0]
    assert not ((r >= 500) & (r <= 650)).any() and (te["rate"][te["rate"] > 0] >= 1000).all()


def test_speed_observations_are_causal():
    """Changing every speed sample at or after a decision instant must not change that decision's inputs."""
    rng = np.random.default_rng(0)
    rpm = make_profiles(cfg, 6, "train", 3)["rpm"]
    rb, ra = block_measurements(cfg, rpm)
    for k in rng.integers(1, cfg.nb, 20):
        alt = rpm.copy()
        alt[k * cfg.ns:] += rng.normal(0, 500, alt[k * cfg.ns:].shape)
        rb2, ra2 = block_measurements(cfg, alt)
        assert np.array_equal(rb[:k + 1], rb2[:k + 1]) and np.array_equal(ra[:k + 1], ra2[:k + 1])
    p = make_profiles(cfg, 6, "train", 3)                # the profile generator uses the same function
    assert np.array_equal(p["rpm_b"], rb) and np.array_equal(p["rate_b"], ra)


def test_ramp_time_observation_appears_only_with_the_command():
    """Ramp-time ablation: the ninth observation is 0 until the first switch command and then the scaled commanded ramp time;
    the other eight observations are unchanged."""
    p = make_profiles(cfg, 16, "train", 5, lead=0.1)
    tau = p["meta"]["tau"]
    before = p["since"] >= 8.9                                  # no command issued yet
    assert np.all(p["tau_obs"][before] == 0.0)
    exp = np.broadcast_to((np.log10(tau) + 1.2) / 0.5, p["tau_obs"].shape)
    assert np.allclose(p["tau_obs"][~before], exp[~before]) and np.abs(exp).max() <= 1.0 + 1e-9
    a, b = Sim(cfg, p), Sim(cfg, p, obs_tau=True)
    from mount.sim import features
    fa, fb = features(a.measurements()), features(b.measurements())
    assert fb.shape[1] == fa.shape[1] + 1 and np.array_equal(fa, fb[:, :8])


def test_extrapolation_set_lies_entirely_outside_training():
    p = make_profiles(cfg, 64, "test_extrap", 7)
    tr = make_profiles(cfg, 64, "train", 7)
    scored = slice(cfg.pre * cfg.ns, None)
    assert p["rpm"][scored].min() >= 3000.0 >= tr["rpm"].max()
    r, r_tr = p["meta"]["rate"], tr["meta"]["rate"]             # prescribed ramp rates (0 = no ramp)
    assert r[r > 0].min() >= 1000.0 >= r_tr.max()
    d = np.diff(p["rpm"], axis=0)                               # every speed change is an increase
    assert (d >= -1e-9).all()


def test_open_loop_knots_align_with_scored_decisions():
    """Each knot of an open-loop step sequence covers exactly `hold` scored decisions, starting with the first."""
    prof = make_profiles(cfg, 2, "val", 4)
    hold, n = 5, cfg.nb - cfg.pre
    lg = np.repeat(np.linspace(-3.9, -1.6, n // hold)[:, None], 2, 1)    # distinct value per knot
    out = evaluate(cfg, prof, OpenLoop(lg, hold))[1]
    assert np.allclose(np.log10(out["mu"]), np.repeat(lg, hold, 0))


def test_vss_warms_up_like_every_other_controller():
    prof = make_profiles(cfg, 3, "val", 5)
    a = Sim(cfg, prof, vss=(0.999, 1e-4, 7.3e-3))
    b = Sim(cfg, prof)
    assert np.array_equal(a.w, b.w) and np.array_equal(a.x, b.x) and (a.mu_s == cfg.mu_pre).all()


def test_floquet_limit_agrees_with_the_empirical_scan_at_1000_rpm():
    f = floquet_limit(cfg, 1000.0)
    assert floquet_radius(cfg, 1000.0, 0.98 * f) < 1 < floquet_radius(cfg, 1000.0, 1.02 * f)
    scan = stability_limit(cfg, [1000.0])[0]
    assert scan <= f <= scan * 10 ** (3 / 48)           # within one step of the 49-point grid


def test_env_api():
    env = MountVecEnv(cfg, 4, seed=0)
    o = env.reset()
    assert o.shape == (4, 8) and np.isfinite(o).all()
    n, done = 0, False
    while not done:
        o, r, done, info = env.step(np.zeros(4))
        n += 1
    assert n == cfg.nb - cfg.pre and r.shape == (4,) and (r <= 0).all()
    e = ActiveMountEnv(cfg, seed=0)
    o, info = e.reset(seed=1)
    o2, r, term, trunc, info = e.step(np.array([0.3], np.float32))
    assert o.shape == (8,) and o.dtype == np.float32 and isinstance(r, float) and not term and not trunc
    import mount.env as menv                            # declared observation space follows the ramp-time option;
    box = type("Box", (), {"__init__": lambda self, lo, hi, shape, dtype: setattr(self, "shape", shape)})
    saved, menv.spaces = menv.spaces, menv.spaces or type("spaces", (), {"Box": box})   # stub if gymnasium is absent
    try:
        for obs_tau in (False, True):
            e = ActiveMountEnv(cfg, seed=0, obs_tau=obs_tau)
            o, _ = e.reset()
            assert o.shape == e.observation_space.shape == (8 + obs_tau,)
            assert e.step(np.zeros(1, np.float32))[0].shape == (8 + obs_tau,)
    finally:
        menv.spaces = saved


def _fd(loss, params, grads, rng, n=6, h=1e-5):
    err = 0.0
    for P, G in zip(params, grads):
        for _ in range(n):
            i = tuple(rng.integers(s) for s in P.shape)
            old = P[i]
            P[i] = old + h; lp = loss()
            P[i] = old - h; lm = loss()
            P[i] = old
            err = max(err, abs((lp - lm) / (2 * h) - G[i]))
    return err


def test_policy_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    s, eps = rng.standard_normal((32, 8)), rng.standard_normal((32, 1))
    sac = SAC(8, 0)
    sac.pi.p[-2] *= 10                                   # move away from the near-zero initial output
    L, _, g = sac.actor_loss_grad(s, eps, 0.3)
    assert _fd(lambda: sac.actor_loss_grad(s, eps, 0.3)[0], sac.pi.p, g, rng) < 1e-6
    td3 = TD3(8, 0)
    td3.pi.p[-2] *= 10
    assert _fd(lambda: td3.actor_loss_grad(s)[0], td3.pi.p, td3.actor_loss_grad(s)[1], rng) < 1e-6
    ppo = PPO(8, 0, ent=0.01)
    a, ad = rng.standard_normal(32), rng.standard_normal(32)
    lp0 = ppo.logp(s, a)[0] + 0.1 * rng.standard_normal(32)
    params = ppo.pi.p + [ppo.ls]
    assert _fd(lambda: ppo.pi_loss_grad(s, a, ad, lp0)[0], params, ppo.pi_loss_grad(s, a, ad, lp0)[1], rng) < 1e-6


# ---------------------------------------------------------------- revision 3: history features and residual supervisor
def test_history_features_reconstruct_the_disturbance_and_latch_before_each_command():
    from mount.sim import Fixed, rollout, HIST_FLOOR, HIST_CLIP
    p = make_profiles(cfg, 6, "train", 11)
    a, b = Sim(cfg, p, noise_seed=3), Sim(cfg, p, noise_seed=3, hist=True)
    oa, ob = rollout(a, Fixed(4e-3)), rollout(b, Fixed(4e-3))
    assert np.array_equal(oa["cost"], ob["cost"])               # observation only: control unchanged
    # with the exact nominal model, d-hat = passive force + sensor noise; replicate demodulation, smoothing and latching
    ns, K = cfg.ns, p["K"]
    Dh, A, latch, prev = np.zeros((K, 4)), [np.zeros((K, 2))], np.full((K, 2), np.nan), p["since"][0].copy()
    for k in range(cfg.nb):
        sl = slice(k * ns, (k + 1) * ns)
        Dh += cfg.obs_beta * (2 * np.einsum("jk,jkq->kq", b.d[sl] + b.sn[sl], b.R[sl]) / ns - Dh)
        now = p["since"][min(k + 1, cfg.nb - 1)]
        new = now < prev
        latch[new] = A[-1][new]
        A.append(np.stack([np.hypot(Dh[:, 0], Dh[:, 1]), np.hypot(Dh[:, 2], Dh[:, 3])], 1)); prev = now
    assert np.allclose(b.Dh, Dh, atol=1e-9) and np.allclose(b.latch, latch, equal_nan=True)
    two = (np.diff(p["since"], axis=0) < 0).sum(0) >= 2               # profiles with a second command re-latch
    assert np.isfinite(latch).any() and two.any()
    h = b.hist_features()
    r = np.log((A[-1] + HIST_FLOOR) / (np.nan_to_num(latch) + HIST_FLOOR))
    assert np.allclose(np.stack([h["H1"], h["H2"]], 1), np.where(np.isnan(latch), 0, np.clip(r, -HIST_CLIP, HIST_CLIP) / HIST_CLIP))
    c = Sim(cfg, p, noise_seed=3, hist=True)                    # before any command the features are exactly zero
    m = c.measurements()
    none = p["since"][cfg.pre] >= 8.9
    assert none.any() and np.all(m["H1"][none] == 0) and np.all(m["H2"][none] == 0)


def test_extended_schedule_and_zero_residual_reduce_to_the_schedule():
    from mount.sim import Fixed, Schedule, Residual, residual_mu, rollout, RES_BOUND
    p = make_profiles(cfg, 6, "train", 12)
    q = np.array([-2.4, 0.2, -0.3, 0.6, 0.15, 0.3, 0.1, -0.2])
    base = rollout(Sim(cfg, p, noise_seed=4), Schedule(q))["mu"]
    ext = rollout(Sim(cfg, p, noise_seed=4, hist=True), Schedule(np.r_[q, 0.0, 0.0]))["mu"]
    res = rollout(Sim(cfg, p, noise_seed=4), Residual([lambda o: np.zeros(len(o))], q[None]))["mu"]
    assert np.array_equal(base, ext) and np.array_equal(base, res)
    assert np.allclose(residual_mu(cfg, np.array([3e-3, 3e-3]), np.array([1.0, -5.0])), [3e-3 * 4, 3e-3 / 4])
    assert abs(RES_BOUND - np.log(4)) < 1e-12
    env = MountVecEnv(cfg, 4, seed=0, obs_hist=True)
    assert env.reset().shape == (4, 10) and env.obs_dim == 10
    env = MountVecEnv(cfg, 4, seed=0, base=q)
    env.reset()
    mu_b = Schedule(q)(env.sim, env.m)
    _, _, _, info = env.step(np.zeros(4))
    assert np.allclose(info["mu"], np.clip(mu_b, cfg.mu_min, cfg.mu_max))
