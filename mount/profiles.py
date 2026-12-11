"""Operating profiles: speed trajectory, cylinder-mode switches, excitation force.

F(t) = kappa*w^2*cos(2*theta) + sum_k A_k(t) (1 + cov*xi_k) cos(k*theta + phi_k), k = 1, 2.
The first term is the 2nd-order inertia force (independent of cylinder mode); A_1, A_2 are
prescribed order amplitudes that ramp linearly over tau_sw at each 4<->2 cylinder switch.
"""
import numpy as np

HELD_RPM = ((1500.0, 1700.0), (2300.0, 2500.0))  # steady speeds never used in training
HELD_RATE = (500.0, 650.0)                        # run-up rates [rpm/s] never used in training
SEV_A1 = (100.0, 200.0, 300.0, 400.0)             # severity grid: order-1 amplitude in 2-cyl mode [N]
SEV_TAU = (0.02, 0.05, 0.1, 0.2)                  # severity grid: switch ramp duration [s]


def _uniform_excluding(rng, n, lo, hi, holes):
    out = np.empty(n)
    for i in range(n):
        while True:
            v = rng.uniform(lo, hi)
            if not any(a <= v <= b for a, b in holes):
                break
        out[i] = v
    return out


def _uniform_in(rng, n, bands):
    b = np.asarray(bands)[rng.integers(len(bands), size=n)]
    return rng.uniform(b[:, 0], b[:, 1])


def make_profiles(cfg, K, split, seed, steady=None, lead=0.0):
    """K profiles. split: train | val | test_interp | test_extrap | test_sev.

    steady=dict(rpm0=(K,), m0=(K,)) overrides the split with constant-speed, no-switch profiles.
    lead > 0 announces each switch to the supervisor `lead` seconds before the amplitudes start to ramp.
    """
    rng = np.random.default_rng(seed)
    T, nb, fs = cfg.T, cfg.nb, cfg.fs
    t = (np.arange(T) - cfg.n_warm) / fs                   # profile time; t < 0 is the unscored warm-up
    sev = split == "test_sev"
    if sev:
        a1g, taug = np.meshgrid(SEV_A1, SEV_TAU, indexing="ij")
        reps = K // a1g.size
        assert reps * a1g.size == K, "K must be a multiple of 16 for test_sev"
        a1_2, tau = np.tile(a1g.ravel(), reps), np.tile(taug.ravel(), reps)
    else:
        a1_2 = rng.uniform(100, 400, K)
        tau = np.exp(rng.uniform(np.log(0.02), np.log(0.2), K))
    lo, hi = (3000.0, 4800.0) if split == "test_extrap" else (1000.0, 3000.0)
    if split in ("train", "val"):
        rpm0 = _uniform_excluding(rng, K, 1000, 3000, HELD_RPM)
        rate = _uniform_excluding(rng, K, 200, 1000, (HELD_RATE,))
    elif split == "test_extrap":
        rpm0, rate = rng.uniform(3000, 3400, K), rng.uniform(1000, 1400, K)
    else:
        rpm0, rate = _uniform_in(rng, K, HELD_RPM), rng.uniform(*HELD_RATE, K)
    runup = np.zeros(K, bool) if sev else rng.random(K) < 0.6
    t_r, d_r = rng.uniform(1.0, 3.0, K), rng.uniform(0.5, 2.0, K)
    sign = np.where(rng.random(K) < 0.5, 1.0, -1.0)
    sign = np.where(rpm0 + rate * d_r > hi, -1.0, np.where(rpm0 - rate * d_r < lo, 1.0, sign))
    if split == "test_extrap":   # accelerate only: every sample stays above the training speeds (>= 3000 rpm)
        sign = np.ones(K)
    ramp_t = np.clip(t[:, None] - t_r, 0, d_r) * runup
    rpm = np.clip(rpm0 + sign * rate * ramp_t, lo, hi)                      # (T, K)
    # cylinder mode m(t) in [0, 1]: 0 = four cylinders, 1 = two cylinders
    if sev:
        m0, n_sw, t_sw = np.zeros(K), np.ones(K, int), np.stack([np.full(K, 2.5), np.full(K, 9.0)])
    else:
        m0, n_sw = (rng.random(K) < 0.5).astype(float), rng.integers(1, 3, K)
        t_sw = np.stack([rng.uniform(1.0, 2.5, K), rng.uniform(3.5, 5.0, K)])
        t_sw[1, n_sw == 1] = 9.0
    if steady is not None:
        rpm = np.broadcast_to(np.asarray(steady["rpm0"], float), (T, K)).copy()
        m0, t_sw = np.broadcast_to(np.asarray(steady["m0"], float), (K,)), np.full((2, K), 9.0)
    r1 = np.clip((t[:, None] - t_sw[0]) / tau, 0, 1)
    r2 = np.clip((t[:, None] - t_sw[1]) / tau, 0, 1)
    m = np.where(m0 == 0, r1 - r2, 1 - r1 + r2)
    a2_4 = rng.uniform(80, 160, K)
    a2_2 = a2_4 * rng.uniform(0.4, 1.0, K)
    A1 = 10.0 + m * (a1_2 - 10.0)
    A2 = a2_4 + m * (a2_2 - a2_4)
    w = rpm * (2 * np.pi / 60)
    theta = np.cumsum(w, 0) / fs
    phi = rng.uniform(0, 2 * np.pi, (2, K))
    # cycle-to-cycle combustion variability: one draw per engine cycle (720 deg), interpolated
    cyc = theta / (4 * np.pi)
    i0, frac = cyc.astype(int), cyc % 1.0
    g = rng.standard_normal((2, int(cyc.max()) + 3, K))
    kk = np.arange(K)
    xi = [(1 - frac) * g[j][i0, kk] + frac * g[j][i0 + 1, kk] for j in range(2)]
    F = (cfg.kappa * w**2 * np.cos(2 * theta)
         + A1 * (1 + cfg.cov * xi[0]) * np.cos(theta + phi[0])
         + A2 * (1 + cfg.cov * xi[1]) * np.cos(2 * theta + phi[1]))
    # block-rate signals available to the supervisor, and evaluation windows
    tb = cfg.t_block(np.arange(nb))[:, None]                # decision instants
    t_c = t_sw - lead                                      # switch command as seen by the supervisor
    since = np.minimum(np.where(tb >= t_c[0], tb - t_c[0], 9.0), np.where(tb >= t_c[1], tb - t_c[1], 9.0))
    cmd = np.where(m0 == 0, (tb >= t_c[0]) & (tb < t_c[1]), ~((tb >= t_c[0]) & (tb < t_c[1]))).astype(float)
    since_ramp = np.minimum(np.where(tb >= t_sw[0], tb - t_sw[0], 9.0), np.where(tb >= t_sw[1], tb - t_sw[1], 9.0))
    rpm_b, rate_b = block_measurements(cfg, rpm)
    # evaluation-only ground truth: block k is a run-up block if the speed changes DURING block k
    rate_true = (rpm[cfg.ns - 1::cfg.ns] - rpm[::cfg.ns]) * fs / (cfg.ns - 1)
    post = since_ramp < 0.5
    ramp = np.abs(rate_true) > 1.0
    steady = ~ramp & (tb >= 1.0) & (since_ramp >= 1.0) & _settled(ramp)
    # complex order amplitudes of F at the first sample (only for converged starts in mount.analysis)
    Fc0 = np.stack([A1[0] * np.exp(1j * phi[0]), cfg.kappa * w[0]**2 + A2[0] * np.exp(1j * phi[1])])
    return dict(K=K, split=split, rpm=rpm, theta=theta, F=F, Fc0=Fc0, rpm_b=rpm_b, rate_b=rate_b, rate_true=rate_true, cmd=cmd,
                since=since, post=post, ramp=ramp, steady=steady,
                # commanded ramp time, known to the engine controller once it has issued a switch (ablation only):
                # log-scaled to [-1, 1] over [20, 200] ms, 0 before the first command
                tau_obs=np.where(since < 8.9, (np.log10(tau) + 1.2) / 0.5, 0.0),
                meta=dict(a1_2=a1_2, tau=tau, rpm0=rpm0, rate=rate * runup, t_sw=t_sw, m0=m0))


def block_measurements(cfg, rpm):
    """CAUSAL speed signals for the supervisor at decision k (start of block k, sample k*ns):
    speed at the last completed sample k*ns - 1 and its backward difference over the previous block.
    No sample at or after the decision instant is used (tests/test_mount.py checks this)."""
    nb = rpm.shape[0] // cfg.ns
    rpm_b = rpm[np.maximum(np.arange(nb) * cfg.ns - 1, 0)]
    rate_b = np.vstack([np.zeros((1,) + rpm.shape[1:]), np.diff(rpm_b, axis=0) * cfg.fs / cfg.ns])
    return rpm_b, rate_b


def _settled(ramp, n=25):
    """True where no speed ramp occurred in the previous n blocks (0.5 s)."""
    c = np.cumsum(np.vstack([np.zeros((1, ramp.shape[1])), ramp]), 0)
    idx = np.maximum(np.arange(ramp.shape[0]) - n, 0)
    return (c[1:] - c[idx]) == 0
