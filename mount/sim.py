"""Vectorised notch-FxLMS simulation at cfg.fs with a supervisor acting every cfg.ns samples.

Per order k the control is u_k = w_c cos(k theta) + w_s sin(k theta). The update
    w <- w - mu * e * x',   x' = (2/|S^|) [cos(k theta + arg S^), sin(k theta + arg S^)]
is normalised by the secondary-path estimate S^(k*omega), so with an exact model the weight
error decays as (1 - mu)^n: mu is dimensionless and 1/(mu fs) is the adaptation time constant.
"""
import numpy as np
from . import plant

OBS_DIM = 8
HIST_FLOOR = 1.0              # [N] amplitude floor of the history features (about twice the per-block noise amplitude)
HIST_CLIP = float(np.log(50.0))   # |log amplitude ratio| is clipped here and divided by it -> features in [-1, 1]
RES_BOUND = float(np.log(4.0))    # residual supervisor: mu = mu_ETS * exp(RES_BOUND * a), a in [-1, 1]


class Sim:
    """B = K*rep environments: `rep` copies of each of the K profiles (copy p is slice p*K:(p+1)*K).

    Copies share excitation and sensor noise, so controllers are compared on identical data.
    """

    def __init__(self, cfg, prof, rep=1, m_scale=1.0, k_scale=1.0, phase_err_deg=0.0,
                 noise_seed=0, vss=None, trace=False, init="zero", obs_tau=False, hist=False):
        """init='zero' (all evaluations): zero weights, then cfg.t_warm + cfg.pre0 unscored at mu_pre using
        only the nominal model. init='converged' (mount.analysis only): weights that cancel the initial order
        disturbance on the TRUE plant -- privileged, used for the plant stability-limit property, not to
        compare controllers."""
        assert init in ("zero", "converged")
        self.obs_tau = obs_tau                      # ablation: also observe the commanded ramp time
        self.hist = hist                            # history features of the reconstructed disturbance (revision 3)
        self.cfg, self.prof, K = cfg, prof, prof["K"]
        self.B, self.idx = K * rep, np.tile(np.arange(K), rep)
        Ad, Bd, self.c = plant.discrete(cfg, m_scale, k_scale)   # true plant
        self.AT, self.bu = Ad.T.copy(), Bd[:, 0].copy()
        if hist:                                    # NOMINAL model, used only to reconstruct the disturbance
            An, Bn, self.cn = plant.discrete(cfg)
            self.ANT, self.bun = An.T.copy(), Bn[:, 0].copy()
        # passive response d = F_T with the actuator off (exact, same discretisation)
        x, F, bF = np.zeros((K, 5)), prof["F"], Bd[:, 1]
        d = np.empty((cfg.T, K))
        for n in range(cfg.T):
            d[n] = x @ self.c
            x = x @ self.AT + F[n][:, None] * bF
        self.d = d
        db = d.reshape(cfg.nb, cfg.ns, K)
        self.Pd, self.Dpk = (db**2).mean(1), np.abs(db).max(1)        # passive block power and peak
        self.Pbar = np.maximum(self.Pd[cfg.pre:].mean(0), 1.0)        # episode passive power: cost normaliser
        self.sn = np.random.default_rng(noise_seed).normal(0, cfg.sens_std, (cfg.T, K))
        # references and normalised filtered references from the NOMINAL model (+ imposed phase error)
        ft = np.arange(2.0, 260.0, 0.25)
        S = plant.secondary_path(cfg, ft)
        gain, phase = np.abs(S), np.unwrap(np.angle(S))
        th, f1 = prof["theta"], prof["rpm"] / 60.0
        R, XF = np.empty((cfg.T, K, 4)), np.empty((cfg.T, K, 4))
        for k in (1, 2):
            g = np.interp(k * f1, ft, gain)
            psi = k * th + np.interp(k * f1, ft, phase) + np.deg2rad(phase_err_deg)
            R[..., 2 * k - 2], R[..., 2 * k - 1] = np.cos(k * th), np.sin(k * th)
            XF[..., 2 * k - 2], XF[..., 2 * k - 1] = 2 / g * np.cos(psi), 2 / g * np.sin(psi)
        self.R, self.XF = R, XF
        w0 = np.zeros((K, 4))
        f0 = f1[0]
        for k in ((1, 2) if init == "converged" else ()):   # W* = -D/S on the true plant (privileged)
            Sk = np.array([plant.secondary_path(cfg, k * f, m_scale, k_scale)[0] for f in f0])
            Tk = np.array([plant.force_path(cfg, k * f, m_scale, k_scale)[0] for f in f0])
            W = -Tk * prof["Fc0"][k - 1] / Sk
            w0[:, 2 * k - 2], w0[:, 2 * k - 1] = W.real, -W.imag
        self.w0 = w0
        self.vss, self.trace = vss, trace
        self.reset()

    def reset(self):
        """Initial weights (zero unless init='converged'), then cfg.pre unscored blocks at mu_pre."""
        B, cfg = self.B, self.cfg
        self.k = 0
        self.x, self.w, self.up = np.zeros((B, 5)), self.w0[self.idx].copy(), np.zeros(B)
        self.Eh = np.zeros((B, 4))                    # smoothed order-amplitude estimates (c1, s1, c2, s2)
        self.rms = np.zeros(B)
        self.a_prev = np.zeros(B)
        self.mu_s = np.full(B, cfg.mu_pre)            # per-sample step (VSS mode only)
        self.eprev = np.zeros(B)
        if self.hist:
            self.xh, self.Dh = np.zeros((B, 5)), np.zeros((B, 4))   # nominal-model state; smoothed d-hat order estimates
            self.A_last = np.zeros((B, 2))            # d-hat order amplitudes at the previous decision instant
            self.latch = np.full((B, 2), np.nan)      # amplitudes latched before the most recent command (NaN: none yet)
            self.since_prev = self.prof["since"][0, self.idx].copy()
        self.tr = None
        vss, self.vss = self.vss, None                # common protocol: every controller warms up at fixed mu_pre
        for _ in range(cfg.pre):
            self.step(np.full(B, cfg.mu_pre))
        self.vss, self.mu_s, self.eprev = vss, np.full(B, cfg.mu_pre), np.zeros(B)   # VSS adapts from scoring on
        self.tr = dict(e=[], u=[]) if self.trace else None
        return self.measurements()

    def measurements(self):
        """Signals available to every supervisor (RL policy and hand-designed schedule alike)."""
        p, k, i = self.prof, min(self.k, self.cfg.nb - 1), self.idx
        m = dict(E1=np.hypot(self.Eh[:, 0], self.Eh[:, 1]), E2=np.hypot(self.Eh[:, 2], self.Eh[:, 3]),
                 rms=self.rms, a_prev=self.a_prev, rpm=p["rpm_b"][k, i], rate=p["rate_b"][k, i],
                 mode=p["cmd"][k, i], since=np.minimum(p["since"][k, i], 1.0))
        if self.obs_tau:
            m["tau"] = p["tau_obs"][k, i]
        if self.hist:
            m.update(self.hist_features())
        return m

    def hist_amplitudes(self):
        return np.stack([np.hypot(self.Dh[:, 0], self.Dh[:, 1]), np.hypot(self.Dh[:, 2], self.Dh[:, 3])], 1)

    def hist_features(self):
        """H1, H2: clipped log ratio of the reconstructed-disturbance order amplitudes now to their values latched at the
        last decision before the most recent switch command, divided by HIST_CLIP; 0 before the first command."""
        A, L = self.hist_amplitudes(), self.latch
        r = np.log((A + HIST_FLOOR) / (np.nan_to_num(L) + HIST_FLOOR))
        h = np.where(np.isnan(L), 0.0, np.clip(r, -HIST_CLIP, HIST_CLIP) / HIST_CLIP)
        return dict(H1=h[:, 0], H2=h[:, 1])

    def step(self, mu):
        """Run one 20 ms block with normalised step size mu (B,). Returns measurements, cost, info.

        cost = min((P_e + lam P_u) / P_passive, clip) + c_wd [watchdog], with P_e, P_u the block mean-square
        transmitted and actuator force and P_passive the episode mean-square passive force."""
        cfg, i = self.cfg, self.idx
        ns, n0 = cfg.ns, self.k * cfg.ns
        sl = slice(n0, n0 + ns)
        d, sn, R, XF = self.d[sl][:, i], self.sn[sl][:, i], self.R[sl][:, i], self.XF[sl][:, i]
        x, w, up, c, AT, bu, umax = self.x, self.w, self.up, self.c, self.AT, self.bu, cfg.u_max
        Et, Em, Ub = np.empty((ns, self.B)), np.empty((ns, self.B)), np.empty((ns, self.B))
        hist = self.hist
        if hist:
            xh, cn, ANT, bun, Dm = self.xh, self.cn, self.ANT, self.bun, np.empty((ns, self.B))
        mu = np.clip(mu, cfg.mu_min, cfg.mu_max)
        for j in range(ns):
            et = d[j] + x @ c
            em = et + sn[j]
            if self.vss is not None:   # Huang et al. (2013): mu(n+1) = xi mu(n) + eta e(n)x'(n)e(n-1)x'(n-1)
                g = em * XF[j, :, 0]   # vss = (xi, eta, cap); the clipping to [mu_min, cap] is our safeguard
                mu = np.clip(self.vss[0] * self.mu_s + self.vss[1] * g * self.eprev, cfg.mu_min, self.vss[2])
                self.mu_s, self.eprev = mu, g
            w = w - (mu * em)[:, None] * XF[j]
            u = np.clip(np.einsum("ij,ij->i", w, R[j]), -umax, umax)
            if hist:                               # d-hat = measured force - nominal-model response to the applied u
                Dm[j] = em - xh @ cn
                xh = xh @ ANT + up[:, None] * bun
            x = x @ AT + up[:, None] * bu          # one sample of computational latency
            up = u
            Et[j], Em[j], Ub[j] = et, em, u
        # watchdog: reset the adaptive weights (not the mechanical state) if an order saturates the actuator
        amp = np.maximum(np.hypot(w[:, 0], w[:, 1]), np.hypot(w[:, 2], w[:, 3]))
        wd = (amp > umax) | ~np.isfinite(amp)
        w[wd] = 0.0
        self.x, self.w, self.up = x, w, up
        if self.tr is not None:
            self.tr["e"].append(Et); self.tr["u"].append(Ub)
        # causal order-amplitude estimates: block demodulation of the measured force, one-pole smoothing
        blk = 2 * np.einsum("ji,jik->ik", Em, R) / ns
        self.Eh += cfg.obs_beta * (blk - self.Eh)
        self.rms = np.sqrt((Em**2).mean(0))
        Pe, Pu = (Et**2).mean(0), (Ub**2).mean(0)
        cost = np.minimum((Pe + cfg.lam * Pu) / self.Pbar[i], cfg.cost_clip) + cfg.c_wd * wd
        info = dict(Pe=Pe, Pu=Pu, peak=np.abs(Et).max(0), wd=wd, mu=mu)
        self.a_prev = mu_to_action(cfg, mu)
        self.k += 1
        if hist:                                   # same demodulation and smoothing as the residual estimates
            self.xh = xh
            self.Dh += cfg.obs_beta * (2 * np.einsum("ji,jik->ik", Dm, R) / ns - self.Dh)
            s_now = self.prof["since"][min(self.k, cfg.nb - 1), i]
            new = s_now < self.since_prev           # a switch command arrived since the previous decision
            self.latch[new] = self.A_last[new]
            self.A_last, self.since_prev = self.hist_amplitudes(), s_now
        return self.measurements(), cost, info


def action_to_mu(cfg, a):
    """a in [-1, 1] -> mu, log-uniform over [mu_min, mu_max]."""
    lo, hi = np.log(cfg.mu_min), np.log(cfg.mu_max)
    return np.exp(lo + (np.clip(a, -1, 1) + 1) / 2 * (hi - lo))


def mu_to_action(cfg, mu):
    lo, hi = np.log(cfg.mu_min), np.log(cfg.mu_max)
    return 2 * (np.log(mu) - lo) / (hi - lo) - 1


def features(m):
    """Observation vector (B, 8) built from the shared measurements; all entries O(1). A ninth entry, the commanded
    ramp time, is appended only in the ramp-time ablation (Sim(obs_tau=True))."""
    cols = [np.log10(m["E1"] + 0.1) / 2, np.log10(m["E2"] + 0.1) / 2, np.log10(m["rms"] + 0.1) / 2,
            m["a_prev"], (m["rpm"] - 2000) / 1000, m["rate"] / 1000, 2 * m["mode"] - 1, 2 * m["since"] - 1]
    if "tau" in m:
        cols.append(m["tau"])
    if "H1" in m:                                  # history features (Sim(hist=True)), signed
        cols += [m["H1"], m["H2"]]
    return np.stack(cols, 1)


# ---------------------------------------------------------------- supervisors (block rate)
class Fixed:
    """Constant normalised step size(s); mu may be scalar or (B,)."""
    def __init__(self, mu): self.mu = mu
    def __call__(self, sim, m): return np.broadcast_to(np.asarray(self.mu, float), (sim.B,))


class Schedule:
    """Event-triggered schedule on the same measurements as the RL observation.

    log10 mu = p0 + p1*rpm' + p2*mode + (p3 + p8*|H1| + p9*|H2|)*exp(-since/p4) + p5*|rate|' + p6*E1' + p7*E2'
    (primes: scaled as in `features`). p is (8,) or (B, 8); the history terms p8, p9 (revision 3, ETS + history) need
    p of length 10 and Sim(hist=True); with p8 = p9 = 0 the schedule is the 8-parameter one.
    """
    def __init__(self, p): self.p = np.asarray(p, float)
    def __call__(self, sim, m):
        n = self.p.shape[-1]
        p = np.broadcast_to(self.p, (sim.B, n)).T
        boost = p[3] if n == 8 else p[3] + p[8] * np.abs(m["H1"]) + p[9] * np.abs(m["H2"])
        lg = (p[0] + p[1] * (m["rpm"] - 2000) / 1000 + p[2] * m["mode"]
              + boost * np.exp(-m["since"] / np.maximum(p[4], 1e-3)) + p[5] * np.minimum(np.abs(m["rate"]) / 1000, 1.5)
              + p[6] * np.log10(m["E1"] + 0.1) / 2 + p[7] * np.log10(m["E2"] + 0.1) / 2)
        return 10.0 ** np.clip(lg, -6, 0)


def residual_mu(cfg, mu_base, a):
    """Residual supervisor (revision 3): mu = clip(mu_base * exp(RES_BOUND * clip(a, -1, 1)), mu_min, mu_max)."""
    return np.clip(mu_base * np.exp(RES_BOUND * np.clip(a, -1, 1)), cfg.mu_min, cfg.mu_max)


class Residual:
    """Residual RL policies around frozen schedules: policy j and schedule params base[j] control copy j."""
    def __init__(self, pols, base): self.pols, self.base = pols, np.asarray(base, float)
    def __call__(self, sim, m):
        o, K = features(m), sim.prof["K"]
        a = np.concatenate([p(o[j * K:(j + 1) * K]) for j, p in enumerate(self.pols)])
        return residual_mu(sim.cfg, Schedule(np.repeat(self.base, K, 0))(sim, m), a)


class Policy:
    """Deterministic RL policy: obs -> action in [-1, 1] (callable `act`)."""
    def __init__(self, act): self.act = act
    def __call__(self, sim, m): return action_to_mu(sim.cfg, self.act(features(m)).reshape(-1))


class Policies:
    """Several RL policies at once: policy j controls copy j of the profile set (use rep=len(pols))."""
    def __init__(self, pols): self.pols = pols
    def __call__(self, sim, m):
        o, K = features(m), sim.prof["K"]
        return action_to_mu(sim.cfg, np.concatenate([p(o[j * K:(j + 1) * K]) for j, p in enumerate(self.pols)]))


class OpenLoop:
    """Pre-computed step-size sequence, log10 mu of shape (n_knots, B), held `hold` blocks each.
    Knot 0 starts at the first SCORED decision: sim.k counts the unscored warm-up and pre-roll blocks."""
    def __init__(self, lg, hold=5): self.lg, self.hold = lg, hold
    def __call__(self, sim, m):
        return 10.0 ** self.lg[min((sim.k - sim.cfg.pre) // self.hold, len(self.lg) - 1)]


def rollout(sim, ctrl):
    """Run a full episode. Returns block arrays (nb - pre, B): cost, Pe, Pu, peak, wd, mu."""
    m, n = sim.reset(), sim.cfg.nb - sim.cfg.pre
    out = {k: np.empty((n, sim.B)) for k in ("cost", "Pe", "Pu", "peak", "wd", "mu")}
    for k in range(n):
        mu = np.clip(ctrl(sim, m), sim.cfg.mu_min, sim.cfg.mu_max)
        m, cost, info = sim.step(mu)
        out["cost"][k], out["mu"][k] = cost, info["mu"]
        for q in ("Pe", "Pu", "peak", "wd"):
            out[q][k] = info[q]
    if sim.tr is not None:
        out["e"], out["u"] = np.concatenate(sim.tr["e"]), np.concatenate(sim.tr["u"])
    return out


def _db(x):
    return 10 * np.log10(np.maximum(x, 1e-12))


def metrics(sim, out):
    """Per-environment metrics (B,). Powers are of the TRUE transmitted force (no sensor noise).

    J: mean block cost (the objective every controller is tuned on). *_db: residual / passive energy
    over the whole episode or within the steady, run-up and post-switch (0.5 s) windows."""
    p, i, pre = sim.prof, sim.idx, sim.cfg.pre
    Pd, Pe = sim.Pd[pre:, i], out["Pe"]

    def win(mask):
        mk = mask[pre:, i]
        den = (Pd * mk).sum(0)
        return np.where(den > 0, _db((Pe * mk).sum(0) / np.maximum(den, 1e-12)), np.nan)

    post = p["post"][pre:, i]
    has = post.any(0)
    pk = np.where(has, np.where(post, out["peak"], 0).max(0), np.nan)
    pk_d = np.where(post, sim.Dpk[pre:, i], 0).max(0)
    return dict(J=out["cost"].mean(0), atten_db=_db(Pe.sum(0) / Pd.sum(0)),
                rms_N=np.sqrt(Pe.mean(0)), rms_passive_N=np.sqrt(Pd.mean(0)),
                steady_db=win(p["steady"]), runup_db=win(p["ramp"]), switch_db=win(p["post"]),
                peak_N=pk, peak_rel=pk / np.maximum(pk_d, 1e-9),
                effort_N=np.sqrt(out["Pu"].mean(0)), wd=out["wd"].sum(0), reconv_s=reconvergence(sim, Pe))


def reconvergence(sim, Pe, hold=1.0, margin_db=10.0):
    """Time from a 4->2 cylinder switch until the residual power (40 ms mean) stays margin_db below
    the settled passive power (median over [t_sw+1 s, t_sw+1.5 s]); capped at `hold`.
    NaN unless the first switch is 4->2 at constant speed with 1.5 s free of further events."""
    cfg, p, i = sim.cfg, sim.prof, sim.idx
    dt = cfg.ns / cfg.fs
    r2 = (Pe + np.vstack([Pe[:1], Pe[:-1]])) / 2
    out = np.full(sim.B, np.nan)
    t_sw, m0 = p["meta"]["t_sw"][:, i], p["meta"]["m0"][i]
    ok = (m0 == 0) & (t_sw[1] - t_sw[0] >= 1.5) & (t_sw[0] + 1.5 <= cfg.t_ep) & ~p["ramp"][:, i].any(0)
    n1, n15 = int(round(hold / dt)), int(round(1.5 / dt))
    for b in np.flatnonzero(ok):
        k0 = int(np.ceil((t_sw[0, b] + cfg.t_warm) / dt - 1e-9)) - cfg.pre
        lvl = np.median(sim.Pd[cfg.pre + k0 + n1:cfg.pre + k0 + n15, i[b]]) * 10 ** (-margin_db / 10)
        above = np.flatnonzero(r2[k0:k0 + n1, b] > lvl)
        out[b] = 0.0 if above.size == 0 else (above[-1] + 1) * dt
    return out


def evaluate(cfg, prof, ctrl, rep=1, **kw):
    """Roll out a supervisor on profiles; returns (metrics dict, block arrays)."""
    sim = Sim(cfg, prof, rep=rep, **kw)
    out = rollout(sim, ctrl)
    return metrics(sim, out), out
