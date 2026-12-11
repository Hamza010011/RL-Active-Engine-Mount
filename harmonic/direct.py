"""Direct harmonic (coefficient) control at block rate -- extension of December 2026.

No FxLMS anywhere in this path. Per order k the command is u_k(n) = Re(C_k(n) e^{i k theta(n)}) with the complex
coefficient C_k = a_k - i b_k, i.e. u_k = a_k cos(k theta) + b_k sin(k theta) -- the same basis as the notch FxLMS.
Every 20 ms a controller sets a target C; the applied coefficients move LINEARLY from the last applied value to the
target over the block. The target is projected onto |C_1| + |C_2| <= u_max (sufficient for |u| <= u_max; linear
interpolation preserves it).

Shared measurement layer (identical for every direct controller):
  * E_hat_k: exponentially weighted least-squares (EWLS) fit of the measured force to the four order regressors
    [cos t, sin t, cos 2t, sin 2t], forgetting time constant tau_e, evaluated at each decision instant. Sample-rate
    recursion, no 2k-theta ripple (the joint fit removes it), defined for windows shorter than a cycle.
  * D_hat_k: the same EWLS fit applied to the reconstructed disturbance d_hat = e_measured - (nominal model response to
    the commanded u), i.e. the order phasors of what the plant would transmit without control (nominal model).
  * S_hat_k: NOMINAL secondary path (u -> F_T, incl. one sample latency) at k times the measured speed.
  * C_ff: shared inertia feedforward on order 2, -T_nom(2 omega) kappa omega^2 / S_hat_2 (nominal model, measured
    speed); it counts towards the force bound and the effort like any other command.
  * D_c = D_hat minus the nominal transmitted inertia phasor (order 2 only): the combustion part of the disturbance.
  * D_lat: D_c latched at the last decision before the most recent switch command (has_lat False before any command).
Plant perturbations act on the TRUE plant only: mass/stiffness scaling and an extra actuator delay of `delay` samples;
every controller keeps the nominal model.
"""
import numpy as np
from mount import plant
from mount.sim import Sim, metrics  # noqa: F401  (metrics works on DirectSim: same attributes)

_FT = np.arange(2.0, 260.0, 0.25)


def nominal_paths(cfg, f1):
    """Nominal S_hat_k (u -> F_T) and T_k (F -> F_T) at k * f1 [Hz] for k = 1, 2; arrays (..., 2) complex."""
    S, T = plant.secondary_path(cfg, _FT), plant.force_path(cfg, _FT)
    ip = lambda H, f: np.interp(f, _FT, H.real) + 1j * np.interp(f, _FT, H.imag)
    return (np.stack([ip(S, k * f1) for k in (1, 2)], -1), np.stack([ip(T, k * f1) for k in (1, 2)], -1))


def project(C, umax):
    """Scale C (B, 2) so that |C_1| + |C_2| <= umax. Returns (C, projected flag)."""
    s = np.abs(C).sum(1)
    over = s > umax
    C = C.copy()
    C[over] *= (umax / s[over])[:, None]
    return C, over


class DirectSim:
    """B = K*rep environments (copy p is slice p*K:(p+1)*K). Same passive response, sensor noise, cost and evaluation
    windows as mount.sim.Sim for the same profiles and noise_seed, so results pair with the FxLMS benchmark."""

    def __init__(self, cfg, prof, rep=1, m_scale=1.0, k_scale=1.0, delay=0, noise_seed=0, tau_e=0.04, trace=False, ff=True,
                 nu=None):
        """nu: samples between controller updates (default cfg.ns = one update per 20 ms block; must divide cfg.ns).
        Cost blocks, evaluation windows and block-rate signals (speed, command) are unchanged by nu."""
        self.cfg, self.prof, K = cfg, prof, prof["K"]
        self.nu = cfg.ns if nu is None else int(nu)
        assert cfg.ns % self.nu == 0, "nu must divide cfg.ns"
        self.B, self.idx, self.delay, self.tau_e = K * rep, np.tile(np.arange(K), rep), int(delay), float(tau_e)
        Ad, Bd, self.c = plant.discrete(cfg, m_scale, k_scale)              # true plant
        self.AT, self.bu = Ad.T.copy(), Bd[:, 0].copy()
        An, Bn, self.cn = plant.discrete(cfg)                               # nominal model (controller side)
        self.ANT, self.bun = An.T.copy(), Bn[:, 0].copy()
        x, F, bF = np.zeros((K, 5)), prof["F"], Bd[:, 1]                    # passive response, exactly as in Sim
        d = np.empty((cfg.T, K))
        for n in range(cfg.T):
            d[n] = x @ self.c
            x = x @ self.AT + F[n][:, None] * bF
        self.d = d
        db = d.reshape(cfg.nb, cfg.ns, K)
        self.Pd, self.Dpk = (db**2).mean(1), np.abs(db).max(1)
        self.Pbar = np.maximum(self.Pd[cfg.pre:].mean(0), 1.0)
        self.sn = np.random.default_rng(noise_seed).normal(0, cfg.sens_std, (cfg.T, K))
        th = prof["theta"]
        self.Phi = np.stack([np.cos(th), np.sin(th), np.cos(2 * th), np.sin(2 * th)], -1)      # (T, K, 4)
        self.Ek = np.stack([np.exp(1j * th), np.exp(2j * th)], -1)                             # (T, K, 2)
        # EWLS normal matrices depend only on theta: precompute their inverses at every update instant
        lam = np.exp(-1.0 / (self.tau_e * cfg.fs))
        self.lam = lam
        nu = self.nu
        Rm, Rinv = np.zeros((K, 4, 4)), np.empty((cfg.T // nu + 1, K, 4, 4))
        Rinv[0] = 0.0
        eps = 1e-3 * np.eye(4)
        for n in range(cfg.T):
            Rm = lam * Rm + self.Phi[n][:, :, None] * self.Phi[n][:, None, :]
            if (n + 1) % nu == 0:
                Rinv[(n + 1) // nu] = np.linalg.inv(Rm + eps)
        self.Rinv = Rinv
        f1b = prof["rpm_b"] / 60.0
        self.Sb, Tb = nominal_paths(cfg, f1b)                                # (nb, K, 2)
        w = 2 * np.pi * f1b
        self.Cffb = np.zeros_like(self.Sb)
        self.Cffb[..., 1] = -Tb[..., 1] * cfg.kappa * w**2 / self.Sb[..., 1]
        self.Dinb = -self.Cffb * self.Sb                                     # nominal transmitted inertia phasor
        if not ff:                                                           # tests only: no inertia feedforward
            self.Cffb = np.zeros_like(self.Cffb)
        self.trace = trace
        self.reset_state()

    # ------------------------------------------------------------------ state
    def reset_state(self):
        B = self.B
        self.k, self.n = 0, 0                             # blocks and samples done
        self.x, self.xh = np.zeros((B, 5)), np.zeros((B, 5))
        self.ubuf = np.zeros((self.delay + 1, B))         # ubuf[0]: last command; the plant receives ubuf[-1]
        self.re, self.rd = np.zeros((B, 4)), np.zeros((B, 4))
        self.C = np.zeros((B, 2), complex)                # last APPLIED total coefficients
        self.Cfb = np.zeros((B, 2), complex)              # feedback part (controller state kept by the simulator)
        self.Cmem = np.zeros((B, 2), complex)             # memory/feedforward-on-switch part
        self.E, self.D, self.Dc = (np.zeros((B, 2), complex) for _ in range(3))
        self.D_lat = np.zeros((B, 2), complex)
        self.C_lat = np.zeros((B, 2), complex)            # feedback coefficients latched like D_lat (model-free arm)
        self.has_lat = np.zeros(B, bool)
        self.lat_dir = np.zeros(B)                        # +1: most recent command 4->2 (to 2 cylinders), -1: 2->4
        self.since_prev = self.prof["since"][0, self.idx].copy()
        self.rms = np.zeros(B)
        self.tr = dict(e=[], u=[]) if self.trace else None
        self.startup = []                                 # per-block Pe during the unscored warm-up

    def measurements(self):
        p, k, i = self.prof, min(self.k, self.cfg.nb - 1), self.idx
        return dict(E=self.E, D=self.D, Dc=self.Dc, S=self.Sb[k, i], Cff=self.Cffb[k, i], Cfb=self.Cfb, Cmem=self.Cmem, C=self.C,
                    D_lat=self.D_lat, C_lat=self.C_lat, has_lat=self.has_lat, lat_dir=self.lat_dir,
                    rpm=p["rpm_b"][k, i], rate=p["rate_b"][k, i], mode=p["cmd"][k, i],
                    since=np.minimum(p["since"][k, i], 1.0), rms=self.rms)

    # ------------------------------------------------------------------ one block
    def step(self, Cfb, Cmem):
        """Apply new feedback and memory parts (B, 2) complex for one 20 ms block (held at every update instant if
        nu < ns); target = C_ff + C_mem + C_fb, projected onto the force bound (the projection is attributed to C_fb:
        anti-windup). Returns measurements, cost, info."""
        return self.step_ctrl(lambda sim, m: (Cfb, Cmem), None)

    def _advance(self, target, j0, Et, Em, Ub):
        """Run self.nu samples, coefficients moving linearly from the last applied value to `target`."""
        cfg, i, nu = self.cfg, self.idx, self.nu
        sl = slice(self.n, self.n + nu)
        C0 = self.C
        d, sn, Phi, Ek = self.d[sl][:, i], self.sn[sl][:, i], self.Phi[sl][:, i], self.Ek[sl][:, i]
        x, xh, ubuf, re, rd, lam = self.x, self.xh, self.ubuf, self.re, self.rd, self.lam
        c, cn, AT, ANT, bu, bun = self.c, self.cn, self.AT, self.ANT, self.bu, self.bun
        frac = (np.arange(nu) + 1.0) / nu
        for j in range(nu):
            et = d[j] + x @ c
            em = et + sn[j]
            Cj = C0 + frac[j] * (target - C0)
            u = (Cj * Ek[j]).real.sum(1)
            dh = em - xh @ cn                         # reconstructed disturbance (nominal model, commanded u)
            xh = xh @ ANT + ubuf[0][:, None] * bun     # nominal: one sample of latency
            x = x @ AT + ubuf[-1][:, None] * bu        # true plant: one sample + `delay` extra samples
            if self.delay:
                ubuf[1:] = ubuf[:-1].copy()
            ubuf[0] = u
            re = lam * re + Phi[j] * em[:, None]
            rd = lam * rd + Phi[j] * dh[:, None]
            Et[j0 + j], Em[j0 + j], Ub[j0 + j] = et, em, u
        self.x, self.xh, self.ubuf, self.re, self.rd = x, xh, ubuf, re, rd
        self.n += nu
        Ri = self.Rinv[self.n // nu][i]
        xe, xd = np.einsum("bij,bj->bi", Ri, re), np.einsum("bij,bj->bi", Ri, rd)
        self.E = np.stack([xe[:, 0] - 1j * xe[:, 1], xe[:, 2] - 1j * xe[:, 3]], 1)
        self.D = np.stack([xd[:, 0] - 1j * xd[:, 1], xd[:, 2] - 1j * xd[:, 3]], 1)

    def step_ctrl(self, ctrl, m):
        """One 20 ms block with the controller called at every update instant (ns / nu times)."""
        cfg, i, k, nb = self.cfg, self.idx, self.k, self.cfg.nb
        ns, nu = cfg.ns, self.nu
        Cff = self.Cffb[min(k, nb - 1), i]
        Et, Em, Ub = np.empty((ns, self.B)), np.empty((ns, self.B)), np.empty((ns, self.B))
        proj_any = np.zeros(self.B, bool)
        nsub = ns // nu
        for q in range(nsub):
            Cfb, Cmem = ctrl(self, m)
            target, proj = project(Cff + Cmem + Cfb, cfg.u_max)
            Cfb = target - Cff - Cmem
            self._advance(target, q * nu, Et, Em, Ub)
            self.C, self.Cfb, self.Cmem = target, Cfb, Cmem
            proj_any |= proj
            if q < nsub - 1:                           # update instant inside the block: block-rate signals of block k
                self.Dc = self.D - self.Dinb[min(k, nb - 1), i]
                m = self.measurements()
        if self.tr is not None:
            self.tr["e"].append(Et); self.tr["u"].append(Ub)
        self.k += 1
        self.Dc = self.D - self.Dinb[min(self.k, nb - 1), i]
        # latch the combustion part at the last decision before a new switch command
        s_now = self.prof["since"][min(self.k, nb - 1), i]
        new = s_now < self.since_prev
        if new.any():
            self.D_lat[new] = self._D_prev[new]
            self.C_lat[new] = self._C_prev[new]
            self.has_lat[new] = True
            self.lat_dir[new] = np.where(self.prof["cmd"][min(self.k, nb - 1), i][new] > 0.5, 1.0, -1.0)
        self._D_prev, self._C_prev, self.since_prev = self.Dc.copy(), self.Cfb.copy(), s_now
        self.rms = np.sqrt((Em**2).mean(0))
        Pe, Pu = (Et**2).mean(0), (Ub**2).mean(0)
        cost = np.minimum((Pe + cfg.lam * Pu) / self.Pbar[i], cfg.cost_clip)
        return self.measurements(), cost, dict(Pe=Pe, Pu=Pu, peak=np.abs(Et).max(0), wd=proj_any.astype(float))

    def reset(self, warm):
        """Zero coefficients, then the cfg.pre unscored blocks under controller `warm` (the shared warm-up law, or the
        evaluated controller itself for start-up runs). Returns the first scored measurements."""
        self.reset_state()
        self._D_prev, self._C_prev = np.zeros((self.B, 2), complex), np.zeros((self.B, 2), complex)
        m = self.measurements()
        for _ in range(self.cfg.pre):
            m, _, info = self.step_ctrl(warm, m)
            self.startup.append(info["Pe"])
        self.tr = dict(e=[], u=[]) if self.trace else None
        return m


def rollout_direct(sim, ctrl, warm=None):
    """Full episode. warm=None: the controller also runs the warm-up (start-up evaluation); otherwise the shared
    warm-up law. Returns block arrays (nb - pre, B): cost, Pe, Pu, peak, wd (= projection active), plus startup Pe."""
    m, n = sim.reset(warm if warm is not None else ctrl), sim.cfg.nb - sim.cfg.pre
    out = {q: np.empty((n, sim.B)) for q in ("cost", "Pe", "Pu", "peak", "wd")}
    for k in range(n):
        m, cost, info = sim.step_ctrl(ctrl, m)
        out["cost"][k] = cost
        for q in ("Pe", "Pu", "peak", "wd"):
            out[q][k] = info[q]
    out["startup_Pe"] = np.array(sim.startup)
    if sim.tr is not None:
        out["e"], out["u"] = np.concatenate(sim.tr["e"]), np.concatenate(sim.tr["u"])
    return out


def startup_db(sim, out, t_s=1.5):
    """Start-up residual: transmitted / passive energy over the first t_s seconds from zero coefficients [dB]."""
    n = int(round(t_s * sim.cfg.fs / sim.cfg.ns))
    Pe, Pd = out["startup_Pe"][:n], sim.Pd[:n, sim.idx]
    return 10 * np.log10(np.maximum(Pe.sum(0) / np.maximum(Pd.sum(0), 1e-12), 1e-12))


# ---------------------------------------------------------------------- controllers
class InverseModel:
    """Effort-weighted inverse-model (Newton) update of the feedback coefficients, per order k:
        C_fb <- C_fb - alpha (S_hat* E_hat + lam_e C_fb) / (|S_hat|^2 + lam_e)
    i.e. C_fb <- m C_fb - g z with z = E_hat / S_hat, m = 1 - alpha lam_e/(|S|^2 + lam_e), g = alpha |S|^2/(|S|^2 + lam_e).
    No memory term."""
    def __init__(self, alpha=0.5, lam_e=0.0):
        self.alpha, self.lam_e = (alpha if np.ndim(alpha) else float(alpha)), float(lam_e)

    def mg(self, sim, m):
        S2 = np.abs(m["S"]) ** 2
        g = self.alpha * S2 / (S2 + self.lam_e)
        return 1.0 - self.alpha * self.lam_e / (S2 + self.lam_e), g

    def __call__(self, sim, m):
        mm, g = self.mg(sim, m)
        return mm * m["Cfb"] - g * m["E"] / m["S"], np.zeros_like(m["Cfb"])


class PhaseMemory(InverseModel):
    """Inverse-model update plus a memory term after each switch command: the disturbance phasor D_lat latched before
    the command keeps its phase, and its amplitude is extrapolated by a ratio r(t) = 1 + (R - 1) min(t / tau_s, 1)
    fitted on training profiles, separately for each order and command direction:
        C_mem = -(r(since) - 1) D_lat / S_hat      (zero before the first command)
    Feedback then corrects both quadratures of whatever remains.  p = (R1_up, tau1_up, R2_up, tau2_up,
    R1_dn, tau1_dn, R2_dn, tau2_dn); 'up' = command to two cylinders."""
    def __init__(self, alpha=0.5, lam_e=0.0, p=(1, 0.1, 1, 0.1, 1, 0.1, 1, 0.1)):
        super().__init__(alpha, lam_e)
        self.p = np.asarray(p, float)

    def ratio(self, m):
        p, up = self.p, m["lat_dir"] > 0
        R = np.stack([np.where(up, p[0], p[4]), np.where(up, p[2], p[6])], 1)
        tau = np.stack([np.where(up, p[1], p[5]), np.where(up, p[3], p[7])], 1)
        r = 1.0 + (R - 1.0) * np.minimum(m["since"][:, None] / np.maximum(tau, 1e-3), 1.0)
        return np.where(m["has_lat"][:, None], r, 1.0)

    def __call__(self, sim, m):
        mm, g = self.mg(sim, m)
        Cmem = -(self.ratio(m) - 1.0) * m["D_lat"] / m["S"]
        return mm * m["Cfb"] - g * m["E"] / m["S"], Cmem


# ---------------------------------------------------------------------- FxLMS benchmark with the same plant delay
class DelaySim(Sim):
    """mount.sim.Sim (notch FxLMS) with `delay` extra samples of actuator delay on the TRUE plant. delay=0 reproduces
    Sim exactly (tests/test_direct.py). The filtered reference keeps the nominal model."""
    def __init__(self, cfg, prof, delay=0, **kw):
        self.delay = int(delay)
        super().__init__(cfg, prof, **kw)

    def reset(self):
        self.ubuf = np.zeros((self.delay, self.B)) if self.delay else None
        return super().reset()

    def step(self, mu):
        if not self.delay:
            return super().step(mu)
        # identical to Sim.step except that the plant receives the command `delay` samples later
        cfg, i = self.cfg, self.idx
        ns, n0 = cfg.ns, self.k * cfg.ns
        sl = slice(n0, n0 + ns)
        d, sn, R, XF = self.d[sl][:, i], self.sn[sl][:, i], self.R[sl][:, i], self.XF[sl][:, i]
        x, w, up, c, AT, bu, umax = self.x, self.w, self.up, self.c, self.AT, self.bu, cfg.u_max
        Et, Em, Ub = np.empty((ns, self.B)), np.empty((ns, self.B)), np.empty((ns, self.B))
        mu = np.clip(mu, cfg.mu_min, cfg.mu_max)
        assert self.vss is None and not self.hist, "DelaySim supports fixed/scheduled steps only"
        ub = self.ubuf
        for j in range(ns):
            et = d[j] + x @ c
            em = et + sn[j]
            w = w - (mu * em)[:, None] * XF[j]
            u = np.clip(np.einsum("ij,ij->i", w, R[j]), -umax, umax)
            x = x @ AT + ub[-1][:, None] * bu
            ub[1:] = ub[:-1].copy()
            ub[0] = up
            up = u
            Et[j], Em[j], Ub[j] = et, em, u
        amp = np.maximum(np.hypot(w[:, 0], w[:, 1]), np.hypot(w[:, 2], w[:, 3]))
        wd = (amp > umax) | ~np.isfinite(amp)
        w[wd] = 0.0
        self.x, self.w, self.up, self.ubuf = x, w, up, ub
        blk = 2 * np.einsum("ji,jik->ik", Em, R) / ns
        self.Eh += cfg.obs_beta * (blk - self.Eh)
        self.rms = np.sqrt((Em**2).mean(0))
        Pe, Pu = (Et**2).mean(0), (Ub**2).mean(0)
        cost = np.minimum((Pe + cfg.lam * Pu) / self.Pbar[i], cfg.cost_clip) + cfg.c_wd * wd
        from mount.sim import mu_to_action
        self.a_prev = mu_to_action(cfg, mu)
        self.k += 1
        return self.measurements(), cost, dict(Pe=Pe, Pu=Pu, peak=np.abs(Et).max(0), wd=wd, mu=mu)


class IMC:
    """Internal-model (disturbance-estimate) update: the target is the effort-weighted cancellation of the reconstructed
    combustion disturbance, C* = -S_hat* D_c / (|S_hat|^2 + lam_e), approached with smoothing alpha per block:
        C_fb <- (1 - alpha) C_fb + alpha C*        (inertia: shared feedforward C_ff)
    D_c does not depend on the controller's own commands under the nominal model, so there is no loop through the
    estimator lag. In the m, g form: m = 1 - alpha, g = alpha |S|^2 / (|S|^2 + lam_e) applied to z = -D_c / S_hat."""
    def __init__(self, alpha=0.5, lam_e=0.0):
        self.alpha, self.lam_e = (alpha if np.ndim(alpha) else float(alpha)), float(lam_e)

    def target(self, m):
        S2 = np.abs(m["S"]) ** 2
        return -np.conj(m["S"]) * m["Dc"] / (S2 + self.lam_e)

    def __call__(self, sim, m):
        return (1 - self.alpha) * m["Cfb"] + self.alpha * self.target(m), np.zeros_like(m["Cfb"])


class IMCMemory(IMC):
    """IMC plus phase memory. After a switch command the latched pre-command combustion phasor D_lat keeps its phase and
    its amplitude follows r(t) = 1 + (R - 1) min(t / tau_s, 1) (fitted on training profiles, per order and command
    direction). The lagged estimate D_c already contains about r(t - L) D_lat, so the memory supplies only the part it
    cannot see yet:   C_mem = -S_hat* (r(t) - r(t - L)) D_lat / (|S_hat|^2 + lam_e),  L >= 0 fitted.
    p = (R1_up, tau1_up, R2_up, tau2_up, R1_dn, tau1_dn, R2_dn, tau2_dn, L); 'up' = command to two cylinders."""
    def __init__(self, alpha=0.5, lam_e=0.0, p=(1, 0.1, 1, 0.1, 1, 0.1, 1, 0.1, 0.04), phase="latched"):
        """phase='current' (ablation): the memory term keeps the latched AMPLITUDE |D_lat| but takes its phase from the
        current estimate D_c, so latched and current phase can be compared with the same boost, rise time and lag."""
        super().__init__(alpha, lam_e)
        self.p = np.asarray(p, float)
        assert phase in ("latched", "current")
        self.phase = phase

    def r(self, m, t):
        p, up = np.broadcast_to(self.p, (len(t), 9)).T, m["lat_dir"] > 0      # p: (9,) or (B, 9)
        R = np.stack([np.where(up, p[0], p[4]), np.where(up, p[2], p[6])], 1)
        tau = np.stack([np.where(up, p[1], p[5]), np.where(up, p[3], p[7])], 1)
        return 1.0 + (R - 1.0) * np.clip(t[:, None] / np.maximum(tau, 1e-3), 0.0, 1.0)

    def memory(self, m):
        t = m["since"]
        L = np.broadcast_to(self.p, (len(t), 9))[:, 8]
        dr = np.where(m["has_lat"][:, None], self.r(m, t) - self.r(m, t - L), 0.0)
        S2 = np.abs(m["S"]) ** 2
        Dm = m["D_lat"]
        if self.phase == "current":
            Dm = np.abs(Dm) * np.exp(1j * np.angle(m["Dc"]))
        return -np.conj(m["S"]) * dr * Dm / (S2 + self.lam_e)

    def __call__(self, sim, m):
        return (1 - self.alpha) * m["Cfb"] + self.alpha * self.target(m), self.memory(m)
