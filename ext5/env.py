"""Delay-randomised simulator, stacked-history observations and the training environment for plan 5.

- RandDelaySim: harmonic.direct.DirectSim with a per-environment extra actuator delay (samples at 2 kHz). With every
  delay equal to d it is identical to DirectSim(delay=d) (ext5/tests/test_ext5.py). Delays may be changed mid-episode
  (exploratory delay-step test): the command buffer keeps the true past commands.
- HistLaw: harmonic.policy.Law (model-free arm) whose observation is the current 39 features plus, for each lag j in a
  lag set, 48 features: the 39 features of decision k - j stacked directly; per order Re/Im of conj(c_k) c_(k-j) and
  conj(c_k) E_(k-j) with the CURRENT feedback coefficient c_k as the one reference for every lag (products, never
  quotients; scaled by S0 and signed-log as the existing features); a validity flag (0 = zero-padded frame before the
  episode's first decision). With an empty lag set it is exactly Law. Frames are pushed when an action is applied, so
  calling obs() twice per decision does not shift the history.
- ExtVecEnv: harmonic.policy.DirectVecEnv (model-free arm) with optional delay randomisation (uniform over DELAYS per
  episode and environment, from a separate random stream: the profile and noise draws equal the frozen env's) and
  optional history. Nominal training without history reproduces DirectVecEnv exactly."""
import numpy as np
from harmonic.direct import DirectSim
from harmonic.policy import Law, DirectVecEnv, make_profiles, make_sim, S0, slog

DELAYS = (0, 1, 2, 3, 4)                     # extra actuator delay in samples at 2 kHz: 0, 0.5, 1, 1.5, 2 ms
LAGSETS = {"none": (), "dense12": tuple(range(1, 13)), "dense25": tuple(range(1, 26)), "spaced": (1, 2, 4, 8, 16, 25)}
BASE_DIM = 39
PER_LAG = BASE_DIM + 8 + 1


class RandDelaySim(DirectSim):
    """DirectSim with one extra actuator delay per environment: delays (B,) in samples."""

    def __init__(self, cfg, prof, delays, **kw):
        delays = np.asarray(delays, int)
        assert delays.ndim == 1 and (delays >= 0).all()
        self.delays = delays
        super().__init__(cfg, prof, delay=int(delays.max()), **kw)
        assert len(delays) == self.B, "one delay per environment"

    def set_delays(self, delays):
        delays = np.asarray(delays, int)
        assert delays.shape == (self.B,) and (delays >= 0).all() and delays.max() <= self.delay
        self.delays = delays

    def _advance(self, target, j0, Et, Em, Ub):
        """DirectSim._advance with the plant input taken per environment: ubuf[d_b, b] (ubuf[d] is the command of
        d + 1 samples ago, exactly what DirectSim(delay=d) feeds the plant)."""
        cfg, i, nu = self.cfg, self.idx, self.nu
        sl = slice(self.n, self.n + nu)
        C0 = self.C
        d, sn, Phi, Ek = self.d[sl][:, i], self.sn[sl][:, i], self.Phi[sl][:, i], self.Ek[sl][:, i]
        x, xh, ubuf, re, rd, lam = self.x, self.xh, self.ubuf, self.re, self.rd, self.lam
        c, cn, AT, ANT, bu, bun = self.c, self.cn, self.AT, self.ANT, self.bu, self.bun
        dl, ar = self.delays, np.arange(self.B)
        frac = (np.arange(nu) + 1.0) / nu
        for j in range(nu):
            et = d[j] + x @ c
            em = et + sn[j]
            Cj = C0 + frac[j] * (target - C0)
            u = (Cj * Ek[j]).real.sum(1)
            dh = em - xh @ cn
            xh = xh @ ANT + ubuf[0][:, None] * bun
            x = x @ AT + ubuf[dl, ar][:, None] * bu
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


def hist_dim(lags):
    return BASE_DIM + PER_LAG * len(lags)


class HistLaw(Law):
    """Model-free Law with stacked history (lags: tuple of positive ints, decisions)."""

    def __init__(self, cfg, lags=()):
        super().__init__("modelfree", cfg)
        self.lags = tuple(int(j) for j in lags)
        assert all(j >= 1 for j in self.lags) and len(set(self.lags)) == len(self.lags)
        self.L = max(self.lags, default=0)
        self.hist = []                               # newest last: (features (B, 39), c (B, 2), E (B, 2))
        self._cur = None

    def obs(self, m):
        f = super().obs(m)
        c, E = m["Cfb"].copy(), m["E"].copy()
        self._cur = (f, c, E)
        if not self.lags:
            return f
        B = len(f)
        ref = np.conj(c / S0)                        # one reference for every lag
        out = [f]
        for j in self.lags:
            if len(self.hist) >= j:
                fj, cj, Ej = self.hist[-j]
                cc, ce = ref * (cj / S0), ref * (Ej / S0)
                x = np.concatenate([fj, slog(cc.real), slog(cc.imag), slog(ce.real), slog(ce.imag), np.ones((B, 1))], 1)
            else:
                x = np.zeros((B, PER_LAG))
            out.append(x)
        return np.concatenate(out, 1)

    def __call__(self, sim, m, a):
        if self.L:
            if self._cur is None:                    # obs() not called for this decision: build the frame now
                self.obs(m)
            self.hist.append(self._cur)
            if len(self.hist) > self.L:
                del self.hist[0]
        self._cur = None
        return super().__call__(sim, m, a)


class HistPolicyCtrl:
    """Deterministic controller (rollout_direct) from a policy with history; one per rollout (it keeps state)."""

    def __init__(self, cfg, pol, lags=()):
        self.law, self.pol = HistLaw(cfg, lags), pol

    def __call__(self, sim, m):
        return self.law(sim, m, self.pol(self.law.obs(m)))


class SeedHistPolicies:
    """Several seeds' policies on one simulator (B = n_seeds * K; copy i is slice i*K:(i+1)*K), as fresh4.SeedPolicies."""

    def __init__(self, cfg, pols, K, lags=()):
        self.law, self.pols, self.K = HistLaw(cfg, lags), pols, K

    def __call__(self, sim, m):
        o = self.law.obs(m)
        K = self.K
        return self.law(sim, m, np.concatenate([p(o[i * K:(i + 1) * K]) for i, p in enumerate(self.pols)]))


class ExtVecEnv(DirectVecEnv):
    """Model-free training environment: delay 'nominal' (0) or 'rand' (uniform over DELAYS per episode and env)."""

    def __init__(self, cfg, B=16, seed=0, tau_e=0.04, delay="nominal", lags=()):
        super().__init__(cfg, "modelfree", B=B, seed=seed, tau_e=tau_e)
        assert delay in ("nominal", "rand")
        self.delay_mode, self.lags = delay, tuple(lags)
        self.obs_dim = hist_dim(self.lags)
        self.drng = np.random.default_rng(np.random.SeedSequence([int(seed), 5005]))   # separate stream
        self.last_delays = np.zeros(B, int)

    def reset(self):
        s_prof, s_noise = (int(s.generate_state(1)[0]) for s in self.seeds.spawn(2))   # as DirectVecEnv.reset
        prof = make_profiles(self.cfg, self.B, "train", s_prof)
        if self.delay_mode == "rand":
            self.last_delays = self.drng.choice(np.array(DELAYS), size=self.B)
            self.sim = RandDelaySim(self.cfg, prof, self.last_delays, noise_seed=s_noise, tau_e=self.tau_e, ff=False)
        else:
            self.sim = make_sim("modelfree", self.cfg, prof, noise_seed=s_noise, tau_e=self.tau_e)
        self.law = HistLaw(self.cfg, self.lags)
        self.sim.reset_state()
        self.sim._D_prev, self.sim._C_prev = np.zeros((self.B, 2), complex), np.zeros((self.B, 2), complex)
        self.m = self.sim.measurements()
        return self.law.obs(self.m)
