"""Learned coefficient update laws (direct harmonic control, no FxLMS). Three arms share one action form; per order k
    C_fb <- prior_fb + dm * C_fb + dg * b,      C_mem = prior_mem + dh * h
with complex corrections dm, dg, dh set by the policy every 20 ms (6 actions per order, 12 in total, in [-1, 1]):

  arm 'residual'  : prior = IMC + phase memory (fit_memory.json); b = IMC target C* = -S_hat* D_c/(|S_hat|^2 + lam);
                    h = latched direction -S_hat* D_lat/(|S_hat|^2 + lam). Zero actions reproduce IMC + memory EXACTLY.
  arm 'scratch'   : prior_fb = C_fb (hold), prior_mem = 0; b and h as above. Zero actions = no control: the policy must
                    discover the update law, with the same information as the baselines.
  arm 'modelfree' : prior as 'scratch'; no nominal model anywhere: b = measured residual phasor E_hat, h = feedback
                    coefficients latched before the switch command (C_lat); no inertia feedforward (it needs the
                    model); the controller also runs its own warm-up (the shared warm-up law uses the model).

Observations are invariant to a common rotation of each order's phasors (products such as Re(conj(c) b)), so the
learned law is rotation-equivariant by construction: the disturbance phase, random per profile, need not be learned.
"""
import json, os
import numpy as np
from mount.profiles import make_profiles
from .direct import DirectSim, IMC, IMCMemory

ARMS = ("residual", "scratch", "modelfree")
ACT_DIM = 12
S0 = 100.0                                                    # phasor scale for the features [N]
_FM = json.load(open(os.path.join(os.path.dirname(__file__), "dev", "fit_memory.json")))
# correction bounds (real and imaginary part each in [-beta, beta]); per order for dh
BETA = {"residual": dict(m=0.3, g=0.3, h=(4.0, 0.5)),
        "scratch": dict(m=1.0, g=1.0, h=(16.0, 2.0)),
        "modelfree": dict(m=1.0, g=1.5, h=(16.0, 2.0))}


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


class Law:
    """Maps policy actions (B, 12) to (C_fb, C_mem) for a given arm; also builds the observation."""
    def __init__(self, arm, cfg):
        assert arm in ARMS
        self.arm, self.cfg = arm, cfg
        self.base = IMCMemory(_FM["alpha"], cfg.lam, _FM["p"]) if arm == "residual" else None
        self.a_prev = None

    def basis(self, m):
        if self.arm == "modelfree":
            b, h = m["E"], m["C_lat"]
        else:
            S2 = np.abs(m["S"]) ** 2
            b = -np.conj(m["S"]) * m["Dc"] / (S2 + self.cfg.lam)
            h = -np.conj(m["S"]) * m["D_lat"] / (S2 + self.cfg.lam)
        return b, np.where(m["has_lat"][:, None], h, 0.0)

    def obs(self, m):
        c, (b, h), E = m["Cfb"], self.basis(m), m["E"]
        f = []
        for k in (0, 1):
            ck, bk, hk = c[:, k] / S0, b[:, k] / S0, h[:, k] / S0
            cb, ch, bh = np.conj(ck) * bk, np.conj(ck) * hk, np.conj(bk) * hk
            f += [slog(np.abs(ck)), slog(np.abs(bk)), slog(np.abs(E[:, k]) / S0), slog(cb.real), slog(cb.imag),
                  slog(np.abs(hk)), slog(ch.real), slog(ch.imag), slog(bh.real), slog(bh.imag)]
        B = len(c)
        a_prev = np.zeros((B, ACT_DIM)) if self.a_prev is None else self.a_prev
        f += [(m["rpm"] - 2000.0) / 1000.0, np.clip(m["rate"] / 1000.0, -3, 3), m["mode"], m["since"],
              m["has_lat"].astype(float), m["lat_dir"], slog(m["rms"] / S0)]
        return np.concatenate([np.stack(f, 1), a_prev], 1)

    def __call__(self, sim, m, a):
        """Actions a (B, 12) in [-1, 1] -> (C_fb, C_mem)."""
        a = np.clip(np.asarray(a, float), -1, 1)
        self.a_prev = a
        bt = BETA[self.arm]
        z = lambda j: a[:, j::6] + 1j * a[:, j + 1::6]                # (B, 2): orders 1, 2
        dm, dg, dh = bt["m"] * z(0), bt["g"] * z(2), np.asarray(bt["h"]) * z(4)
        b, h = self.basis(m)
        if self.arm == "residual":
            fb0, mem0 = self.base(sim, m)
        else:
            fb0, mem0 = m["Cfb"], np.zeros_like(m["Cfb"])
        return fb0 + dm * m["Cfb"] + dg * b, mem0 + dh * h


class PolicyCtrl:
    """Deterministic controller from a policy obs -> actions, usable with rollout_direct."""
    def __init__(self, arm, cfg, pol):
        self.law, self.pol = Law(arm, cfg), pol

    def __call__(self, sim, m):
        return self.law(sim, m, self.pol(self.law.obs(m)))


def make_sim(arm, cfg, prof, **kw):
    """Direct simulator configured for an arm (the model-free arm has no inertia feedforward)."""
    return DirectSim(cfg, prof, ff=(arm != "modelfree"), **kw)


def warm_law(arm, cfg):
    """Shared IMC warm-up for the arms that have the model; None = own warm-up (model-free)."""
    return None if arm == "modelfree" else IMC(0.5, cfg.lam)


OBS_DIM = 2 * 10 + 7 + ACT_DIM


class DirectVecEnv:
    """B synchronous episodes on fresh training profiles. Episodes: the scored blocks after the shared IMC warm-up,
    or (model-free arm) every block from zero coefficients including the warm-up. Reward = -block cost."""
    def __init__(self, cfg, arm, B=16, seed=0, tau_e=0.04):
        self.cfg, self.arm, self.B, self.tau_e = cfg, arm, B, tau_e
        self.obs_dim, self.act_dim = OBS_DIM, ACT_DIM
        self.seeds = np.random.SeedSequence(seed)

    def reset(self):
        s_prof, s_noise = (int(s.generate_state(1)[0]) for s in self.seeds.spawn(2))
        prof = make_profiles(self.cfg, self.B, "train", s_prof)
        self.sim = make_sim(self.arm, self.cfg, prof, noise_seed=s_noise, tau_e=self.tau_e)
        self.law = Law(self.arm, self.cfg)
        w = warm_law(self.arm, self.cfg)
        if w is None:
            self.sim.reset_state()
            self.sim._D_prev, self.sim._C_prev = np.zeros((self.B, 2), complex), np.zeros((self.B, 2), complex)
            self.m = self.sim.measurements()
        else:
            self.m = self.sim.reset(w)
        return self.law.obs(self.m)

    def step(self, a):
        Cfb, Cmem = self.law(self.sim, self.m, a)
        self.m, cost, info = self.sim.step(Cfb, Cmem)
        return self.law.obs(self.m), -cost, self.sim.k >= self.cfg.nb, info
