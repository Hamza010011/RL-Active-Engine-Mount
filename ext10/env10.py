"""Extension D: training environment with one hidden delay change per episode, and the scheduled-change rollout.

SwitchVecEnv is ext5.env.ExtVecEnv(delay="rand", no history) with three differences, and no other:
- the simulator always has buffer capacity for the largest extra delay (D_MAX = 4 samples), and the episode's initial
  delays are then set with RandDelaySim.set_delays();
- at reset it also draws, per environment, a final delay different from the initial one (uniform over the other four
  values) and a change block k_c uniform over 150..250 (3.00-5.00 s after episode start), from two new random
  streams, so the profile, sensor-noise, initial-delay and exploration draws are exactly those of FR with the same seed;
- before each 20 ms block k it sets the delays to d1 where k >= k_c and d0 otherwise. The plant, controller, estimator
  and command buffer are never reset or interpolated at the change.
The delays, the change block and any change flag never enter the observation (the observation is HistLaw's, as FR).
With switch=False the final delay equals the initial one (development check 1)."""
import numpy as np
from ext5.env import ExtVecEnv, RandDelaySim, HistLaw, make_profiles
from ext10.config10 import DELAYS, D_MAX, K_CHANGE, STREAM_FINAL, STREAM_TIME


class SwitchVecEnv(ExtVecEnv):
    def __init__(self, cfg, B=16, seed=0, tau_e=0.04, switch=True):
        super().__init__(cfg, B=B, seed=seed, tau_e=tau_e, delay="rand", lags=())
        self.switch = bool(switch)
        self.frng = np.random.default_rng(np.random.SeedSequence([int(seed), STREAM_FINAL]))
        self.trng = np.random.default_rng(np.random.SeedSequence([int(seed), STREAM_TIME]))

    def reset(self):
        s_prof, s_noise = (int(s.generate_state(1)[0]) for s in self.seeds.spawn(2))   # as ExtVecEnv.reset
        prof = make_profiles(self.cfg, self.B, "train", s_prof)
        d0, d1, kc = self.draw()
        self.d0, self.d1, self.kc = d0, d1, kc
        self.last_delays = d0
        self.sim = RandDelaySim(self.cfg, prof, np.full(self.B, D_MAX), noise_seed=s_noise, tau_e=self.tau_e, ff=False)
        self.sim.set_delays(d0)
        self.law = HistLaw(self.cfg, ())
        self.sim.reset_state()
        self.sim._D_prev, self.sim._C_prev = np.zeros((self.B, 2), complex), np.zeros((self.B, 2), complex)
        self.m = self.sim.measurements()
        return self.law.obs(self.m)

    def draw(self):
        """One episode's hidden schedule per environment: initial delay (FR's stream and call), final delay (one of the
        other four values) and change block, each from its own stream."""
        d0 = self.drng.choice(np.array(DELAYS), size=self.B)                           # FR's initial-delay draw
        off = self.frng.integers(0, len(DELAYS) - 1, size=self.B)                       # 0..3: one of the other four
        kc = self.trng.integers(K_CHANGE[0], K_CHANGE[1] + 1, size=self.B)
        d1 = (d0 + 1 + off) % len(DELAYS) if self.switch else d0.copy()
        return d0, d1, kc

    def current_delays(self):
        return np.where(self.sim.k >= self.kc, self.d1, self.d0)

    def step(self, a):
        self.sim.set_delays(self.current_delays())      # before advancing block k = self.sim.k
        return super().step(a)


class Track10:
    """Pass-through wrapper: mean training reward per rollout, and the number of environment-blocks spent at each delay
    in each block of the episode (to check that the delay distribution at each time is uniform)."""

    def __init__(self, env):
        self.env, self.B, self.obs_dim, self.act_dim = env, env.B, env.obs_dim, env.act_dim
        self.rew, self._r, self._n = [], 0.0, 0
        self.occupancy = np.zeros((len(DELAYS), env.cfg.nb), np.int64)
        self.kc_counts = np.zeros(K_CHANGE[1] - K_CHANGE[0] + 1, np.int64)
        self.pairs = np.zeros((len(DELAYS), len(DELAYS)), np.int64)

    def reset(self):
        self._r, self._n = 0.0, 0
        o = self.env.reset()
        e, nb = self.env, self.env.cfg.nb
        k = np.arange(nb)
        for b in range(self.B):
            after = k >= e.kc[b]
            self.occupancy[e.d0[b], ~after] += 1
            self.occupancy[e.d1[b], after] += 1
        np.add.at(self.kc_counts, e.kc - K_CHANGE[0], 1)
        np.add.at(self.pairs, (e.d0, e.d1), 1)
        return o

    def step(self, a):
        s, r, done, info = self.env.step(a)
        self._r, self._n = self._r + float(r.sum()), self._n + r.size
        if done:
            self.rew.append(self._r / self._n)
        return s, r, done, info


def rollout_sched(sim, ctrl, d0, d1, kc):
    """Own-law start-up from zero coefficients at the initial delays d0 (every k_c is after the unscored start-up), then
    the scored blocks with delays d1 from block k_c on (absolute block index, as in training). sim must be a
    RandDelaySim with capacity D_MAX. Returns block arrays (nb - pre, B) and the start-up powers."""
    cfg = sim.cfg
    d0, d1, kc = (np.broadcast_to(np.asarray(v, int), (sim.B,)) for v in (d0, d1, kc))
    assert kc.min() > cfg.pre and kc.max() < cfg.nb and sim.delay == D_MAX
    sim.set_delays(d0)
    m, n = sim.reset(ctrl), cfg.nb - cfg.pre
    out = {q: np.empty((n, sim.B)) for q in ("cost", "Pe", "Pu", "peak", "wd")}
    for k in range(n):
        sim.set_delays(np.where(sim.k >= kc, d1, d0))
        m, cost, info = sim.step_ctrl(ctrl, m)
        out["cost"][k] = cost
        for q in ("Pe", "Pu", "peak", "wd"):
            out[q][k] = info[q]
    out["startup_Pe"] = np.array(sim.startup)
    return out


def window(kc, pre, start, length, n):
    """Scored-block index matrix (length, B) for the window [k_c + start, k_c + start + length) of each environment."""
    idx = (np.asarray(kc) - pre)[None, :] + start + np.arange(length)[:, None]
    assert idx.min() >= 0 and idx.max() < n, "window outside the scored blocks"
    return idx
