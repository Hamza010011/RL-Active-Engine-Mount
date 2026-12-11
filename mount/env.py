"""RL environments. `MountVecEnv`: B synchronous episodes. `ActiveMountEnv`: single-env Gymnasium API.

Observation (8,): features of the shared measurements (see sim.features). Action (1,) in [-1, 1],
mapped log-uniformly to mu in [mu_min, mu_max]. Reward = -block cost. Episodes are 5.5 s (275 decisions)
and end by time limit only (truncation), so value targets should bootstrap at the last step.
"""
import numpy as np
from .profiles import make_profiles
from .sim import Sim, Schedule, features, action_to_mu, residual_mu, OBS_DIM

try:  # Gymnasium is optional: the vector env and the NumPy agents do not need it
    import gymnasium as gym
    from gymnasium import spaces
    _Base = gym.Env
except ImportError:  # pragma: no cover
    gym, spaces, _Base = None, None, object


class MountVecEnv:
    def __init__(self, cfg, B=16, split="train", seed=0, lead=0.0, randomize=0.0, obs_tau=False, obs_hist=False,
                 base=None, **stress):
        """obs_hist: append the two history features (Sim(hist=True)). base: frozen schedule parameters (8,);
        the action then sets a bounded multiplicative correction of that schedule's step (residual supervisor)."""
        self.cfg, self.B, self.split, self.stress = cfg, B, split, stress
        self.obs_tau, self.obs_hist, self.obs_dim = obs_tau, obs_hist, 8 + int(obs_tau) + 2 * int(obs_hist)
        self.base = None if base is None else Schedule(np.asarray(base, float))
        self.lead, self.randomize = lead, randomize     # switch warning [s]; plant randomisation (+-fraction)
        self.seeds = np.random.SeedSequence(seed)
        self.sim = None

    def reset(self):
        """Draw B new profiles and return the first observation (B, 8)."""
        s_prof, s_noise = (int(s.generate_state(1)[0]) for s in self.seeds.spawn(2))
        kw = dict(self.stress)
        if self.randomize:                              # one random plant per batch of episodes
            sc = np.random.default_rng(s_noise).uniform(1 - self.randomize, 1 + self.randomize, 2)
            kw.update(m_scale=sc[0], k_scale=sc[1])
        prof = make_profiles(self.cfg, self.B, self.split, s_prof, lead=self.lead)
        self.sim = Sim(self.cfg, prof, noise_seed=s_noise, obs_tau=self.obs_tau, hist=self.obs_hist, **kw)
        self.m = self.sim.measurements()
        return features(self.m)

    def step(self, a):
        """a: (B,) or (B, 1) in [-1, 1]. Returns obs, reward (B,), done (all envs together), info."""
        a = np.asarray(a, float).reshape(self.B)
        mu = action_to_mu(self.cfg, a) if self.base is None else residual_mu(self.cfg, self.base(self.sim, self.m), a)
        self.m, cost, info = self.sim.step(mu)
        return features(self.m), -cost, self.sim.k >= self.cfg.nb, info


class ActiveMountEnv(_Base):
    """Gymnasium-compatible single environment (e.g. for Stable-Baselines3)."""
    metadata = {"render_modes": []}

    def __init__(self, cfg=None, split="train", seed=0, **stress):
        from .config import Cfg
        self.vec = MountVecEnv(cfg or Cfg(), 1, split, seed, **stress)
        self.obs_shape = (self.vec.obs_dim,)            # 8, or 9 with obs_tau=True (ramp-time ablation)
        if spaces is not None:
            self.observation_space = spaces.Box(-np.inf, np.inf, self.obs_shape, np.float32)
            self.action_space = spaces.Box(-1.0, 1.0, (1,), np.float32)

    def reset(self, *, seed=None, options=None):
        if gym is not None:
            super().reset(seed=seed)
        if seed is not None:
            self.vec.seeds = np.random.SeedSequence(seed)
        return self.vec.reset()[0].astype(np.float32), {}

    def step(self, action):
        o, r, done, info = self.vec.step(action)
        return o[0].astype(np.float32), float(r[0]), False, bool(done), {k: float(v[0]) for k, v in info.items()}
