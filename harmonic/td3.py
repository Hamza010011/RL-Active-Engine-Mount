"""TD3 (Fujimoto et al. 2018) for the multi-action direct-control arms, in NumPy with manual backpropagation
(mount.rl.MLP / Adam). Same environment, observations, actions ([-1, 1]^12), reward, start from zero coefficients and
validation checkpoint rule as harmonic/ppo.py and harmonic/sac.py.

Design choices (documented, tuned only on validation):
  * deterministic actor a = tanh(pi(s)) whose last layer starts at exactly zero (the initial policy holds the
    coefficients, as for PPO and SAC);
  * Gaussian exploration noise of standard deviation `expl` (tuned); target-policy smoothing noise 2 x expl clipped at
    5 x expl, the ratio of the original paper (0.2 / 0.5 with exploration 0.1);
  * policy and target updates every second critic update; no uniform-random warm-up (learning starts after `start`
    interactions of the initial policy plus exploration noise); time-limit episodes always bootstrap;
  * `updates` gradient steps per vector step of B = 16 interactions.
"""
import copy, time
import numpy as np
from mount.rl import MLP, Adam


class PolicyT:
    """Deterministic TD3 policy obs (B, n) -> tanh(pi(obs)) in [-1, 1]^A (same file format as harmonic.sac.PolicyS)."""
    def __init__(self, pi):
        self.net = copy.deepcopy(pi)

    def __call__(self, o):
        return np.tanh(self.net(o))

    def save(self, path):
        np.savez(path, squash="tanh", act=self.net.act, **{f"p{i}": w for i, w in enumerate(self.net.p)})


class TD3N:
    def __init__(self, obs_dim, act_dim, seed, lr=3e-4, gamma=0.99, tau=0.005, hidden=64, batch=256, buf=600_000,
                 expl=0.03, delay=2):
        self.rng, self.A, self.gamma, self.tau, self.batch = np.random.default_rng(seed), act_dim, gamma, tau, batch
        self.expl, self.delay = expl, delay
        self.pi = MLP([obs_dim, hidden, hidden, act_dim], self.rng, "relu")
        self.pi.p[-2][:], self.pi.p[-1][:] = 0.0, 0.0             # initial deterministic action exactly 0
        self.pit = copy.deepcopy(self.pi)
        self.q = [MLP([obs_dim + act_dim, hidden, hidden, 1], self.rng, "relu") for _ in range(2)]
        self.qt = copy.deepcopy(self.q)
        self.po, self.qo = Adam(self.pi.p, lr), [Adam(q.p, lr) for q in self.q]
        f = np.float32
        self.S, self.S2 = np.zeros((buf, obs_dim), f), np.zeros((buf, obs_dim), f)
        self.Aa, self.R = np.zeros((buf, act_dim), f), np.zeros((buf, 1), f)
        self.n, self.cap, self.nupd = 0, buf, 0

    def act(self, s, deterministic=False):
        a = np.tanh(self.pi(s))
        return a if deterministic else np.clip(a + self.expl * self.rng.standard_normal(a.shape), -1, 1)

    def policy(self):
        return PolicyT(self.pi)

    def actor_loss_grad(self, s):
        """L = -mean Q_1(s, tanh(pi(s))). Returns L, grads."""
        an = np.tanh(self.pi(s))
        q = self.q[0](np.concatenate([s, an], 1))
        dqda = self.q[0].backward(np.ones((len(s), 1)))[1][:, -self.A:]
        return float(-q.mean()), self.pi.backward(-dqda * (1 - an * an) / len(s))[0]

    def store(self, s, a, r, s2):
        i = np.arange(self.n, self.n + len(s)) % self.cap
        self.S[i], self.Aa[i], self.R[i, 0], self.S2[i] = s, a, r, s2
        self.n += len(s)

    def update(self):
        j = self.rng.integers(min(self.n, self.cap), size=self.batch)
        s, a, r, s2 = (x[j].astype(float) for x in (self.S, self.Aa, self.R, self.S2))
        noise = np.clip(2 * self.expl * self.rng.standard_normal(a.shape), -5 * self.expl, 5 * self.expl)
        a2 = np.clip(np.tanh(self.pit(s2)) + noise, -1, 1)
        sa2 = np.concatenate([s2, a2], 1)
        y = r + self.gamma * np.minimum(self.qt[0](sa2), self.qt[1](sa2))
        sa = np.concatenate([s, a], 1)
        for q, opt in zip(self.q, self.qo):
            opt.step(q.backward(2 * (q(sa) - y) / len(s))[0])
        if self.nupd % self.delay == 0:
            self.po.step(self.actor_loss_grad(s)[1])
            for tgt, src in [(self.pit, self.pi)] + list(zip(self.qt, self.q)):
                for x, y_ in zip(tgt.p, src.p):
                    x += self.tau * (y_ - x)
        self.nupd += 1


def train(env, steps, seed, hp=None, eval_fn=None, eval_every=100_000, start=5_000, updates=8, log=None):
    """As harmonic.sac.train: returns (best policy, final policy, curve, executed steps, s training, s evaluating)."""
    agent = TD3N(env.obs_dim, env.act_dim, seed, **(hp or {}))
    n, curve, best, next_eval, t_eval = 0, [], (np.inf, None), eval_every, 0.0
    t0 = time.time()
    if eval_fn is not None:
        te = time.time(); sc = float(eval_fn(agent.policy())); t_eval += time.time() - te
        curve.append((0, sc)); best = (sc, agent.policy())
    while n < steps:
        s, done = env.reset(), False
        while not done:
            a = agent.act(s)
            s2, r, done, _ = env.step(a)
            agent.store(s, a, r, s2)
            s, n = s2, n + env.B
            if n >= start:
                for _ in range(updates):
                    agent.update()
        if eval_fn is not None and (n >= next_eval or n >= steps):
            te = time.time(); pol = agent.policy(); sc = float(eval_fn(pol)); t_eval += time.time() - te
            curve.append((n, sc))
            if sc < best[0]:
                best = (sc, pol)
            next_eval += eval_every
            if log:
                log(f"seed {seed} step {n:7d} val J {sc:.4f} (best {best[0]:.4f})")
    return best[1], agent.policy(), curve, n, time.time() - t0 - t_eval, t_eval
