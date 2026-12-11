"""Soft actor-critic (Haarnoja et al. 2018, automatic temperature) for the multi-action direct-control arms, in NumPy
with manual backpropagation (mount.rl.MLP / Adam). Same environment, observations, actions ([-1, 1]^12, corrections of
the harmonic update law), reward, start from zero coefficients and validation checkpoint rule as harmonic/ppo.py.

Design choices (documented, tuned only on validation):
  * tanh-squashed diagonal Gaussian actor; its mean head starts at exactly zero (as the PPO policy), so the initial
    deterministic action holds the coefficients; the log-std head starts state-independent at log(std0);
  * no uniform-random warm-up: in direct control uniform random corrections in [-1, 1]^12 are large; the first `start`
    interactions use the initial stochastic policy, then learning begins;
  * temperature tuned towards a target entropy of `h_per_dim` nats per action dimension (default std0 matches it:
    std0 = exp(h_per_dim - 1.4189), the standard deviation of a Gaussian with that entropy);
  * episodes end by a time limit, so targets always bootstrap (no terminal flag);
  * `updates` gradient steps per vector step of B = 16 interactions (update-to-data ratio updates / 16).
"""
import copy, time
import numpy as np
from mount.rl import MLP, Adam

LOG2PI_2 = 0.9189385332046727


class PolicyS:
    """Deterministic SAC policy obs (B, n) -> tanh(mean) in [-1, 1]^A."""
    def __init__(self, pi, A):
        self.net = copy.deepcopy(pi)
        self.net.p[-2], self.net.p[-1] = self.net.p[-2][:, :A].copy(), self.net.p[-1][:A].copy()

    def __call__(self, o):
        return np.tanh(self.net(o))

    def save(self, path):
        np.savez(path, squash="tanh", act=self.net.act, **{f"p{i}": w for i, w in enumerate(self.net.p)})

    @staticmethod
    def load(path):
        z = np.load(path)
        net = MLP([1, 1], np.random.default_rng(0), str(z["act"]))
        net.p = [z[f"p{i}"] for i in range(len([k for k in z.files if k.startswith("p")]))]
        pol = PolicyS.__new__(PolicyS); pol.net = net
        return pol


class SACN:
    def __init__(self, obs_dim, act_dim, seed, lr=3e-4, gamma=0.99, tau=0.005, hidden=64, batch=256, buf=600_000,
                 h_per_dim=-2.0, std0=None, alpha0=1e-3):
        self.rng, self.A, self.gamma, self.tau, self.batch = np.random.default_rng(seed), act_dim, gamma, tau, batch
        A = act_dim
        self.pi = MLP([obs_dim, hidden, hidden, 2 * A], self.rng, "relu")
        std0 = float(np.exp(h_per_dim - (LOG2PI_2 + 0.5))) if std0 is None else std0
        self.pi.p[-2][:] = 0.0                                   # mean and log-std heads start state-independent
        self.pi.p[-1][:A], self.pi.p[-1][A:] = 0.0, np.log(std0)
        self.q = [MLP([obs_dim + A, hidden, hidden, 1], self.rng, "relu") for _ in range(2)]
        self.qt = copy.deepcopy(self.q)
        self.po, self.qo = Adam(self.pi.p, lr), [Adam(q.p, lr) for q in self.q]
        self.la = [np.array([np.log(alpha0)])]
        self.lao, self.h_t = Adam(self.la, lr), h_per_dim * A
        f = np.float32
        self.S, self.S2 = np.zeros((buf, obs_dim), f), np.zeros((buf, obs_dim), f)
        self.Aa, self.R = np.zeros((buf, A), f), np.zeros((buf, 1), f)
        self.n, self.cap, self.nupd = 0, buf, 0

    # ---------------------------------------------------------------- policy
    def _sample(self, s, eps=None):
        out = self.pi(s)
        m, raw = out[:, :self.A], out[:, self.A:]
        ls = np.clip(raw, -10.0, 2.0)
        eps = self.rng.standard_normal(m.shape) if eps is None else eps
        a = np.tanh(m + np.exp(ls) * eps)
        logp = (-0.5 * eps**2 - ls - LOG2PI_2 - np.log(1 - a * a + 1e-6)).sum(1, keepdims=True)
        return a, logp, (eps, ls, raw)

    def act(self, s, deterministic=False):
        return np.tanh(self.pi(s)[:, :self.A]) if deterministic else self._sample(s)[0]

    def policy(self):
        return PolicyS(self.pi, self.A)

    # ---------------------------------------------------------------- losses
    def actor_loss_grad(self, s, eps, alpha):
        """L = mean(alpha log pi(a|s) - min_i Q_i(s, a)), a = tanh(m + sigma eps). Returns L, log pi, grads."""
        an, lp, (eps, ls, raw) = self._sample(s, eps)
        sa = np.concatenate([s, an], 1)
        q1, q2 = self.q[0](sa), self.q[1](sa)
        d1 = self.q[0].backward(np.ones_like(q1))[1][:, -self.A:]
        d2 = self.q[1].backward(np.ones_like(q2))[1][:, -self.A:]
        dqda = np.where(q1 <= q2, d1, d2)
        one = 1 - an * an
        gu = (alpha * 2 * an * one / (one + 1e-6) - dqda * one) / len(s)          # dL/du, u = m + sigma eps
        gls = (-alpha / len(s) + gu * np.exp(ls) * eps) * ((raw > -10) & (raw < 2))
        self.pi(s)
        loss = float((alpha * lp - np.minimum(q1, q2)).mean())
        return loss, lp, self.pi.backward(np.concatenate([gu, gls], 1))[0]

    def _critic_step(self, s, a, y):
        sa = np.concatenate([s, a], 1)
        for q, opt in zip(self.q, self.qo):
            opt.step(q.backward(2 * (q(sa) - y) / len(s))[0])

    def store(self, s, a, r, s2):
        i = np.arange(self.n, self.n + len(s)) % self.cap
        self.S[i], self.Aa[i], self.R[i, 0], self.S2[i] = s, a, r, s2
        self.n += len(s)

    def update(self):
        j = self.rng.integers(min(self.n, self.cap), size=self.batch)
        s, a, r, s2 = (x[j].astype(float) for x in (self.S, self.Aa, self.R, self.S2))
        alpha = float(np.exp(self.la[0][0]))
        a2, lp2, _ = self._sample(s2)
        sa2 = np.concatenate([s2, a2], 1)
        y = r + self.gamma * (np.minimum(self.qt[0](sa2), self.qt[1](sa2)) - alpha * lp2)
        self._critic_step(s, a, y)
        _, lp, grads = self.actor_loss_grad(s, self.rng.standard_normal((len(s), self.A)), alpha)
        self.po.step(grads)
        self.lao.step([np.array([-(lp.mean() + self.h_t)])])     # temperature: E[-log pi] -> target entropy
        for qt, q in zip(self.qt, self.q):
            for x, y_ in zip(qt.p, q.p):
                x += self.tau * (y_ - x)
        self.nupd += 1


def train(env, steps, seed, hp=None, eval_fn=None, eval_every=100_000, start=5_000, updates=8, log=None):
    """SAC on a vector env. The deterministic policy is scored by eval_fn at the start and at the first episode end
    after every eval_every interactions (the same points as harmonic/ppo.py), and at the end; the best is kept.
    Returns (best policy, final policy, curve [(steps, score)], executed steps, seconds training, seconds evaluating)."""
    agent = SACN(env.obs_dim, env.act_dim, seed, **(hp or {}))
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
                log(f"seed {seed} step {n:7d} val J {sc:.4f} (best {best[0]:.4f}) alpha {np.exp(agent.la[0][0]):.2e}")
    return best[1], agent.policy(), curve, n, time.time() - t0 - t_eval, t_eval
