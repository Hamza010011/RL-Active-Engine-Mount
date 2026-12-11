"""SAC, TD3 and PPO in plain NumPy (manual backpropagation) for the 1-D step-size action.

Written because PyTorch / Stable-Baselines3 were not installable where the study was run; the
algorithms follow Haarnoja et al. (2018), Fujimoto et al. (2018) and Schulman et al. (2017).
"""
import copy
import numpy as np
from .sim import OBS_DIM


class MLP:
    """Fully connected net; hidden activation relu or tanh, linear output."""

    def __init__(self, sizes, rng, act="relu", out_scale=1.0):
        self.act, self.p = act, []
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            W = rng.standard_normal((a, b)) * np.sqrt((2.0 if act == "relu" else 1.0) / a)
            self.p += [W * (out_scale if i == len(sizes) - 2 else 1.0), np.zeros(b)]

    def __call__(self, x):
        self.h, n = [x], len(self.p)
        for i in range(0, n, 2):
            x = x @ self.p[i] + self.p[i + 1]
            if i < n - 2:
                x = np.maximum(x, 0) if self.act == "relu" else np.tanh(x)
            self.h.append(x)
        return x

    def backward(self, g):
        """g = dL/d(output) for the last forward pass -> (parameter gradients, dL/d(input))."""
        n, grads = len(self.p), [None] * len(self.p)
        for i in range(n - 2, -1, -2):
            if i < n - 2:
                h = self.h[i // 2 + 1]
                g = g * (h > 0) if self.act == "relu" else g * (1 - h * h)
            grads[i], grads[i + 1] = self.h[i // 2].T @ g, g.sum(0)
            g = g @ self.p[i].T
        return grads, g


class Adam:
    def __init__(self, params, lr, clip=None):
        self.p, self.lr, self.clip, self.t = params, lr, clip, 0
        self.m, self.v = [np.zeros_like(x) for x in params], [np.zeros_like(x) for x in params]

    def step(self, grads):
        if self.clip is not None:
            norm = np.sqrt(sum(float((g * g).sum()) for g in grads))
            if norm > self.clip:
                grads = [g * (self.clip / norm) for g in grads]
        self.t += 1
        a = self.lr * np.sqrt(1 - 0.999**self.t) / (1 - 0.9**self.t)
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            p -= a * m / (np.sqrt(v) + 1e-8)


class Pol:
    """Deterministic policy obs (B, 8) -> action (B,) in [-1, 1]; squash is 'tanh' (SAC, TD3) or 'clip' (PPO)."""

    def __init__(self, net, squash):
        self.net, self.squash = copy.deepcopy(net), squash

    def __call__(self, o):
        y = self.net(o)[:, 0]
        return np.tanh(y) if self.squash == "tanh" else np.clip(y, -1, 1)

    def save(self, path):
        np.savez(path, squash=self.squash, act=self.net.act, **{f"p{i}": w for i, w in enumerate(self.net.p)})

    @staticmethod
    def load(path):
        z = np.load(path)
        net = MLP([1, 1], np.random.default_rng(0), str(z["act"]))
        net.p = [z[f"p{i}"] for i in range(len(z.files) - 2)]
        return Pol(net, str(z["squash"]))


def _polyak(tgt, src, tau):
    for a, b in zip(tgt.p, src.p):
        a += tau * (b - a)


class _OffPolicy:
    """Shared replay buffer, twin critics and training loop for SAC and TD3."""

    def __init__(self, obs_dim, seed, lr=3e-4, gamma=0.99, tau=0.005, hidden=64, batch=256, buf=200_000):
        self.rng, self.gamma, self.tau, self.batch = np.random.default_rng(seed), gamma, tau, batch
        self.q = [MLP([obs_dim + 1, hidden, hidden, 1], self.rng) for _ in range(2)]
        self.qt = copy.deepcopy(self.q)
        self.qo = [Adam(q.p, lr) for q in self.q]
        self.S, self.S2 = np.zeros((buf, obs_dim)), np.zeros((buf, obs_dim))
        self.A, self.Rw, self.n, self.cap, self.nupd = np.zeros((buf, 1)), np.zeros((buf, 1)), 0, buf, 0

    def store(self, s, a, r, s2):
        i = np.arange(self.n, self.n + len(s)) % self.cap
        self.S[i], self.A[i, 0], self.Rw[i, 0], self.S2[i] = s, a, r, s2
        self.n += len(s)

    def _critic_step(self, s, a, y):
        sa = np.concatenate([s, a], 1)
        for q, opt in zip(self.q, self.qo):
            opt.step(q.backward(2 * (q(sa) - y) / len(s))[0])

    def _q_min_target(self, s2, a2):
        sa = np.concatenate([s2, a2], 1)
        return np.minimum(self.qt[0](sa), self.qt[1](sa))

    def update(self):
        j = self.rng.integers(min(self.n, self.cap), size=self.batch)
        self._update(self.S[j], self.A[j], self.Rw[j], self.S2[j])
        self.nupd += 1


class SAC(_OffPolicy):
    def __init__(self, obs_dim, seed, lr=3e-4, alpha0=0.2, target_entropy=-1.0, **kw):
        super().__init__(obs_dim, seed, lr=lr, **kw)
        self.pi = MLP([obs_dim, kw.get("hidden", 64), kw.get("hidden", 64), 2], self.rng, out_scale=0.1)
        self.po = Adam(self.pi.p, lr)
        self.la, self.lao, self.h_t = [np.array([np.log(alpha0)])], None, target_entropy
        self.lao = Adam(self.la, lr)

    def _sample(self, s, eps=None):
        out = self.pi(s)
        m, ls = out[:, :1], np.clip(out[:, 1:], -5, 2)
        eps = self.rng.standard_normal(m.shape) if eps is None else eps
        a = np.tanh(m + np.exp(ls) * eps)
        logp = -0.5 * eps**2 - ls - 0.9189385 - np.log(1 - a * a + 1e-6)
        return a, logp, (eps, ls, out[:, 1:])

    def actor_loss_grad(self, s, eps, alpha):
        """L = mean(alpha log pi(a|s) - min_i Q_i(s, a)), a = tanh(m + sigma eps). Returns L, log pi, grads."""
        an, lp, (eps, ls, raw) = self._sample(s, eps)
        sa = np.concatenate([s, an], 1)
        q1, q2 = self.q[0](sa), self.q[1](sa)
        dqda = np.where(q1 <= q2, self.q[0].backward(np.ones_like(q1))[1][:, -1:],
                        self.q[1].backward(np.ones_like(q2))[1][:, -1:])
        gu = (alpha * 2 * an * (1 - an * an) / (1 - an * an + 1e-6) - dqda * (1 - an * an)) / len(s)
        gls = (-alpha / len(s) + gu * np.exp(ls) * eps) * ((raw > -5) & (raw < 2))
        self.pi(s)
        return float((alpha * lp - np.minimum(q1, q2)).mean()), lp, self.pi.backward(np.concatenate([gu, gls], 1))[0]

    def act(self, s, deterministic=False):
        return np.tanh(self.pi(s)[:, 0]) if deterministic else self._sample(s)[0][:, 0]

    def _update(self, s, a, r, s2):
        alpha = float(np.exp(self.la[0][0]))
        a2, lp2, _ = self._sample(s2)
        self._critic_step(s, a, r + self.gamma * (self._q_min_target(s2, a2) - alpha * lp2))
        _, lp, grads = self.actor_loss_grad(s, self.rng.standard_normal((len(s), 1)), alpha)
        self.po.step(grads)
        self.lao.step([np.array([-(lp.mean() + self.h_t)])])      # temperature: E[-log pi] -> target entropy
        for qt, q in zip(self.qt, self.q):
            _polyak(qt, q, self.tau)

    def policy(self):
        return Pol(self.pi, "tanh")


class TD3(_OffPolicy):
    def __init__(self, obs_dim, seed, lr=3e-4, expl=0.2, **kw):
        super().__init__(obs_dim, seed, lr=lr, **kw)
        self.pi = MLP([obs_dim, kw.get("hidden", 64), kw.get("hidden", 64), 1], self.rng, out_scale=0.1)
        self.pit, self.po, self.expl = copy.deepcopy(self.pi), Adam(self.pi.p, lr), expl

    def act(self, s, deterministic=False):
        a = np.tanh(self.pi(s)[:, 0])
        return a if deterministic else np.clip(a + self.expl * self.rng.standard_normal(a.shape), -1, 1)

    def _update(self, s, a, r, s2):
        noise = np.clip(0.2 * self.rng.standard_normal((len(s), 1)), -0.5, 0.5)
        a2 = np.clip(np.tanh(self.pit(s2)) + noise, -1, 1)
        self._critic_step(s, a, r + self.gamma * self._q_min_target(s2, a2))
        if self.nupd % 2 == 0:                                    # delayed policy and target updates
            self.po.step(self.actor_loss_grad(s)[1])
            _polyak(self.pit, self.pi, self.tau)
            for qt, q in zip(self.qt, self.q):
                _polyak(qt, q, self.tau)

    def actor_loss_grad(self, s):
        """L = -mean Q_1(s, tanh(pi(s))). Returns L, grads."""
        an = np.tanh(self.pi(s))
        q = self.q[0](np.concatenate([s, an], 1))
        dqda = self.q[0].backward(np.ones((len(s), 1)))[1][:, -1:]
        return float(-q.mean()), self.pi.backward(-dqda * (1 - an * an) / len(s))[0]

    def policy(self):
        return Pol(self.pi, "tanh")


class PPO:
    def __init__(self, obs_dim, seed, lr=3e-4, gamma=0.99, lam=0.95, clip=0.2, epochs=10, batch=512,
                 ent=0.0, hidden=64, std0=0.5, out_scale=0.1):
        self.rng = np.random.default_rng(seed)
        self.pi = MLP([obs_dim, hidden, hidden, 1], self.rng, "tanh", out_scale=out_scale)   # 0: mean action starts at 0
        self.vf = MLP([obs_dim, hidden, hidden, 1], self.rng, "tanh")
        self.ls = np.array([np.log(std0)])
        self.po, self.vo = Adam(self.pi.p + [self.ls], lr, clip=0.5), Adam(self.vf.p, lr, clip=0.5)
        self.gamma, self.lam, self.clip, self.epochs, self.batch, self.ent = gamma, lam, clip, epochs, batch, ent
        self.lr0 = lr

    def act(self, s, deterministic=False):
        m = self.pi(s)[:, 0]
        return m if deterministic else m + np.exp(self.ls[0]) * self.rng.standard_normal(m.shape)

    def logp(self, s, a):
        z = (a - self.pi(s)[:, 0]) * np.exp(-self.ls[0])
        return -0.5 * z * z - self.ls[0] - 0.9189385, z

    def pi_loss_grad(self, s, a, ad, lp0):
        """Clipped surrogate L = -mean min(r A, clip(r) A) - ent * H. Returns L, grads (net params + log std)."""
        lp, z = self.logp(s, a)
        ratio = np.exp(lp - lp0)
        clipped = np.clip(ratio, 1 - self.clip, 1 + self.clip) * ad
        glp = -(ad * ratio * (ratio * ad <= clipped)) / len(s)
        gls = np.array([(glp * (z * z - 1)).sum() - self.ent])
        loss = float(-np.minimum(ratio * ad, clipped).mean() - self.ent * self.ls[0])
        return loss, self.pi.backward((glp * z * np.exp(-self.ls[0]))[:, None])[0] + [gls]

    def update(self, S, A, R, s_last):
        """S (T, B, obs), A, R (T, B): one rollout of synchronous, time-limit-truncated episodes."""
        T, B = R.shape
        V = np.concatenate([self.vf(S.reshape(T * B, -1)).reshape(T, B), self.vf(s_last).reshape(1, B)])
        adv, g = np.zeros((T, B)), 0.0
        for t in range(T - 1, -1, -1):                            # GAE, bootstrapping at truncation
            g = R[t] + self.gamma * V[t + 1] - V[t] + self.gamma * self.lam * g
            adv[t] = g
        ret = (adv + V[:-1]).reshape(-1, 1)
        s, a, adv = S.reshape(T * B, -1), A.reshape(-1), adv.reshape(-1)
        lp0 = self.logp(s, a)[0]
        for _ in range(self.epochs):
            for j in np.array_split(self.rng.permutation(T * B), max(1, T * B // self.batch)):
                ad = (adv[j] - adv[j].mean()) / (adv[j].std() + 1e-8)
                self.po.step(self.pi_loss_grad(s[j], a[j], ad, lp0[j])[1])
                self.vo.step(self.vf.backward((self.vf(s[j]) - ret[j]) / len(j))[0])

    def anneal(self, frac):
        """Linear learning-rate decay to zero over training."""
        self.po.lr = self.vo.lr = self.lr0 * max(1.0 - frac, 0.0)

    def policy(self):
        return Pol(self.pi, "clip")


ALGOS = dict(sac=SAC, td3=TD3, ppo=PPO)


def train(algo, env, steps, seed, hp=None, eval_fn=None, eval_every=25_000, start=5_000, updates=2, log=None):
    """Train for `steps` environment steps. Every `eval_every` steps the deterministic policy is scored
    with eval_fn (lower is better); the best-scoring policy is returned with the learning curve.
    Off-policy agents make `updates` gradient steps per vector step after `start` random steps."""
    agent = ALGOS[algo](getattr(env, "obs_dim", OBS_DIM), seed, **(hp or {}))
    rng, B, n, curve, best = np.random.default_rng(seed + 10_000), env.B, 0, [], (np.inf, None)
    next_eval = eval_every
    while n < steps:
        s, done, buf = env.reset(), False, ([], [], [])
        while not done:
            a = rng.uniform(-1, 1, B) if (algo != "ppo" and n < start) else agent.act(s)
            s2, r, done, _ = env.step(np.clip(a, -1, 1))
            if algo == "ppo":
                for b, v in zip(buf, (s, a, r)):
                    b.append(v)
            else:
                agent.store(s, a, r, s2)
                if n >= start:
                    for _ in range(updates):
                        agent.update()
            s, n = s2, n + B
        if algo == "ppo":
            agent.anneal(n / steps)
            agent.update(np.array(buf[0]), np.array(buf[1]), np.array(buf[2]), s)
        if eval_fn is not None and (n >= next_eval or n >= steps):
            pol = agent.policy()
            score = float(eval_fn(pol))
            curve.append((n, score))
            if score < best[0]:
                best = (score, pol)
            next_eval += eval_every
            if log:
                log(f"{algo} seed {seed} step {n:7d} val J {score:.4f} (best {best[0]:.4f})")
    return (best[1] if best[1] is not None else agent.policy()), curve
