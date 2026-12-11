"""PPO for a multi-dimensional bounded action (direct harmonic control), plain NumPy. Same algorithm and conventions
as mount.rl.PPO (clipped surrogate, GAE, truncation bootstrapping, linear learning-rate decay, clipped actions), with a
diagonal Gaussian of state-independent log std per action dimension and a ZERO-initialised last policy layer, so the
deterministic policy outputs exactly 0 at the start (residual arm: exactly the baseline)."""
import copy
import numpy as np
from mount.rl import MLP, Adam


class PolicyN:
    """Deterministic policy obs (B, n) -> actions (B, A) in [-1, 1]."""
    def __init__(self, net):
        self.net = copy.deepcopy(net)

    def __call__(self, o):
        return np.clip(self.net(o), -1.0, 1.0)

    def save(self, path):
        np.savez(path, act=self.net.act, **{f"p{i}": w for i, w in enumerate(self.net.p)})

    @staticmethod
    def load(path):
        z = np.load(path)
        net = MLP([1, 1], np.random.default_rng(0), str(z["act"]))
        net.p = [z[f"p{i}"] for i in range(len(z.files) - 1)]
        return PolicyN(net)


class PPON:
    def __init__(self, obs_dim, act_dim, seed, lr=3e-4, gamma=0.99, lam=0.95, clip=0.2, epochs=10, batch=512,
                 hidden=64, std0=0.2):
        self.rng = np.random.default_rng(seed)
        self.pi = MLP([obs_dim, hidden, hidden, act_dim], self.rng, "tanh", out_scale=0.0)
        self.vf = MLP([obs_dim, hidden, hidden, 1], self.rng, "tanh")
        self.ls = np.full(act_dim, np.log(std0))
        self.po, self.vo = Adam(self.pi.p + [self.ls], lr, clip=0.5), Adam(self.vf.p, lr, clip=0.5)
        self.gamma, self.lam, self.clip, self.epochs, self.batch, self.lr0 = gamma, lam, clip, epochs, batch, lr

    def act(self, s, deterministic=False):
        m = self.pi(s)
        return m if deterministic else m + np.exp(self.ls) * self.rng.standard_normal(m.shape)

    def logp(self, s, a):
        z = (a - self.pi(s)) * np.exp(-self.ls)
        return (-0.5 * z * z - self.ls - 0.9189385).sum(1), z

    def pi_loss_grad(self, s, a, ad, lp0):
        lp, z = self.logp(s, a)
        ratio = np.exp(lp - lp0)
        clipped = np.clip(ratio, 1 - self.clip, 1 + self.clip) * ad
        glp = -(ad * ratio * (ratio * ad <= clipped)) / len(s)                 # dL/dlogp per sample
        gls = (glp[:, None] * (z * z - 1)).sum(0)
        loss = float(-np.minimum(ratio * ad, clipped).mean())
        return loss, self.pi.backward(glp[:, None] * z * np.exp(-self.ls))[0] + [gls]

    def update(self, S, A, R, s_last):
        T, B = R.shape
        V = np.concatenate([self.vf(S.reshape(T * B, -1)).reshape(T, B), self.vf(s_last).reshape(1, B)])
        adv, g = np.zeros((T, B)), 0.0
        for t in range(T - 1, -1, -1):
            g = R[t] + self.gamma * V[t + 1] - V[t] + self.gamma * self.lam * g
            adv[t] = g
        ret = (adv + V[:-1]).reshape(-1, 1)
        s, a, adv = S.reshape(T * B, -1), A.reshape(T * B, -1), adv.reshape(-1)
        lp0 = self.logp(s, a)[0]
        for _ in range(self.epochs):
            for j in np.array_split(self.rng.permutation(T * B), max(1, T * B // self.batch)):
                ad = (adv[j] - adv[j].mean()) / (adv[j].std() + 1e-8)
                self.po.step(self.pi_loss_grad(s[j], a[j], ad, lp0[j])[1])
                self.vo.step(self.vf.backward((self.vf(s[j]) - ret[j]) / len(j))[0])

    def anneal(self, frac):
        self.po.lr = self.vo.lr = self.lr0 * max(1.0 - frac, 0.0)

    def policy(self):
        return PolicyN(self.pi)


def train(env, steps, seed, hp=None, eval_fn=None, eval_every=25_000, log=None):
    """PPO on a vector env; every eval_every steps the deterministic policy is scored by eval_fn (lower is better) and
    the best is kept. Returns (best policy, curve [(steps, score)], executed steps)."""
    agent = PPON(env.obs_dim, env.act_dim, seed, **(hp or {}))
    n, curve, best, next_eval = 0, [], (np.inf, None), eval_every
    if eval_fn is not None:                                       # score of the initial (prior) policy
        sc = float(eval_fn(agent.policy())); curve.append((0, sc)); best = (sc, agent.policy())
    while n < steps:
        s, done, S, A, R = env.reset(), False, [], [], []
        while not done:
            a = agent.act(s)
            s2, r, done, _ = env.step(np.clip(a, -1, 1))
            S.append(s); A.append(a); R.append(r)
            s, n = s2, n + env.B
        agent.anneal(n / steps)
        agent.update(np.array(S), np.array(A), np.array(R), s)
        if eval_fn is not None and (n >= next_eval or n >= steps):
            pol = agent.policy(); sc = float(eval_fn(pol)); curve.append((n, sc))
            if sc < best[0]:
                best = (sc, pol)
            next_eval += eval_every
            if log:
                log(f"seed {seed} step {n:7d} val J {sc:.4f} (best {best[0]:.4f})")
    return (best[1] if best[1] is not None else agent.policy()), curve, n
