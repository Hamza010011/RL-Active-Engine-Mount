"""REINFORCE with a learned value baseline (plain NumPy), for the extension in ext7/PLAN_REINFORCE.md.

What is shared with the Plan 6 PPO (harmonic/ppo.py PPON), so that only the learning rule differs:
  - networks and their initialisation (64-64 tanh actor with a zero-initialised last layer, 64-64 tanh value network,
    state-independent log standard deviation; same random-number order, so a seed gives the same initial weights),
  - sampling (Gaussian action noise from the agent's generator, actions clipped to [-1, 1] by the environment loop),
  - the optimiser (Adam, per-network gradient-norm clip 0.5) and the linear learning-rate decay to zero,
  - the data per update: one batch of 16 complete episodes of 375 decisions (6,000 interactions).

What is REINFORCE here (and differs from PPO):
  - returns: discounted Monte Carlo returns G_t = sum_k gamma^k r_{t+k} inside each complete episode, no bootstrapping
    at the episode end (PPO bootstraps with the value of the last state and uses GAE with lambda 0.95);
  - baseline: the value network's prediction V(s_t), computed BEFORE the value network is fitted on this batch;
    advantages G_t - V(s_t) are standardised over the batch (mean 0, standard deviation 1), as PPO standardises its own;
  - actor update: exactly ONE gradient step per batch on the on-policy loss -mean(A_t log pi(a_t | s_t)); no ratio,
    no clipping of the objective, no reuse of the batch (PPO: 10 epochs x 11 minibatches of its clipped surrogate);
  - value network: regression on G_t with the same 10 epochs x 11 minibatches of 512 that PPO gives its critic. The
    baseline is not the policy, so fitting it with several passes does not make the actor update off-policy.
The gamma^t factor of the discounted-objective gradient is omitted, as in common practice (and in PPO)."""
import numpy as np
from harmonic.ppo import PPON


def mc_returns(R, gamma):
    """Discounted Monte Carlo returns of complete episodes: R (T, B) -> G (T, B), G[T-1] = R[T-1]."""
    G, g = np.zeros_like(R, dtype=float), np.zeros(R.shape[1])
    for t in range(R.shape[0] - 1, -1, -1):
        g = R[t] + gamma * g
        G[t] = g
    return G


class ReinforceN(PPON):
    def __init__(self, obs_dim, act_dim, seed, lr, gamma=0.99, v_epochs=10, v_batch=512, hidden=64, std0=0.02):
        super().__init__(obs_dim, act_dim, seed, lr=lr, gamma=gamma, lam=1.0, clip=0.0, epochs=v_epochs, batch=v_batch,
                         hidden=hidden, std0=std0)                    # same construction and initialisation as PPON
        self.diag = []                                                 # per update: diagnostics only, never used

    def actor_grad(self, s, a, ad):
        """Gradient of the REINFORCE loss -mean(ad * log pi(a|s)) w.r.t. [actor parameters..., log std]."""
        _, z = self.logp(s, a)                                         # forward pass of the actor on s
        glp = -ad / len(s)                                             # dL/dlogp per sample
        gls = (glp[:, None] * (z * z - 1)).sum(0)
        return self.pi.backward(glp[:, None] * z * np.exp(-self.ls))[0] + [gls]

    def update(self, S, A, R, s_last=None):                           # s_last unused: no bootstrapping
        T, B = R.shape
        n = T * B
        G = mc_returns(R, self.gamma).reshape(-1)
        s, a = S.reshape(n, -1), A.reshape(n, -1)
        base = self.vf(s)[:, 0]                                        # baseline before this batch's value fit
        adv = G - base
        ad = (adv - adv.mean()) / (adv.std() + 1e-8)
        g = self.actor_grad(s, a, ad)
        gnorm = float(np.sqrt(sum(float((x * x).sum()) for x in g)))
        t0 = self.po.t
        self.po.step(g)                                                # the single actor step of this batch
        assert self.po.t == t0 + 1
        for _ in range(self.epochs):                                   # value network: regression on G
            for j in np.array_split(self.rng.permutation(n), max(1, n // self.batch)):
                self.vo.step(self.vf.backward((self.vf(s[j]) - G[j][:, None]) / len(j))[0])
        ev = 1.0 - float(np.var(G - base) / (np.var(G) + 1e-12))       # explained variance of the pre-fit baseline
        self.diag.append(dict(actor_grad_norm=gnorm, clipped=bool(gnorm > self.po.clip), baseline_ev=ev,
                              lr=float(self.po.lr), std=float(np.exp(self.ls).mean())))


def train(env, steps, seed, hp, eval_fn=None, eval_every=100_000, log=None):
    """Same loop as harmonic.ppo.train (complete 16-episode batches, anneal, update), with REINFORCE. Returns the FINAL
    policy, the validation curve [(interactions, score)] (empty without eval_fn; scores never influence training), the
    executed interactions and the agent (for its diagnostics)."""
    agent = ReinforceN(env.obs_dim, env.act_dim, seed, **hp)
    n, curve, next_eval = 0, [], eval_every
    if eval_fn is not None:
        curve.append((0, float(eval_fn(agent.policy()))))
    while n < steps:
        s, done, S, A, R = env.reset(), False, [], [], []
        while not done:
            a = agent.act(s)
            s2, r, done, _ = env.step(np.clip(a, -1, 1))
            S.append(s); A.append(a); R.append(r)
            s, n = s2, n + env.B
        agent.anneal(n / steps)
        agent.update(np.array(S), np.array(A), np.array(R))
        if eval_fn is not None and (n >= next_eval or n >= steps):
            curve.append((n, float(eval_fn(agent.policy()))))
            next_eval += eval_every
            if log:
                log(f"seed {seed} step {n:7d} val J {curve[-1][1]:.4f}")
    return agent.policy(), curve, n, agent
