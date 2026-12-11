"""Stability limit of the normalised step size on a given plant (noise-free, constant speed)."""
import numpy as np
from dataclasses import replace
from .profiles import make_profiles
from .sim import Sim, Fixed, rollout


def floquet_radius(cfg, rpm, mu):
    """Spectral radius, per revolution, of the noise-free, unsaturated fixed-step closed loop (plant state, weights,
    delayed command) built from the simulator's own matrices. Requires an integer number of samples per revolution."""
    N = cfg.fs * 60.0 / rpm
    assert abs(N - round(N)) < 1e-9, "Floquet analysis needs an integer number of samples per revolution"
    c = replace(cfg, sens_std=0.0, cov=0.0, t_warm=0.0)
    s = Sim(c, make_profiles(c, 1, "train", 0, steady=dict(rpm0=[rpm], m0=[1])))
    Ad, M = s.AT.T, np.eye(10)
    for n in range(10 * c.ns, 10 * c.ns + int(round(N))):
        R, XF = s.R[n, 0], s.XF[n, 0]
        dw = -mu * np.outer(XF, s.c)                    # w(n+1) = w(n) + dw x(n)
        T = np.zeros((10, 10))
        T[0:5, 0:5], T[0:5, 9] = Ad, s.bu                # x(n+1) = A x(n) + b u(n-1)
        T[5:9, 0:5], T[5:9, 5:9] = dw, np.eye(4)
        T[9, 0:5], T[9, 5:9] = R @ dw, R                 # u(n) = r(n) . w(n+1)
        M = T @ M
    return float(np.max(np.abs(np.linalg.eigvals(M))))


def floquet_limit(cfg, rpm, lo=1e-4, hi=0.5, iters=40):
    """Smallest mu at which the Floquet spectral radius reaches 1 (bisection; assumes one crossing in [lo, hi])."""
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if floquet_radius(cfg, rpm, mid) < 1 else (lo, mid)
    return float(np.sqrt(lo * hi))


def stability_limit(cfg, rpms, mus=None, **plant_kw):
    """EMPIRICAL scan: largest mu on the grid, per speed, below the first grid value seen to be unstable in a 6 s
    noise-free simulation (worst cylinder mode). It can miss slow instabilities; see floquet_limit.

    Unstable = watchdog reset, or mean residual power in the last second exceeding both the
    passive level and the level one second earlier (still growing)."""
    mus = np.geomspace(2e-4, 0.2, 49) if mus is None else mus
    c = replace(cfg, mu_min=1e-6, mu_max=1.0, sens_std=0.0, cov=0.0, t_warm=0.0)
    rpms, K, nb1 = np.asarray(rpms, float), len(rpms), int(cfg.fs / cfg.ns)
    lim = np.full(K, np.inf)
    for m0 in (0, 1):
        prof = make_profiles(c, K, "train", 0, steady=dict(rpm0=rpms, m0=np.full(K, m0)))
        sim = Sim(c, prof, rep=len(mus), init="converged", **plant_kw)   # plant property: start converged
        out = rollout(sim, Fixed(np.repeat(mus, K)))
        rho = out["Pe"] / sim.Pbar[sim.idx]
        late, prev = rho[-nb1:].mean(0), rho[-2 * nb1:-nb1].mean(0)
        bad = ((out["wd"].sum(0) > 0) | ((late > 1.0) & (late > prev))).reshape(len(mus), K)
        first = np.where(bad.any(0), bad.argmax(0), len(mus))
        lim = np.minimum(lim, np.where(first > 0, mus[np.maximum(first - 1, 0)], 0.0))
    return lim
