"""Two-mass active mount: engine on mount/actuator above body on suspension.

States [x1, v1, x2, v2, fa]; inputs [u (actuator command), F (engine force)];
output F_T = km(x1-x2) + bm(v1-v2) - fa, the net force the mount transmits to the body.
"""
import numpy as np
from scipy.signal import cont2discrete


def continuous(cfg, m_scale=1.0, k_scale=1.0):
    me, mb = cfg.me * m_scale, cfg.mb * m_scale
    km, ks = cfg.km * k_scale, cfg.ks * k_scale
    bm, bs, ta = cfg.bm, cfg.bs, 1.0 / (2 * np.pi * cfg.f_act)
    A = np.array([[0, 1, 0, 0, 0],
                  [-km / me, -bm / me, km / me, bm / me, 1 / me],
                  [0, 0, 0, 1, 0],
                  [km / mb, bm / mb, -(km + ks) / mb, -(bm + bs) / mb, -1 / mb],
                  [0, 0, 0, 0, -1 / ta]])
    B = np.array([[0, 0], [0, 1 / me], [0, 0], [0, 0], [1 / ta, 0]])
    C = np.array([km, bm, -km, -bm, -1.0])
    return A, B, C


def discrete(cfg, m_scale=1.0, k_scale=1.0):
    """Exact zero-order-hold discretisation at cfg.fs."""
    A, B, C = continuous(cfg, m_scale, k_scale)
    Ad, Bd, *_ = cont2discrete((A, B, C[None], np.zeros((1, 2))), 1.0 / cfg.fs, "zoh")
    return Ad, Bd, C


def secondary_path(cfg, f, m_scale=1.0, k_scale=1.0):
    """Discrete response u -> F_T at frequencies f [Hz], including one sample of latency."""
    Ad, Bd, C = discrete(cfg, m_scale, k_scale)
    z = np.exp(2j * np.pi * np.atleast_1d(f) / cfg.fs)
    I = np.eye(5)
    return np.array([C @ np.linalg.solve(zi * I - Ad, Bd[:, 0]) / zi for zi in z])


def passive_transmissibility(cfg, f, m_scale=1.0, k_scale=1.0):
    """Analytical F -> F_T of the passive two-mass model (continuous time)."""
    me, mb = cfg.me * m_scale, cfg.mb * m_scale
    km, ks = cfg.km * k_scale, cfg.ks * k_scale
    s = 2j * np.pi * np.atleast_1d(f)
    zm, zs = km + cfg.bm * s, ks + cfg.bs * s
    # me s^2 x1 = F - zm (x1-x2);  mb s^2 x2 = zm (x1-x2) - zs x2
    x2_over_x1 = zm / (mb * s**2 + zm + zs)
    x1 = 1.0 / (me * s**2 + zm * (1 - x2_over_x1))
    return zm * x1 * (1 - x2_over_x1)


def undamped_modes(cfg):
    """Closed-form natural frequencies [Hz] of the undamped two-mass system."""
    a = cfg.km / cfg.me + (cfg.km + cfg.ks) / cfg.mb
    b = cfg.km * cfg.ks / (cfg.me * cfg.mb)
    w2 = (a + np.array([-1, 1]) * np.sqrt(a * a - 4 * b)) / 2
    return np.sqrt(w2) / (2 * np.pi)


def force_path(cfg, f, m_scale=1.0, k_scale=1.0):
    """Discrete response F -> F_T at frequencies f [Hz] (passive path, zero-order hold on F)."""
    Ad, Bd, C = discrete(cfg, m_scale, k_scale)
    z = np.exp(2j * np.pi * np.atleast_1d(f) / cfg.fs)
    return np.array([C @ np.linalg.solve(zi * np.eye(5) - Ad, Bd[:, 1]) for zi in z])
