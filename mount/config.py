"""All benchmark parameters in one place. SI units unless noted."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Cfg:
    # --- plant: two-mass model and parameters of Si et al. (2022), Table 2 ---
    me: float = 50.0      # quarter-engine mass [kg]
    mb: float = 300.0     # quarter sprung-body mass [kg]
    km: float = 180e3     # mount stiffness [N/m]
    bm: float = 600.0     # mount damping [N s/m]; Si et al. give 50 (see README, deviation D1)
    ks: float = 16e3      # suspension stiffness [N/m]
    bs: float = 1000.0    # suspension damping [N s/m]
    # --- assumptions of this benchmark (not from Si et al.) ---
    f_act: float = 150.0  # actuator + amplifier first-order bandwidth [Hz]
    u_max: float = 500.0  # actuator force limit [N]
    kappa: float = 5.4e-3  # m_rec * r * lambda: 2nd-order inertia force = kappa*w^2 [N s^2]
    sens_std: float = 2.0  # force-sensor white noise, RMS [N]
    cov: float = 0.05     # cycle-to-cycle combustion amplitude variability (CoV)
    # --- timing ---
    fs: int = 2000        # FxLMS sample rate [Hz]
    ns: int = 40          # samples per RL decision (20 ms)
    t_ep: float = 6.0     # profile span [0, t_ep] s; scoring starts at pre0 blocks (0.5 s)
    t_warm: float = 1.5   # unscored warm-up before t = 0 at the profile's initial speed and mode [s]
    # --- step size (normalised: adaptation time constant = 1/(mu*fs) s) ---
    mu_min: float = 1e-4
    mu_max: float = 3e-2  # spans the nominal stability limit (7.3e-3 at 1000 rpm .. 3.6e-2 at 3400 rpm)
    mu_pre: float = 2e-3  # step size during warm-up and pre-roll (same for every controller)
    pre0: int = 25        # unscored blocks after t = 0 (0.5 s); episodes start from ZERO weights at -t_warm
    # --- reward / cost ---
    lam: float = 1e-3     # weight on normalised actuator power
    c_wd: float = 1.0     # penalty per watchdog reset
    cost_clip: float = 2.0  # block cost saturates at twice the passive power
    obs_beta: float = 0.3  # one-pole smoothing of order-amplitude estimates (per 20 ms block)

    @property
    def n_warm(self):  # warm-up samples before t = 0
        return int(round(self.t_warm * self.fs))

    @property
    def pre(self):  # unscored blocks at the start of the arrays (warm-up + pre-roll)
        return self.pre0 + self.n_warm // self.ns

    @property
    def nb(self):  # blocks in the arrays, including warm-up and pre-roll
        return (int(round(self.t_ep * self.fs)) + self.n_warm) // self.ns

    def t_block(self, k):
        """Profile time [s] at the start of block k (the decision instant)."""
        return (k * self.ns - self.n_warm) / self.fs

    @property
    def T(self):
        return self.nb * self.ns
