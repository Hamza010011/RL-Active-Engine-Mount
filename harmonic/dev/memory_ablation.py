"""(1) Latched vs current phase in the memory term, same boost, rise time and lag (fit_memory.json).
(2) Signed order-1 tracking after the switch on the old severity bank: rho = S C_1 / (-D_1,true(t)), where
D_1,true = T(omega) A_1(t) e^{i phi_1} is the quasi-static transmitted order-1 disturbance (combustion jitter ignored).
Re(rho) = 1: exact amplitude; > 1: overshoot; Im(rho): phase error. Writes per-profile metrics, traces and a figure."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from _common import *
from harmonic.direct import nominal_paths
sev, val = test_sets()["sev"], val_set()
tau = sev["meta"]["tau"]
CTRL = {"IMC": DIRECT["IMC"], "IMC+memory (latched phase)": DIRECT["IMC+memory"],
        "IMC+memory (current phase)": lambda: IMCMemory(FM["alpha"], CFG.lam, FM["p"], phase="current")}
fx_sev, fx_val = run_fxlms(sev, TEST_SEED, "fixed"), run_fxlms(val, VAL_SEED, "fixed")
from mount.opt import boot_ratio_db
lines, store = [], {}
lines.append("| Controller | post-switch dB after 20 / 50 / 100 / 200 ms ramps (old severity bank) | validation J vs FxLMS fixed (paper formula) |")
lines.append("|---|---|---|")
for n, mk in CTRL.items():
    ms, mv = run_direct(sev, TEST_SEED, mk()), run_direct(val, VAL_SEED, mk())
    store[n.replace(" ", "_") + "|sev_switch_db"], store[n.replace(" ", "_") + "|val_J"] = ms["switch_db"], mv["J"]
    r = boot_ratio_db(mv["J"], fx_val["J"])
    lines.append(f"| {n} | " + " / ".join(f"{ms['switch_db'][0, tau == t].mean():.2f}" for t in sorted(set(tau)))
                 + f" | {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}] |")
lines.append("| FxLMS fixed | " + " / ".join(f"{fx_sev['switch_db'][0, tau == t].mean():.2f}" for t in sorted(set(tau))) + " | 0 |")
# paired: latched minus current phase, post-switch, per ramp
d = store["IMC+memory_(latched_phase)|sev_switch_db"][0] - store["IMC+memory_(current_phase)|sev_switch_db"][0]
rng = np.random.default_rng(3)
def ci(x):
    b = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(20000)]); return x.mean(), *np.percentile(b, [2.5, 97.5])
lines.append("")
lines.append("Paired latched minus current phase, post-switch residual (dB, 95% CI over profiles): "
             + "; ".join(f"{int(t*1000)} ms {ci(d[tau == t])[0]:+.2f} [{ci(d[tau == t])[1]:+.2f}, {ci(d[tau == t])[2]:+.2f}]" for t in sorted(set(tau))))
# (2) tracking traces
f0 = sev["meta"]["rpm0"] / 60.0
S1, T1 = (a[:, 0] for a in nominal_paths(CFG, f0))
phi1 = np.angle(sev["Fc0"][0])
tb = CFG.t_block(np.arange(CFG.nb))
t_sw, a12 = sev["meta"]["t_sw"][0], sev["meta"]["a1_2"]
fig, ax = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
for n, mk in CTRL.items():
    sim = DirectSim(CFG, sev, noise_seed=TEST_SEED, tau_e=TAU_E)
    ctrl, m = mk(), sim.reset(WARM)
    C1 = []
    for k in range(CFG.nb - CFG.pre):
        m, *_ = sim.step_ctrl(ctrl, m); C1.append(sim.C[:, 0].copy())
    C1 = np.array(C1)                                                        # (blocks, K): applied at block end
    tend = CFG.t_block(np.arange(CFG.pre + 1, CFG.pre + 1 + len(C1)))[:, None]   # time at which C1 is reached
    mm = np.clip((tend - t_sw[None]) / tau[None], 0, 1)
    A1 = 10.0 + mm * (a12[None] - 10.0)
    rho = S1[None] * C1 / (-(T1[None] * A1 * np.exp(1j * phi1[None])))
    store[n.replace(" ", "_") + "|rho"] = rho
    for j, t in enumerate((0.02, 0.2)):
        rel = tend[:, 0][:, None] - t_sw[None]
        sel = tau == t
        tt = rel[:, sel][:, 0]
        win = (tt > -0.1) & (tt < 0.6)
        ax[0, j].plot(tt[win] * 1000, rho[win][:, sel].real.mean(1), label=n)
        ax[1, j].plot(tt[win] * 1000, np.degrees(np.angle(rho[win][:, sel])).mean(1), label=n)
        ax[0, j].set_title(f"{int(t*1000)} ms ramps"); ax[1, j].set_xlabel("time after switch command [ms]")
ax[0, 0].set_ylabel("signed order-1 amplitude ratio Re(rho)\n(1 = exact, >1 overshoot)"); ax[1, 0].set_ylabel("phase error [deg]")
for a in ax.ravel():
    a.grid(alpha=.3); a.axvline(0, color="k", lw=.6)
for a in ax[0]:
    a.axhline(1, color="k", lw=.6, ls="--")
ax[0, 1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_tracking.png"), dpi=130)
np.savez(os.path.join(OUT, "memory_ablation.npz"), **store, tau=tau)
txt = "\n".join(lines) + "\n"; open(os.path.join(OUT, "memory_ablation.md"), "w").write(txt); print(txt)
