"""Stability of the IMC law  C <- (1 - alpha) C + alpha C*,  C* = -S_hat* D_c / (|S_hat|^2 + lam_e).
(1) Exact model (S = S_hat, no extra delay): D_c does not depend on the commands, so the law is a first-order filter of
an exogenous signal with eigenvalue 1 - alpha: stable iff 0 < alpha < 2. Checked numerically on noise-free steady
profiles. (2) Model error: d_hat = d + (S - S_hat) u, so the loop closes. Quasi-static (settled harmonic, estimator
lag ignored) eigenvalue mu = 1 - alpha + alpha kappa - alpha kappa S/S_hat with kappa = |S_hat|^2/(|S_hat|^2 + lam_e);
for a pure extra delay S/S_hat = exp(-i omega delay). The estimator lag and the interpolation reduce the margin
further, so each delay is checked by simulation on the validation set (IMC, IMC + memory, FxLMS with the same delay)."""
import dataclasses
from _common import *
from harmonic.direct import DelaySim, nominal_paths
lines = ["(1) exact model, noise-free steady profiles (1000-3000 rpm, both modes): residual over the last 1 s [dB re passive]", ""]
Q = dataclasses.replace(CFG, sens_std=0.0, cov=0.0)
rp = [1000.0, 1500.0, 2000.0, 2500.0, 3000.0] * 2
prof = make_profiles(Q, 10, "train", 90031, steady=dict(rpm0=rp, m0=[0] * 5 + [1] * 5))
AL = (0.5, 1.0, 1.5, 1.9, 2.1, 2.5)
s = DirectSim(Q, prof, rep=len(AL), tau_e=TAU_E)
o = rollout_direct(s, IMC(np.repeat(np.array(AL), 10)[:, None], Q.lam), warm=IMC(np.repeat(np.array(AL), 10)[:, None], Q.lam))
late = 10 * np.log10(o["Pe"][-50:].sum(0) / s.Pd[-50:, s.idx].sum(0)).reshape(len(AL), -1)
for a, r in zip(AL, late):
    lines.append(f"   alpha {a:.1f}: worst profile {r.max():+7.1f} dB, projections {o['wd'].reshape(-1, len(AL), 10)[:, AL.index(a)].sum():.0f}")
lines += ["", "(2) extra actuator delay on the plant, validation set (48 profiles); every controller keeps its nominal model", "",
          "| delay [ms] | quasi-static max abs(mu), IMC alpha 0.5 / memory alpha %.2f | steady residual [dB] FxLMS / IMC / IMC+memory | validation J [dB] FxLMS / IMC / IMC+memory | projection blocks IMC / memory | FxLMS watchdog resets |" % FM["alpha"],
          "|---|---|---|---|---|---|"]
val = val_set()
f1 = val["rpm"] / 60.0
S, _ = nominal_paths(CFG, f1)
w = 2 * np.pi * np.stack([f1, 2 * f1], -1)
kap = np.abs(S) ** 2 / (np.abs(S) ** 2 + CFG.lam)
store = {}
for dl in (0, 1, 2, 4, 8):
    mu = lambda a: np.abs(1 - a + a * kap - a * kap * np.exp(-1j * w * dl / CFG.fs)).max()
    sf = DelaySim(CFG, val, delay=dl, noise_seed=VAL_SEED); mf = metrics(sf, rollout(sf, Fixed(MU_J)))
    r = {}
    for n in ("IMC", "IMC+memory"):
        sd = DirectSim(CFG, val, noise_seed=VAL_SEED, tau_e=TAU_E, delay=dl)
        r[n] = metrics(sd, rollout_direct(sd, DIRECT[n](), warm=WARM))
    db = lambda x: 10 * np.log10(np.mean(x))
    lines.append(f"| {dl / CFG.fs * 1000:.1f} | {mu(0.5):.2f} / {mu(FM['alpha']):.2f} | {np.nanmean(mf['steady_db']):.2f} / {np.nanmean(r['IMC']['steady_db']):.2f} / {np.nanmean(r['IMC+memory']['steady_db']):.2f}"
                 f" | {db(mf['J']):.2f} / {db(r['IMC']['J']):.2f} / {db(r['IMC+memory']['J']):.2f} | {r['IMC']['wd'].sum():.0f} / {r['IMC+memory']['wd'].sum():.0f} | {mf['wd'].sum():.0f} |")
    for n, m in (("fxlms", mf), ("imc", r["IMC"]), ("mem", r["IMC+memory"])):
        store[f"delay{dl}|{n}|J"], store[f"delay{dl}|{n}|steady_db"] = m["J"], m["steady_db"]
    print(lines[-1], flush=True)
np.savez(os.path.join(OUT, "stability.npz"), late_exact=late, alphas=np.array(AL), **store)
txt = "\n".join(lines) + "\n"; open(os.path.join(OUT, "stability.md"), "w").write(txt); print(txt)
