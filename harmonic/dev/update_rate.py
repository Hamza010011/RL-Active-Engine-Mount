"""Is the steady-state penalty of the block-rate law due to the update rate, and is it combustion variability?
Same IMC law updated every 20 ms (nu = 40) or every 0.5 ms (nu = 1); the estimator time constant is fixed in seconds
(40 ms). Per-update smoothing alpha_nu = 1 - exp(-dt_nu / tau_c): (a) the same tau_c as alpha = 0.5 at 20 ms, (b) tau_c
retuned on training profiles for nu = 1. Repeated with combustion variability disabled (cov = 0, same seeds).
Outcome: steady-state residual vs best fixed-step FxLMS on validation (paired dB, 95% CI over profiles)."""
import dataclasses
from _common import *
import _common
TAU_C0 = -0.02 / np.log(0.5)                                   # alpha = 0.5 per 20 ms block
a_of = lambda tau_c, nu: 1.0 - np.exp(-nu / CFG.fs / tau_c)
rng = np.random.default_rng(4)
def ci(x):
    x = x[np.isfinite(x)]; b = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(20000)])
    return f"{x.mean():+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]"
def direct(cfg, prof, seed, nu, alpha):
    s = DirectSim(cfg, prof, noise_seed=seed, tau_e=TAU_E, nu=nu)
    return {k: v.reshape(-1, prof["K"]) for k, v in metrics(s, rollout_direct(s, IMC(alpha, cfg.lam), warm=WARM)).items()}
# (b) retune tau_c for nu = 1 on training profiles (J)
tr = make_profiles(CFG, 32, "train", 90021)
grid = TAU_C0 * np.array([0.25, 0.5, 1.0, 2.0, 4.0])
Jg = [direct(CFG, tr, 779, 1, a_of(tc, 1))["J"].mean() for tc in grid]
tc1 = grid[int(np.argmin(Jg))]
print("nu=1 retune on training: " + ", ".join(f"tau_c={tc*1000:.0f}ms J={10*np.log10(j):.2f}dB" for tc, j in zip(grid, Jg)), flush=True)
lines = ["| combustion variability | controller | steady-state residual vs FxLMS fixed, paired dB [95% CI] | validation J vs FxLMS (paper formula) |", "|---|---|---|---|"]
from mount.opt import boot_ratio_db
store = {}
for cov in (CFG.cov, 0.0):
    cfg = dataclasses.replace(CFG, cov=cov)
    prof = make_profiles(cfg, 48, "val", VAL_SEED)
    s = Sim(cfg, prof, noise_seed=VAL_SEED); fx = {k: v.reshape(1, -1) for k, v in metrics(s, rollout(s, Fixed(MU_J))).items()}
    runs = {"IMC every 20 ms, tau_c 29 ms": (40, a_of(TAU_C0, 40)), "IMC every 0.5 ms, tau_c 29 ms": (1, a_of(TAU_C0, 1)),
            f"IMC every 0.5 ms, tau_c {tc1*1000:.0f} ms (retuned)": (1, a_of(tc1, 1))}
    for n, (nu, al) in runs.items():
        m = direct(cfg, prof, VAL_SEED, nu, al)
        r = boot_ratio_db(m["J"], fx["J"])
        lines.append(f"| {'on (5%)' if cov else 'off'} | {n} | {ci((m['steady_db'] - fx['steady_db'])[0])} | {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}] |")
        store[f"cov{cov}|{n}|steady_db"], store[f"cov{cov}|{n}|J"] = m["steady_db"], m["J"]
        print(lines[-1], flush=True)
    store[f"cov{cov}|fixed|steady_db"], store[f"cov{cov}|fixed|J"] = fx["steady_db"], fx["J"]
np.savez(os.path.join(OUT, "update_rate.npz"), **store)
txt = "\n".join(lines) + "\n"; open(os.path.join(OUT, "update_rate.md"), "w").write(txt)
