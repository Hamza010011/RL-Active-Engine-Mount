"""Paired contrasts from update_rate.npz: (i) 20 ms minus 0.5 ms update, steady-state residual; (ii) penalty with
combustion variability minus penalty without (same profile draws apart from the jitter)."""
from _common import *
z = np.load(os.path.join(OUT, "update_rate.npz"))
rng = np.random.default_rng(5)
def ci(x):
    x = x[np.isfinite(x)]; b = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(20000)])
    return f"{x.mean():+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]"
k20, k05 = "IMC every 20 ms, tau_c 29 ms", "IMC every 0.5 ms, tau_c 29 ms"
on, off = f"cov{CFG.cov}", "cov0.0"
l = [f"(i) steady residual, update every 20 ms minus every 0.5 ms, variability on: {ci((z[f'{on}|{k20}|steady_db'] - z[f'{on}|{k05}|steady_db'])[0])}",
     f"(i) same, variability off: {ci((z[f'{off}|{k20}|steady_db'] - z[f'{off}|{k05}|steady_db'])[0])}",
     f"(ii) steady penalty vs FxLMS with variability minus without, 20 ms update: "
     f"{ci(((z[f'{on}|{k20}|steady_db'] - z[f'{on}|fixed|steady_db']) - (z[f'{off}|{k20}|steady_db'] - z[f'{off}|fixed|steady_db']))[0])}"]
txt = "\n".join(l) + "\n"; open(os.path.join(OUT, "update_rate_contrasts.md"), "w").write(txt); print(txt)
