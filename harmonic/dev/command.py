"""EXPLORATORY: effect of giving PPO the switch command (mode change + timer reset), forcing/noise/window unchanged."""
import json, os, sys
import numpy as np
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "attribution.py")).read().split("CASES =")[0])
def withhold(prof):
    q = dict(prof); q["cmd"] = np.repeat(prof["cmd"][:1], prof["cmd"].shape[0], 0); q["since"] = np.full_like(prof["since"], 9.0)
    return q
rng = np.random.default_rng(1)
def boot(d, nb=20000):
    S, K = d.shape; si, pi = rng.integers(0, S, (nb, S)), rng.integers(0, K, (nb, K))
    m = d[si[:, :, None], pi[:, None, :]].mean((1, 2)); return [round(float(d.mean()), 3), round(float(np.percentile(m, 2.5)), 2), round(float(np.percentile(m, 97.5)), 2)]
out, per = {}, {}
tau = orig["meta"]["tau"]
OUTD = os.path.join(ROOT, "results_ext", "dev"); os.makedirs(OUTD, exist_ok=True)
for name, hold in (("both amplitudes switch", ()), ("both amplitudes fixed", (1, 2))):
    prof = variant(hold)
    with_c, without = run(prof, Policies(P), len(P)), run(withhold(prof), Policies(P), len(P))
    d = with_c["switch_db"] - without["switch_db"]
    per[f"{name}|with_command|switch_db"], per[f"{name}|without_command|switch_db"] = with_c["switch_db"], without["switch_db"]
    out[name] = {t: boot(d[:, tau == v]) for t, v in (("20 ms", 0.02), ("200 ms", 0.2))}
    print(name, "| PPO with command minus without:", out[name], "| profiles per column:", int((tau == 0.02).sum()), flush=True)
json.dump(out, open(os.path.join(OUTD, "command.json"), "w"), indent=1)
np.savez(os.path.join(OUTD, "command_per_profile.npz"), tau=tau, **per)
