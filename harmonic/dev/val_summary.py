"""Validation cost with the paper's summary, 10 log10(mean J_A / mean J_B), and its paired bootstrap (100k; profiles
resampled jointly, seeds independently), next to the mean of per-profile dB ratios. Writes per-profile costs."""
from _common import *
from mount.opt import boot_ratio_db
prof = val_set()
J = {"FxLMS fixed": run_fxlms(prof, VAL_SEED, "fixed")["J"], "ETS (FxLMS supervision)": run_fxlms(prof, VAL_SEED, "ets")["J"],
     "PPO (FxLMS supervision)": run_fxlms(prof, VAL_SEED, "ppo")["J"]}
for n, mk in DIRECT.items():
    J[n] = run_direct(prof, VAL_SEED, mk())["J"]
np.savez(os.path.join(OUT, "val_costs.npz"), **{k.replace(" ", "_"): v for k, v in J.items()})
rows = ["| A | B | paper: 10log10(mean A / mean B) [95% CI] | mean of per-profile dB ratios |", "|---|---|---|---|"]
pairs = [(a, "FxLMS fixed") for a in J if a != "FxLMS fixed"] + [("IMC+memory", "PPO (FxLMS supervision)"),
         ("IMC+memory", "ETS (FxLMS supervision)"), ("IMC+memory", "IMC")]
for a, b in pairs:
    r = boot_ratio_db(J[a], J[b])
    per = np.mean(10 * np.log10(J[a] / J[b].mean(0, keepdims=True))) if J[b].shape[0] == 1 else np.mean(10 * np.log10(J[a].mean(0, keepdims=True) / J[b]))
    rows.append(f"| {a} | {b} | {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}] | {per:+.2f} |")
txt = f"Validation set ({prof['K']} profiles), seed {VAL_SEED}\n\n" + "\n".join(rows) + "\n"
open(os.path.join(OUT, "val_summary.md"), "w").write(txt); print(txt)
