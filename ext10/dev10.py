"""Extension D development checks against stored results (before freezing; already-used Plan 6 bank, never reported as
results). Writes results_ext10/dev_checks.json.
- A: the scheduled-change rollout with buffer capacity 4 reproduces Plan 6's stored FR evaluation exactly at constant
  0 ms and 2 ms (every scored block's power and cost enter the stored per-episode P and J).
- B: with the change at Plan 6's delay-step block (scored block 137 = episode block 237) for every profile, it
  reproduces Plan 6's stored exploratory 0 -> 2 ms and 2 -> 0 ms step arrays exactly.
- C: the FR-switch training schedule puts each delay at each block with probability 1/5 (from 48,000 drawn schedules).
  python3 ext10/dev10.py"""
import json, os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import CFG, N_TEST, make_profiles                     # noqa: E402
from harmonic.ppo import PolicyN                                   # noqa: E402
from ext6.config6 import BANK as BANK6, K_SW, WINDOWS, D2          # noqa: E402
from ext10.config10 import SEEDS, TAU_E, R6, R10, policy_path     # noqa: E402
from ext10.evaluate10 import run_condition                        # noqa: E402
from ext10.env10 import SwitchVecEnv                               # noqa: E402

t0 = time.time()
S = np.load(os.path.join(R6, "eval", "eval_interp.npz"))
prof = make_profiles(CFG, N_TEST, "test_interp", BANK6["interp"])
K, noise = prof["K"], BANK6["noise"]
pols = [PolicyN.load(policy_path("FR", s)) for s in SEEDS]
n = len(pols)
res = {}

# A: constant delays
okA, nA = 0, 0
for d in (0, D2):
    _, out = run_condition(prof, noise, np.full(K, 200), pols, d, d)
    for q, mine in (("P", out["Pe"].mean(0)), ("J", out["cost"].mean(0))):
        nA += 1
        okA += np.array_equal(mine.reshape(n, K), S[f"interp|d{d}|FR|{q}"])
res["A_constant_delay_reproduction"] = f"{okA}/{nA} stored arrays identical"

# B: the delay step at scored block K_SW
okB, nB = 0, 0
kc = np.full(K, CFG.pre + K_SW)
for d0, d1 in ((0, D2), (D2, 0)):
    _, out = run_condition(prof, noise, kc, pols, d0, d1)
    for q, X in (("J", out["cost"]), ("P", out["Pe"])):
        mine = {"before": X[K_SW - 25:K_SW].mean(0)}
        mine.update({f"w{w}": X[K_SW:K_SW + w].mean(0) for w in WINDOWS})
        for tag, v in mine.items():
            nB += 1
            okB += np.array_equal(v.reshape(n, K), S[f"step|FR|{d0}to{d1}|step|{q}|{tag}"])
res["B_delay_step_reproduction"] = f"{okB}/{nB} stored arrays identical"

# C: delay occupancy of the training schedule at every block
env = SwitchVecEnv(CFG, B=16, seed=0, tau_e=TAU_E, switch=True)
occ = np.zeros((5, CFG.nb))
k = np.arange(CFG.nb)
for _ in range(3000):
    d0, d1, kc_ = env.draw()
    after = k[None, :] >= kc_[:, None]
    for v in range(5):
        occ[v] += ((d0[:, None] == v) & ~after).sum(0) + ((d1[:, None] == v) & after).sum(0)
frac = occ / occ.sum(0)
res["C_occupancy_max_abs_deviation_from_0.2"] = float(np.abs(frac - 0.2).max())
res["C_occupancy_max_abs_deviation_blocks_150_250"] = float(np.abs(frac[:, 150:251] - 0.2).max())
res["minutes"] = (time.time() - t0) / 60
assert okA == nA and okB == nB, res
json.dump(res, open(os.path.join(R10, "dev_checks.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
