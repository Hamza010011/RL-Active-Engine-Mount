"""Constants of extension L (ext8/PLAN_CURVES.md). Earlier settings are imported, never redefined."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from ext6.config6 import SEEDS, ENV_SEED_OFFSET, STEPS, TAU_E, BANK, AMP_DB, R6, HP as HP_PPO   # noqa: E402,F401
from ext6.config6 import policy_path as p6_policy                                                 # noqa: E402,F401
from ext7.config7 import R7, HP_FIXED, fsha, code_hash, rel                                       # noqa: E402,F401
from ext7.config7 import final_policy as p7_policy                                                # noqa: E402,F401

ARMS8 = {"FR": dict(algo="ppo", delay="rand"), "RER": dict(algo="reinforce", delay="rand")}
ORDER8 = ("FR", "RER")
LR_RER = 3e-4                                         # Extension R selection (results_ext7/selected_lr.json)
BATCH = 16 * 375                                      # interactions per complete batch
TARGETS = (100_000, 250_000, 500_000, 1_000_000, 2_000_000, 3_000_000)
CKPTS = tuple(-(-t // BATCH) * BATCH for t in TARGETS)  # first complete batch boundary at or after each target
MAIN = (504_000, 1_002_000, 2_004_000, 3_000_000)
DELAYS8 = (0, 4, 6)                                   # 0, 2 ms (main) and 3 ms (stress) [samples at 2 kHz]
HALVE_DB = -6.0                                       # "halves the RMS force": per-seed power ratio <= -6 dB
BOOT_SEED8, NBOOT8 = 81051, 20_000

R8 = os.path.join(ROOT, "results_ext8")
PLAN8 = os.path.join(ROOT, "ext8", "PLAN_CURVES.md")
DESIGN8 = os.path.join(R8, "DESIGN.json")
MANIFEST8 = os.path.join(R8, "MANIFEST.json")
RERUN_CODE = ["ext8/config8.py", "ext8/rerun8.py", "ext8/freeze8.py", "harmonic/ppo.py", "ext7/reinforce.py",
              "ext7/config7.py", "ext7/train7.py", "mount/rl.py", "ext5/env.py", "harmonic/direct.py",
              "harmonic/policy.py", "scripts/common.py", "ext6/config6.py"]
EVAL_CODE = ["ext8/evaluate8.py", "ext8/analyze8.py", "ext7/evaluate7.py", "ext6/evaluate.py", "ext5/stats.py"]


def ckpt_path(arm, seed, n):
    return os.path.join(R8, "checkpoints", f"{arm}_{seed}_{n}.npz")


def record_path(arm, seed):
    return os.path.join(R8, "runs", f"{arm}_{seed}.json")


def stored_final(arm, seed):
    return p6_policy(arm, seed) if arm == "FR" else p7_policy(arm, seed)
