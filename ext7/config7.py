"""Constants of extension R (ext7/PLAN_REINFORCE.md). Plan 6 settings are imported, never redefined."""
import glob, hashlib, json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from ext6.config6 import SEEDS, ENV_SEED_OFFSET, STEPS, TAU_E, BANK, EVAL_DELAYS, D2, AMP_DB, R6   # noqa: E402,F401

ARMS7 = {"RE0": dict(delay="nominal", lags="none", ppo="F0"), "RER": dict(delay="rand", lags="none", ppo="FR")}
ORDER7 = ("RE0", "RER")
HP_FIXED = dict(gamma=0.99, std0=0.02, v_epochs=10, v_batch=512, hidden=64)
LR_GRID = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)
LR_EDGE = {"low": 3e-5, "high": 1e-1}                   # one extension beyond the winning end of the grid, at most
TUNE_BASE = {"RE0": 7000, "RER": 7020}                   # learning rate number i -> seeds base + 2i + 1, base + 2i + 2
TUNE_STEPS, TUNE_EVAL_EVERY = 1_000_000, 100_000
BOOT_SEED7, NBOOT7 = 71051, 20_000

R7 = os.path.join(ROOT, "results_ext7")
PLAN7 = os.path.join(ROOT, "ext7", "PLAN_REINFORCE.md")
DESIGN7 = os.path.join(R7, "DESIGN.json")
EDGE7 = os.path.join(R7, "edge_extension.json")
SELECTED7 = os.path.join(R7, "selected_lr.json")
MANIFEST7 = os.path.join(R7, "MANIFEST_FINAL.json")
TRAIN_CODE = ["ext7/config7.py", "ext7/reinforce.py", "ext7/train7.py", "ext7/select7.py", "ext7/freeze7.py",
              "harmonic/ppo.py", "mount/rl.py", "ext5/env.py", "harmonic/direct.py", "harmonic/policy.py",
              "scripts/common.py", "ext6/config6.py"]
EVAL_CODE = ["ext7/evaluate7.py", "ext7/analyze7.py", "ext6/evaluate.py", "ext5/stats.py"]


def fsha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def code_hash(files):
    return hashlib.sha256("".join(fsha(os.path.join(ROOT, f)) for f in files).encode()).hexdigest()


def tune_seeds(arm, i):
    """Seeds of learning rate number i (0-5 grid, 6 = edge extension)."""
    b = TUNE_BASE[arm]
    return b + 2 * i + 1, b + 2 * i + 2


def tune_jobs():
    """(arm, lr, seed) of every tuning run: the grid, plus the edge extension once select7.py has asked for it."""
    jobs = [(arm, lr, s) for arm in ORDER7 for i, lr in enumerate(LR_GRID) for s in tune_seeds(arm, i)]
    if os.path.exists(EDGE7):
        for arm, lr in json.load(open(EDGE7)).items():
            jobs += [(arm, float(lr), s) for s in tune_seeds(arm, 6)]
    return jobs


def tune_path(arm, lr, seed, base=None):
    return os.path.join(base or os.path.join(R7, "tune"), arm, f"lr{lr:g}_s{seed}.json")


def final_path(arm, seed, base=None):
    return os.path.join(base or os.path.join(R7, "train"), f"{arm}_{seed}.json")


def final_policy(arm, seed, base=None):
    return os.path.join(base or os.path.join(R7, "train"), "policies", f"{arm}_{seed}_final.npz")


def rel(path):
    return os.path.relpath(path, ROOT).replace(os.sep, "/")
