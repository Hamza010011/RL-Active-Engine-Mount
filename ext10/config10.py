"""Extension D constants (ext10/PLAN_DELAYCHANGE.md): hidden delay changes within an episode.

FR-switch (arm tag "FRS") is Plan 6's FR with one hidden delay change per training episode. Everything else is Plan 6's
FR configuration, imported unchanged from ext6/config6.py."""
import hashlib, os
from ext6.config6 import SEEDS, ENV_SEED_OFFSET, STEPS, HP, TAU_E, R6, MANIFEST as MANIFEST6, AMP_DB, MARGIN   # noqa: F401
from ext6.config6 import policy_path as p6_policy_path, record_path as p6_record_path                    # noqa: F401

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R10 = os.path.join(ROOT, "results_ext10")
PLAN = os.path.join(ROOT, "ext10", "PLAN_DELAYCHANGE.md")
DESIGN = os.path.join(R10, "DESIGN.json")             # plan, code and development results, written before training
MANIFEST = os.path.join(R10, "MANIFEST.json")         # all 20 policies and the evaluation code, written before evaluation

# ---- training schedule (Section 2 of the plan)
DELAYS = (0, 1, 2, 3, 4)          # extra actuator delay [samples at 2 kHz] = 0, 0.5, 1, 1.5, 2 ms
D_MAX = 4                         # buffer capacity: the largest possible extra delay, for every environment
K_CHANGE = (150, 250)             # change before episode block k, inclusive: 3.00-5.00 s after episode start
STREAM_INITIAL = 5005             # ext5.env.ExtVecEnv's stream for the initial delay (kept unchanged)
STREAM_FINAL, STREAM_TIME = 5006, 5007   # new, separate streams: SeedSequence([env seed, tag])

# ---- evaluation (Sections 4-5)
D_LO, D_HI = 0, 4                 # 0 ms and 2 ms
CONDITIONS = {"const0": (0, 0), "const2": (4, 4), "up": (0, 4), "down": (4, 0)}   # (initial, final) extra delay
POST, POST_LONG, PRE = 25, 50, 25  # blocks: 0.5 s and 1 s after the change; 0.5 s before it
CURVE = (-25, 100)                 # time-aligned curves: 0.5 s before to 2 s after the change
N_PROFILES = 64
BANK = dict(interp=912401, noise=912404, change=912405)    # audited against the whole project before generation
SCRATCH = dict(interp=992401, noise=992404, change=992405) # development only, never reported
DEV_TRAIN_SEED = 992402                                    # development training seed (code checks only)
NBOOT, BOOT_SEED, ALPHA = 100_000, 91241, 0.05             # two-sided 95 %: one-sided 0.025 per test (2 tests)

ARMS = ("FR", "FRS")
LABEL = {"FR": "FR (constant delay per episode)", "FRS": "FR-switch (one hidden change per episode)"}

fsha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()


def policy_path(arm, seed, base=None):
    if arm == "FR":
        return p6_policy_path("FR", seed)
    return os.path.join(base or os.path.join(R10, "train"), "policies", f"FRS_{seed}_final.npz")


def record_path(arm, seed, base=None):
    if arm == "FR":
        return p6_record_path("FR", seed)
    return os.path.join(base or os.path.join(R10, "train"), f"FRS_{seed}.json")


CODE = [os.path.join(ROOT, p) for p in (
    "ext10/config10.py", "ext10/env10.py", "ext10/train10.py", "ext10/evaluate10.py", "ext10/analyze10.py",
    "ext10/freeze10.py", "ext5/env.py", "ext5/stats.py", "harmonic/direct.py", "harmonic/policy.py", "harmonic/ppo.py",
    "ext6/config6.py", "mount/profiles.py", "mount/config.py", "scripts/common.py")]
