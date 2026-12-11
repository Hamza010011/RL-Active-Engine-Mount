"""Plan 6 constants (ANALYSIS_PLAN_6.md, sections 2-6). Every arm shares these settings; nothing is tuned."""
import glob, hashlib, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ARMS = {"F0": dict(delay="nominal", lags="none"), "FR": dict(delay="rand", lags="none"),
        "H0": dict(delay="nominal", lags="dense12"), "HR": dict(delay="rand", lags="dense12")}
ORDER = ("F0", "FR", "H0", "HR")
SEEDS = tuple(range(6100, 6110))           # ten new training seeds per arm, all retained
ENV_SEED_OFFSET = 3000                     # environment seed = 3000 + training seed (existing convention)
STEPS = 3_000_000                          # 500 rollouts of 16 x 375 decisions
HP = dict(lr=1e-3, std0=0.02)              # harmonic.ppo.PPON defaults otherwise: gamma 0.99, GAE 0.95, clip 0.2,
                                           # 10 epochs, minibatch 512 (11 per epoch), hidden 64-64 tanh, Adam, clip 0.5
TAU_E = 0.04                               # EWLS estimator time constant [s]

BANK = dict(interp=910601, extrap=910602, sev=910603, noise=910604)   # reserved evaluation bank
SCRATCH = dict(interp=990601, extrap=990602, sev=990603, noise=990601) # development only, never reported
DEV_TRAIN_SEED = 990602                    # development-only training seed (code checks)
EVAL_DELAYS = (0, 1, 2, 3, 4, 5, 6, 8)     # extra delay [samples at 2 kHz]: 0-2 ms in training support; 2.5, 3, 4 ms outside
D2 = 4                                     # 2 ms
K_SW, WINDOWS = 137, (25, 50)              # delay step at scored block 137 (episode 4.74 s; profile 3.24 s); 0.5 s, 1 s
HYP = [("R2-F", ("FR", "F0"), (1, -1), D2, "superiority"),
       ("N0-F", ("FR", "F0"), (1, -1), 0, "noninferiority"),
       ("R2-H", ("HR", "H0"), (1, -1), D2, "superiority"),
       ("N0-H", ("HR", "H0"), (1, -1), 0, "noninferiority"),
       ("H-N0", ("H0", "F0"), (1, -1), 0, "two-sided"),
       ("H-R2", ("HR", "FR"), (1, -1), D2, "two-sided"),
       ("X0", ("HR", "H0", "FR", "F0"), (1, -1, -1, 1), 0, "interaction"),
       ("X2", ("HR", "H0", "FR", "F0"), (1, -1, -1, 1), D2, "interaction")]
ALPHA = 0.05 / len(HYP)                    # 99.375 % two-sided percentile intervals
MARGIN = 1.0                               # non-inferiority margin [dB]
NBOOT, NBOOT_BIG, BOOT_SEED, MC_BATCHES = 100_000, 1_000_000, 61051, 10
AMP_DB = 0.01                              # amplification threshold: mean power above passive by > 0.01 dB

R6 = os.path.join(ROOT, "results_ext6")
PLAN = os.path.join(ROOT, "ANALYSIS_PLAN_6.md")
DESIGN = os.path.join(ROOT, "MANIFEST_6_DESIGN.json")
MANIFEST = os.path.join(ROOT, "MANIFEST_6.json")
REF_FILES = [os.path.join(ROOT, "results", "baselines.json"), os.path.join(ROOT, "harmonic", "dev", "fit_memory.json"),
             os.path.join(ROOT, "results_ext5", "refs", "imcmem_robust.json")]
CODE_FILES = (sorted(glob.glob(os.path.join(ROOT, "mount", "*.py"))) + [os.path.join(ROOT, "scripts", "common.py")]
              + [os.path.join(ROOT, "harmonic", f) for f in ("direct.py", "policy.py", "ppo.py", "fresh3.py")]
              + [os.path.join(ROOT, "ext5", f) for f in ("env.py", "stats.py")]
              + sorted(glob.glob(os.path.join(ROOT, "ext6", "*.py"))))

sha = lambda b: hashlib.sha256(b).hexdigest()
fsha = lambda f: sha(open(f, "rb").read())


def code_hash():
    """One hash over every imported simulation, training, evaluation and statistics file (sorted list above)."""
    return sha("".join(fsha(f) for f in CODE_FILES).encode())


def run_tag(arm, seed):
    return f"{arm}_{seed}"


def policy_path(arm, seed, base=None):
    return os.path.join(base or os.path.join(R6, "train"), "policies", run_tag(arm, seed) + "_final.npz")


def record_path(arm, seed, base=None):
    return os.path.join(base or os.path.join(R6, "train"), run_tag(arm, seed) + ".json")
