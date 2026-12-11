"""Shared experiment definitions: evaluation sets, budgets, seeds, result paths."""
import json, os, sys
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mount import Cfg                                              # noqa: E402
from mount.profiles import make_profiles                           # noqa: E402
from mount.sim import Fixed, OpenLoop, Policies, Policy, Schedule, evaluate  # noqa: E402

# MOUNT_PLANT=published: the study repeated at the published mount damping (Si et al., b_m = 50 N s/m). Its stability
# limit is about ten times lower, so the step range, warm-up step and warm-up length are rescaled; everything else is equal.
PLANT = os.environ.get("MOUNT_PLANT", "adopted")
assert PLANT in ("adopted", "published")
_default_res = os.path.join(ROOT, "results" if PLANT == "adopted" else "results_published")
RES = os.environ.get("MOUNT_RES", _default_res)   # set MOUNT_RES / MOUNT_QUICK=1 for a smoke run
# generated figures and tables go into paper/ only for the main study's default results folder
PAPER_OUT = os.path.join(ROOT, "paper") if ("MOUNT_RES" not in os.environ and PLANT == "adopted") else os.path.join(RES, "paper")
os.makedirs(os.path.join(RES, "policies"), exist_ok=True)
CFG = Cfg() if PLANT == "adopted" else Cfg(bm=50.0, mu_min=3e-5, mu_max=1e-2, mu_pre=3e-4, t_warm=9.5)
QUICK = os.environ.get("MOUNT_QUICK") == "1"
STEPS = 30_000 if QUICK else 500_000       # simulator-step budget of every learned supervisor (schedule and RL)
SEEDS = list(range(2 if QUICK else 10))    # training seeds of the final runs
TUNE_SEED = 100            # seed of the hyper-parameter runs (not among SEEDS)
ALGOS = ("sac", "td3", "ppo")
N_VAL, N_TEST, N_SEV, N_ORACLE = 48, 64, 128, 16
VAL_SEED, TEST_SEED = 10_001, 20_001
# 8 schedule parameters: bounds of the search box and neutral start
SCHED_LO = np.array([-4.0, -1.5, -1.5, -1.5, 0.02, -1.5, -2.0, -2.0])
SCHED_HI = np.array([-1.5, 1.5, 1.5, 2.5, 1.00, 2.5, 2.0, 2.0])
SCHED_X0 = np.array([-2.75, 0, 0, 0, 0.2, 0, 0, 0.0])
if PLANT == "published":                   # same box, base step shifted to the rescaled range
    SCHED_LO[0], SCHED_HI[0], SCHED_X0[0] = np.log10(CFG.mu_min), -2.0, -3.25
MU_GRID = np.geomspace(CFG.mu_min, CFG.mu_max, 25)


def val_set(lead=0.0):
    return make_profiles(CFG, N_VAL, "val", VAL_SEED, lead=lead)


def test_sets(lead=0.0):
    """Held-out sets, used only for final evaluation. o_*: small sets on which the oracle is computed."""
    return dict(interp=make_profiles(CFG, N_TEST, "test_interp", TEST_SEED, lead=lead),
                extrap=make_profiles(CFG, N_TEST, "test_extrap", TEST_SEED + 1, lead=lead),
                sev=make_profiles(CFG, N_SEV, "test_sev", TEST_SEED + 2, lead=lead),
                o_interp=make_profiles(CFG, N_ORACLE, "test_interp", TEST_SEED + 3, lead=lead),
                o_extrap=make_profiles(CFG, N_ORACLE, "test_extrap", TEST_SEED + 4, lead=lead))


def val_J(ctrl, prof=None, rep=1, **kw):
    """Validation cost; with rep > 1 returns one value per copy."""
    prof = val_set() if prof is None else prof
    J = evaluate(CFG, prof, ctrl, rep=rep, noise_seed=VAL_SEED, **kw)[0]["J"]
    return J.reshape(rep, prof["K"]).mean(1) if rep > 1 else float(J.mean())


def save_json(name, obj):
    with open(os.path.join(RES, name), "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))


def load_json(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)
