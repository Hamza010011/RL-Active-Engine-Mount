"""The own-law start-up of ext9/startup9.py changes only the unscored start-up (small scratch bank, never reported)."""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import CFG, make_profiles, load_json, Fixed           # noqa: E402
from ext9.startup9 import run_fxlms                                # noqa: E402

PROF = make_profiles(CFG, 4, "test_interp", 990_101)


def test_own_law_with_the_common_step_is_the_frozen_protocol():
    for delay in (0, 4):
        _, a = run_fxlms(PROF, 990_101, delay, Fixed(CFG.mu_pre), 1, own=False)
        _, b = run_fxlms(PROF, 990_101, delay, Fixed(CFG.mu_pre), 1, own=True)
        assert all(np.array_equal(a[k], b[k]) for k in ("cost", "Pe", "Pu", "wd", "mu", "startup_Pe"))


def test_own_law_changes_the_start_up_and_keeps_the_scored_window():
    mu_J = load_json("baselines.json")["fixed"]["mu_J"]
    _, a = run_fxlms(PROF, 990_101, 0, Fixed(mu_J), 1, own=False)
    _, b = run_fxlms(PROF, 990_101, 0, Fixed(mu_J), 1, own=True)
    assert a["startup_Pe"].shape == b["startup_Pe"].shape == (CFG.pre, PROF["K"])
    assert not np.array_equal(a["startup_Pe"], b["startup_Pe"])
    assert a["Pe"].shape == b["Pe"].shape == (CFG.nb - CFG.pre, PROF["K"])
