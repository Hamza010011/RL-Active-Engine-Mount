"""Evaluation of extension R (ext7/PLAN_REINFORCE.md, section 7) on Plan 6's reserved interpolation bank (already used,
so every result is exploratory). The per-arm step is the one of ext6/evaluate.py (functions imported, unchanged):
the same profiles, sensor-noise realisations, extra delays, own start-up from zero coefficients and episode metrics.

Order of work:
  1. preconditions: the frozen design and MANIFEST_FINAL.json match the plan, code, policies and records;
  2. reproduction check: the stored Plan 6 F0 policies are re-scored at 0 and 2 ms with this code, and every metric
     array must equal results_ext6/eval/eval_interp.npz exactly; otherwise the script stops before scoring anything new;
  3. RE0 and RER (10 final policies each) at the eight delays -> results_ext7/eval/eval_interp_re.npz.
Run once (EVAL7_RERUN=1 only to reproduce).   python ext7/evaluate7.py"""
import json, os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import CFG, N_TEST, make_profiles                      # noqa: E402
from harmonic.direct import rollout_direct                         # noqa: E402
from harmonic.policy import make_sim, warm_law                     # noqa: E402
from harmonic.ppo import PolicyN                                   # noqa: E402
from ext5.env import SeedHistPolicies                              # noqa: E402
from ext6.evaluate import episode_metrics                          # noqa: E402
from ext6.config6 import policy_path as p6_policy                  # noqa: E402
from ext7.config7 import (ORDER7, SEEDS, TAU_E, BANK, EVAL_DELAYS, D2, R6, R7, DESIGN7, MANIFEST7, PLAN7, SELECTED7,  # noqa: E402
                          TRAIN_CODE, EVAL_CODE, fsha, code_hash, final_policy)

BASIC = ("J", "Ju", "P", "Ppass", "Pu", "cap_frac", "peak", "peak_pass", "act", "act_frac", "steady_db", "runup_db",
         "switch_db", "effort_N")


def eval_arm(pols, prof, noise, delay):
    """The per-arm step of ext6/evaluate.py evaluate_bank (feedforward: no lags)."""
    n, K = len(pols), prof["K"]
    s = make_sim("modelfree", CFG, prof, rep=n, noise_seed=noise, tau_e=TAU_E, delay=delay)
    out = rollout_direct(s, SeedHistPolicies(CFG, pols, K, ()), warm=warm_law("modelfree", CFG))
    return episode_metrics(s, out, n, K)


def preconditions():
    D, M = json.load(open(DESIGN7)), json.load(open(MANIFEST7))
    assert fsha(PLAN7) == D["plan_sha256"] and code_hash(TRAIN_CODE) == D["train_code_sha256"], "design changed"
    assert fsha(DESIGN7) == M["design_sha256"] and fsha(SELECTED7) == M["selected_lr_sha256"], "design or selection changed"
    assert code_hash(EVAL_CODE) == M["eval_code_sha256"], "evaluation code differs from MANIFEST_FINAL.json"
    for f, h in {**M["policies"], **M["records"]}.items():
        assert fsha(os.path.join(ROOT, f)) == h, f"{f} differs from MANIFEST_FINAL.json"
    return M


def main():
    M = preconditions()
    out_dir = os.path.join(R7, "eval")
    fout = os.path.join(out_dir, "eval_interp_re.npz")
    assert not os.path.exists(fout) or os.environ.get("EVAL7_RERUN") == "1", "already evaluated (EVAL7_RERUN=1 only to reproduce)"
    os.makedirs(out_dir, exist_ok=True)
    prof, noise = make_profiles(CFG, N_TEST, "test_interp", BANK["interp"]), BANK["noise"]
    t0 = time.time()
    # 2. reproduction check against Plan 6's stored F0 arrays
    ref = np.load(os.path.join(R6, "eval", "eval_interp.npz"))
    assert ref["seeds"].tolist() == list(SEEDS)
    f0 = [PolicyN.load(p6_policy("F0", s)) for s in SEEDS]
    checked = 0
    for d in (0, D2):
        R = eval_arm(f0, prof, noise, d)
        for k in BASIC:
            assert np.array_equal(R[k], ref[f"interp|d{d}|F0|{k}"], equal_nan=True), f"F0 {k} at delay {d} differs from Plan 6"
            checked += 1
    print(f"reproduction check: {checked} F0 arrays (0 and 2 ms) equal to Plan 6's stored evaluation "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    # 3. the REINFORCE arms
    E = {}
    for arm in ORDER7:
        pols = [PolicyN.load(final_policy(arm, s)) for s in SEEDS]
        for d in EVAL_DELAYS:
            for k, v in eval_arm(pols, prof, noise, d).items():
                E[f"interp|d{d}|{arm}|{k}"] = v
            print(f"evaluated {arm} {d * 1000 / CFG.fs:.1f} ms ({(time.time() - t0) / 60:.1f} min)", flush=True)
    E["seeds"] = np.array(SEEDS)
    np.savez_compressed(fout, **E)
    json.dump(dict(bank=BANK, profiles=N_TEST, seeds=list(SEEDS), delays_samples=list(EVAL_DELAYS),
                   reproduction_check=dict(arm="F0", delays_samples=[0, D2], arrays_equal=checked),
                   manifest_sha256=fsha(MANIFEST7), minutes=(time.time() - t0) / 60, npz_sha256=fsha(fout)),
              open(os.path.join(out_dir, "eval_interp_re.json"), "w"), indent=1)
    print(f"written {fout}", flush=True)


if __name__ == "__main__":
    main()
