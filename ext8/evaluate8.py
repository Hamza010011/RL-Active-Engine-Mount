"""Evaluation of extension L (ext8/PLAN_CURVES.md, section 4): every checkpoint of FR and RER (10 seeds each),
deterministic policies, Plan 6's interpolation bank at 0, 2 and 3 ms, with the per-arm step of ext6/evaluate.py (via
ext7/evaluate7.py eval_arm). Exploratory: the bank was already used.

First the 3M checkpoints are checked at 0 and 2 ms against the stored evaluations (Plan 6 for FR, Extension R for RER).
If every rerun reproduced its stored final policy, the arrays must be identical, or the script stops. If a rerun did
not, the check is recorded as not applicable and its checkpoints are evaluated as a new run.
  python ext8/freeze8.py final && python ext8/evaluate8.py      (once; EVAL8_RERUN=1 only to reproduce)"""
import json, os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import CFG, N_TEST, make_profiles                      # noqa: E402
from harmonic.ppo import PolicyN                                   # noqa: E402
from ext7.evaluate7 import eval_arm, BASIC                         # noqa: E402
from ext8.config8 import (ORDER8, SEEDS, CKPTS, DELAYS8, BANK, R6, R7, R8, PLAN8, DESIGN8, MANIFEST8, RERUN_CODE,  # noqa: E402
                          EVAL_CODE, fsha, code_hash, ckpt_path, record_path)

STORED = {"FR": (os.path.join(R6, "eval", "eval_interp.npz"), "FR"), "RER": (os.path.join(R7, "eval", "eval_interp_re.npz"), "RER")}


def preconditions():
    D, M = json.load(open(DESIGN8)), json.load(open(MANIFEST8))
    assert fsha(PLAN8) == D["plan_sha256"] and code_hash(RERUN_CODE) == D["rerun_code_sha256"], "design changed"
    assert fsha(DESIGN8) == M["design_sha256"] and code_hash(EVAL_CODE) == M["eval_code_sha256"], "manifest mismatch"
    for f, h in {**M["checkpoints"], **M["records"]}.items():
        assert fsha(os.path.join(ROOT, f)) == h, f"{f} differs from MANIFEST.json"


def main():
    preconditions()
    out_dir = os.path.join(R8, "eval")
    fout = os.path.join(out_dir, "eval_curves.npz")
    assert not os.path.exists(fout) or os.environ.get("EVAL8_RERUN") == "1", "already evaluated (EVAL8_RERUN=1 only to reproduce)"
    os.makedirs(out_dir, exist_ok=True)
    prof, noise = make_profiles(CFG, N_TEST, "test_interp", BANK["interp"]), BANK["noise"]
    reproduced = {a: all(json.load(open(record_path(a, s)))["final_equals_stored"] for s in SEEDS) for a in ORDER8}
    t0, E, check = time.time(), {}, {}
    for arm in ORDER8:
        for n in CKPTS:
            pols = [PolicyN.load(ckpt_path(arm, s, n)) for s in SEEDS]
            for d in DELAYS8:
                R = eval_arm(pols, prof, noise, d)
                for k, v in R.items():
                    E[f"interp|d{d}|{arm}|c{n}|{k}"] = v
                if n == CKPTS[-1] and d in (0, 4):                 # 3M checkpoint vs the stored evaluation
                    if reproduced[arm]:
                        ref = np.load(STORED[arm][0])
                        for k in BASIC:
                            assert np.array_equal(R[k], ref[f"interp|d{d}|{STORED[arm][1]}|{k}"], equal_nan=True), \
                                f"{arm} 3M checkpoint, {k} at delay {d}, differs from the stored evaluation"
                        check[f"{arm}|d{d}"] = f"{len(BASIC)} arrays identical"
                    else:
                        check[f"{arm}|d{d}"] = "not applicable: a rerun did not reproduce its stored final policy"
            print(f"evaluated {arm} at {n:,} interactions ({(time.time() - t0) / 60:.1f} min)", flush=True)
    E["seeds"], E["checkpoints"], E["delays"] = np.array(SEEDS), np.array(CKPTS), np.array(DELAYS8)
    np.savez_compressed(fout, **E)
    json.dump(dict(bank=BANK, profiles=N_TEST, seeds=list(SEEDS), checkpoints=list(CKPTS), delays_samples=list(DELAYS8),
                   deterministic_policies=True, reruns_reproduced=reproduced, check_3M=check, manifest_sha256=fsha(MANIFEST8),
                   minutes=(time.time() - t0) / 60, npz_sha256=fsha(fout)),
              open(os.path.join(out_dir, "eval_curves.json"), "w"), indent=1)
    print(f"check of the 3M checkpoints: {check}\nwritten {fout}", flush=True)


if __name__ == "__main__":
    main()
