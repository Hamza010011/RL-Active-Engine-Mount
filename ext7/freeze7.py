"""Freeze steps of extension R (ext7/PLAN_REINFORCE.md). Each file is written once and never overwritten.
  python ext7/freeze7.py design     # before tuning: plan and training/selection code -> results_ext7/DESIGN.json
  python ext7/freeze7.py final      # before evaluation: the 20 final policies and records, the selected learning rates,
                                    # the evaluation and analysis code -> results_ext7/MANIFEST_FINAL.json
  python ext7/freeze7.py verify     # check both against the files on disk"""
import datetime, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]
from ext7.config7 import (ORDER7, SEEDS, R7, PLAN7, DESIGN7, SELECTED7, MANIFEST7, TRAIN_CODE, EVAL_CODE, fsha,  # noqa: E402
                          code_hash, final_path, final_policy, rel)

utc = lambda: datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
files = lambda fs: {f: fsha(os.path.join(ROOT, f)) for f in fs}


def design():
    assert not os.path.exists(DESIGN7), "DESIGN.json exists and is never overwritten"
    os.makedirs(R7, exist_ok=True)
    D = dict(utc=utc(), plan=rel(PLAN7), plan_sha256=fsha(PLAN7), train_code_files=files(TRAIN_CODE),
             train_code_sha256=code_hash(TRAIN_CODE))
    json.dump(D, open(DESIGN7, "w"), indent=1)
    print(f"written {DESIGN7}: plan {D['plan_sha256'][:12]}, training code {D['train_code_sha256'][:12]}")


def final():
    assert not os.path.exists(MANIFEST7), "MANIFEST_FINAL.json exists and is never overwritten"
    D = json.load(open(DESIGN7))
    assert fsha(PLAN7) == D["plan_sha256"] and code_hash(TRAIN_CODE) == D["train_code_sha256"], "design changed"
    pol, recs = {}, {}
    for arm in ORDER7:
        for s in SEEDS:
            r = json.load(open(final_path(arm, s)))
            assert r["steps"] == 3_000_000 and r["finite"] and r["plan_sha256"] == D["plan_sha256"]
            assert r["policy_sha256"] == fsha(final_policy(arm, s)), "policy differs from its record"
            pol[rel(final_policy(arm, s))], recs[rel(final_path(arm, s))] = fsha(final_policy(arm, s)), fsha(final_path(arm, s))
    M = dict(utc=utc(), design_sha256=fsha(DESIGN7), selected_lr_sha256=fsha(SELECTED7), policies=pol, records=recs,
             eval_code_files=files(EVAL_CODE), eval_code_sha256=code_hash(EVAL_CODE))
    json.dump(M, open(MANIFEST7, "w"), indent=1)
    print(f"written {MANIFEST7}: {len(pol)} policies, evaluation code {M['eval_code_sha256'][:12]}")


def verify():
    D = json.load(open(DESIGN7))
    ok = fsha(PLAN7) == D["plan_sha256"] and code_hash(TRAIN_CODE) == D["train_code_sha256"]
    print(f"design (plan and training code): {'verified' if ok else 'CHANGED'}")
    if os.path.exists(MANIFEST7):
        M = json.load(open(MANIFEST7))
        ok2 = (all(fsha(os.path.join(ROOT, f)) == h for f, h in {**M["policies"], **M["records"]}.items())
               and code_hash(EVAL_CODE) == M["eval_code_sha256"] and fsha(SELECTED7) == M["selected_lr_sha256"])
        print(f"final manifest (policies, records, evaluation code): {'verified' if ok2 else 'CHANGED'}")
        ok = ok and ok2
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    {"design": design, "final": final, "verify": verify}[sys.argv[1]]()
