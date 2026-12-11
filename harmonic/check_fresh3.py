"""Read-only completeness check of the plan-3 primary observations (run before reading verdicts)."""
import sys, numpy as np
E = np.load(sys.argv[1] if len(sys.argv) > 1 else "results_ext/fresh3/eval.npz")
tau = E["sev_tau"]; fast = tau == 0.02
rows = dict(fixed=1, ets=10, ppo=10, imc=1, imcmem=1, rl_residual=10, rl_scratch=10, rl_modelfree=10)
ok = True
assert fast.sum() == 32, fast.sum()
for n, r in rows.items():
    J, S = E[f"interp|{n}|J"], E[f"sev|{n}|switch_db"][:, fast]
    good = J.shape == (r, 64) and S.shape == (r, 32) and np.isfinite(J).all() and np.isfinite(S).all() and (J > 0).all()
    ok &= good
    print(f"{n:13s} J {J.shape} finite {np.isfinite(J).sum():4d}/{J.size:4d} | switch20 {S.shape} finite {np.isfinite(S).sum():4d}/{S.size:4d} {'OK' if good else 'FAIL'}")
print("ALL PRIMARY OBSERVATIONS PRESENT AND FINITE" if ok else "CHECK FAILED: do not interpret the verdicts")
