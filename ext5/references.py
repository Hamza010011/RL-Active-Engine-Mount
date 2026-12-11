"""Plan-5 conventional references tuned over the training delay distribution (exploratory), development data only.
  fixed : fixed-step FxLMS, step re-selected on the validation set for the mean cost over the five delays (plan 1's grid
          and selection data; at 0 ms alone the grid reproduces the stored mu_J, checked here)
  imcmem: IMC + memory re-fitted by the same CEM as harmonic/dev/fit_memory.py (training profiles 90011, noise 778,
          population 32, 20 iterations, seed 1, same bounds and start), with every candidate scored at all five delays
Delays act on the true plant only; the nominal models are unchanged. Writes results_ext5/refs/{fixed,imcmem}_robust.json.
  python3 ext5/references.py fixed|imcmem"""
import json, os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import CFG, MU_GRID, N_VAL, val_set, VAL_SEED, Fixed, load_json, make_profiles   # noqa: E402
from mount.sim import rollout, metrics                             # noqa: E402
from mount.opt import cem                                          # noqa: E402
from harmonic.direct import DelaySim, IMC, IMCMemory, rollout_direct   # noqa: E402
from ext5.env import RandDelaySim, DELAYS                          # noqa: E402

OUT = os.path.join(ROOT, "results_ext5", "refs")
os.makedirs(OUT, exist_ok=True)
what = sys.argv[1]

if what == "fixed":
    val, K = val_set(), N_VAL
    J = np.empty((len(DELAYS), len(MU_GRID)))
    for i, d in enumerate(DELAYS):
        s = DelaySim(CFG, val, delay=d, rep=len(MU_GRID), noise_seed=VAL_SEED)
        J[i] = metrics(s, rollout(s, Fixed(np.repeat(MU_GRID, K))))["J"].reshape(len(MU_GRID), K).mean(1)
        print(f"delay {d / 2:.1f} ms: best step {MU_GRID[J[i].argmin()]:.2e} (J {10 * np.log10(J[i].min()):.2f} dB)", flush=True)
    mu0 = load_json("baselines.json")["fixed"]["mu_J"]
    assert np.isclose(MU_GRID[J[0].argmin()], mu0), "0 ms selection differs from the stored mu_J"
    jm = J.mean(0)
    mu = float(MU_GRID[jm.argmin()])
    json.dump(dict(grid=MU_GRID.tolist(), delays_samples=list(DELAYS), J=J.tolist(), mu_robust=mu, mu_nominal=float(mu0)),
              open(os.path.join(OUT, "fixed_robust.json"), "w"), indent=1)
    print(f"robust step {mu:.2e} (nominal {mu0:.2e}); mean val J over delays {10 * np.log10(jm.min()):.2f} dB "
          f"(nominal step {10 * np.log10(jm[np.isclose(MU_GRID, mu0)][0]):.2f} dB)")

elif what == "imcmem":
    TE, POP, nd = 0.04, 32, len(DELAYS)
    tr = make_profiles(CFG, 64, "train", 90011)
    K = tr["K"]
    sim = RandDelaySim(CFG, tr, np.repeat(np.tile(DELAYS, POP), K), rep=POP * nd, noise_seed=778, tau_e=TE)
    LO = np.array([0.0, np.log(.005), np.log(.3), np.log(.005), np.log(.01), np.log(.005), np.log(.5), np.log(.005), 0.0, 0.2])
    HI = np.array([np.log(60), np.log(.3), np.log(2), np.log(.3), 0.0, np.log(.3), np.log(3), np.log(.3), 0.15, 1.0])
    X0 = np.array([np.log(20), np.log(.08), np.log(.7), np.log(.08), np.log(.06), np.log(.08), np.log(1.4), np.log(.08), 0.04, 0.5])

    def unpack(X):
        P = np.exp(X[:, :8]); return np.concatenate([P, X[:, 8:9]], 1), X[:, 9]
    t0 = time.time()

    def f(X):
        P, al = unpack(X[:, 0, :])
        ctrl = IMCMemory(np.repeat(al, nd * K)[:, None], CFG.lam, np.repeat(P, nd * K, 0))
        J = metrics(sim, rollout_direct(sim, ctrl, warm=IMC(0.5, CFG.lam)))["J"].reshape(POP, -1).mean(1)
        return J[:, None]
    cb = lambda it, mean: print(f"it {it:2d}  mean alpha {mean[0, 9]:.2f} R1u {np.exp(mean[0, 0]):.1f} L {mean[0, 8] * 1000:.0f}ms "
                                f"({time.time() - t0:.0f}s)", flush=True)
    best, bf = cem(f, X0, (HI - LO) / 4, LO, HI, pop=POP, iters=20, seed=1, callback=cb)
    P, al = unpack(best[None, 0])
    print("best mean J over delays", 10 * np.log10(bf[0]), "dB; params", np.round(P[0], 4).tolist(), "alpha", round(float(al[0]), 3))
    json.dump(dict(p=P[0].tolist(), alpha=float(al[0]), J=float(bf[0]), delays_samples=list(DELAYS), seconds=time.time() - t0),
              open(os.path.join(OUT, "imcmem_robust.json"), "w"), indent=1)
