"""Tune the non-RL controllers on validation data: fixed step sizes, Huang et al. variable step size,
and the event-triggered schedule (cross-entropy method, same simulator budget as one RL run)."""
import time
import numpy as np
from common import *
from mount.opt import cem

val, K = val_set(), N_VAL
out = {}

# fixed step size: one grid, three selection criteria (overall cost, steady windows, post-switch windows)
m = evaluate(CFG, val, Fixed(np.repeat(MU_GRID, K)), rep=len(MU_GRID), noise_seed=VAL_SEED)[0]
g = {k: np.nanmean(m[k].reshape(len(MU_GRID), K), 1) for k in ("J", "steady_db", "switch_db", "runup_db", "wd")}
out["fixed"] = dict(grid=MU_GRID, **g, mu_J=MU_GRID[g["J"].argmin()], mu_ss=MU_GRID[g["steady_db"].argmin()],
                    mu_tr=MU_GRID[g["switch_db"].argmin()], steps=len(MU_GRID) * K * (CFG.nb - CFG.pre))
print("fixed: mu_J %.2e (J %.4f)  mu_ss %.2e  mu_tr %.2e" % (out["fixed"]["mu_J"], g["J"].min(), out["fixed"]["mu_ss"], out["fixed"]["mu_tr"]))

def tune_huang():
    """Huang et al. (2013) variable step size, recursion as restated by Xiao et al.; grid over (xi, eta, cap),
    36 settings (~475k simulator steps, about one learner's budget). cap: upper clip of the step (not in the
    original): the smallest nominal stability limit, or mu_max."""
    xis, etas = (0.999, 0.9999, 0.99999), np.geomspace(1e-9, 1e-4, 6)
    caps = (load_json("plant.json")["limit"][0], CFG.mu_max)
    if QUICK:
        xis, etas = xis[1:2], etas[3:5]
    J = np.array([[[val_J(Fixed(CFG.mu_pre), val, vss=(xi, eta, cap)) for cap in caps] for eta in etas] for xi in xis])
    i, j, k = np.unravel_index(J.argmin(), J.shape)
    print("huang: xi %.5f eta %.1e cap %.1e (J %.4f)" % (xis[i], etas[j], caps[k], J.min()))
    return dict(xis=xis, etas=etas, caps=caps, J=J, xi=xis[i], eta=etas[j], cap=caps[k],
                steps=J.size * K * (CFG.nb - CFG.pre))


def tune_schedule(seed, pop, n_prof, iters, std_div, lead=0.0, vprof=None):
    """CEM on fresh training profiles each iteration; the distribution mean is scored on validation
    after every iteration and the best one is kept (as with RL checkpoints)."""
    vprof = val if vprof is None else vprof
    hist, best = [], (np.inf, None)

    def f(X, it=[0]):
        pr = make_profiles(CFG, n_prof, "train", 1_000_000 * (seed + 1) + it[0], lead=lead)
        it[0] += 1
        return evaluate(CFG, pr, Schedule(np.repeat(X[:, 0], n_prof, 0)), rep=X.shape[0],
                        noise_seed=seed * 1000 + it[0])[0]["J"].reshape(X.shape[0], n_prof).mean(1)[:, None]

    def cb(it, mean):
        nonlocal best
        v = val_J(Schedule(mean[0]), vprof)
        hist.append(((it + 1) * pop * n_prof * (CFG.nb - CFG.pre), v))
        if v < best[0]:
            best = (v, mean[0].copy())

    cem(f, SCHED_X0, (SCHED_HI - SCHED_LO) / std_div, SCHED_LO, SCHED_HI, pop=pop, iters=iters, seed=seed, callback=cb)
    return best[1], best[0], hist


if __name__ == "__main__":
    import sys
    if "--only-huang" in sys.argv:                # recompute the VSS entry of an existing baselines.json
        base = load_json("baselines.json")
        base["huang"] = tune_huang()
        save_json("baselines.json", base)
        sys.exit(0)
    out["huang"] = tune_huang()
    t0 = time.time()
    configs = [(24, 8, 9, 4), (24, 8, 9, 8), (16, 6, 19, 4), (16, 6, 19, 8)]     # (pop, profiles, iterations, box/std)
    _cfg_arg = [a for a in sys.argv if a.startswith("--config=")]
    if _cfg_arg:                                  # transfer a configuration instead of tuning (published-damping study)
        configs = [tuple(float(x) if i == 3 else int(x) for i, x in enumerate(_cfg_arg[0].split("=")[1].split(",")))]
    if QUICK:
        configs = [(8, 4, 3, 8)]
    tune = [tune_schedule(TUNE_SEED, *c)[1] for c in configs] if len(configs) > 1 else [float("nan")]
    c = configs[int(np.argmin(tune))]
    runs = [tune_schedule(s, *c) for s in SEEDS]
    out["ets"] = dict(configs=configs, tune_J=tune, config=c, steps=c[0] * c[1] * c[2] * (CFG.nb - CFG.pre),
                      params=[r[0] for r in runs], val_J=[r[1] for r in runs], curves=[r[2] for r in runs])
    print("ets: config", c, "val J per seed", np.round(out["ets"]["val_J"], 4), "(%.0f s)" % (time.time() - t0))
    if "--no-lead" in sys.argv:
        save_json("baselines.json", out)
        sys.exit(0)
    lead = [tune_schedule(s, *c, lead=0.1, vprof=val_set(lead=0.1)) for s in SEEDS]   # optional stage (i)
    out["ets_lead"] = dict(params=[r[0] for r in lead], val_J=[r[1] for r in lead])
    print("ets with 100 ms warning: val J", np.round(out["ets_lead"]["val_J"], 4))
    save_json("baselines.json", out)
