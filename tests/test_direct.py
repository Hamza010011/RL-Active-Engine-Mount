"""Tests of the direct harmonic-control path (mount/direct.py, extension of December 2026)."""
import dataclasses
import numpy as np
from mount import Cfg, plant
from mount.profiles import make_profiles
from mount.sim import Sim, Fixed, rollout, metrics
from harmonic.direct import DirectSim, DelaySim, InverseModel, PhaseMemory, rollout_direct, nominal_paths

CFG = Cfg()
QUIET = dataclasses.replace(CFG, sens_std=0.0, cov=0.0)      # noise-free, no combustion variability


class Const:
    """Constant total target (feedback part only)."""
    def __init__(self, C): self.C = C
    def __call__(self, sim, m): return np.broadcast_to(self.C, m["Cfb"].shape).astype(complex), np.zeros_like(m["Cfb"])


def test_delaysim_zero_delay_is_sim():
    prof = make_profiles(CFG, 4, "train", 11)
    a = rollout(Sim(CFG, prof, noise_seed=3), Fixed(5e-3))
    b = rollout(DelaySim(CFG, prof, delay=0, noise_seed=3), Fixed(5e-3))
    for q in ("cost", "Pe", "Pu", "wd"):
        assert np.array_equal(a[q], b[q]), q


def test_zero_control_is_passive():
    prof = make_profiles(CFG, 3, "train", 12)
    sim = DirectSim(CFG, prof, noise_seed=1, ff=False)
    out = rollout_direct(sim, Const(0.0))
    assert np.allclose(out["Pe"], sim.Pd[CFG.pre:], rtol=1e-12, atol=1e-12)
    assert np.allclose(out["startup_Pe"], sim.Pd[:CFG.pre], rtol=1e-12, atol=1e-12)


def test_estimator_recovers_passive_phasors():
    prof = make_profiles(QUIET, 4, "train", 13, steady=dict(rpm0=[1200.0, 1800.0, 2400.0, 2900.0], m0=[0, 1, 0, 1]))
    sim = DirectSim(QUIET, prof, tau_e=0.04)
    m = sim.reset(Const(0.0))
    for _ in range(50):
        m, *_ = sim.step(*Const(0.0)(sim, m))
    f1 = np.asarray([1200.0, 1800.0, 2400.0, 2900.0]) / 60
    _, T = nominal_paths(QUIET, f1)
    D_true = T * prof["Fc0"].T                                   # (K, 2): transmitted passive order phasors
    rel = lambda a, b: np.abs(a - b) / np.abs(b)
    assert np.all(rel(m["D"], D_true) < 2e-2), rel(m["D"], D_true)                  # reconstruction (exact model)
    assert np.all(rel(m["E"], D_true + m["S"] * m["Cff"]) < 2e-2)                   # residual: passive + inertia ff
    w = 2 * np.pi * f1
    comb = D_true.copy(); comb[:, 1] -= T[:, 1] * QUIET.kappa * w**2                # combustion part only
    assert np.all(rel(m["Dc"], comb) < 2e-2), rel(m["Dc"], comb)


def test_inverse_model_cancels_on_exact_plant():
    prof = make_profiles(QUIET, 4, "train", 14, steady=dict(rpm0=[1100.0, 1600.0, 2300.0, 2800.0], m0=[1, 1, 0, 0]))
    sim = DirectSim(QUIET, prof, tau_e=0.03)
    out = rollout_direct(sim, InverseModel(alpha=0.5))
    late = out["Pe"][-50:].sum(0) / sim.Pd[-50:].sum(0)
    assert np.all(10 * np.log10(late) < -40), 10 * np.log10(late)


def test_force_bound_and_projection():
    prof = make_profiles(CFG, 3, "train", 15)
    sim = DirectSim(CFG, prof, trace=True)
    out = rollout_direct(sim, Const(np.array([4000.0 + 3000j, -2500.0])))
    assert np.abs(out["u"]).max() <= CFG.u_max * (1 + 1e-9)
    assert out["wd"].all()                                       # projection active in every scored block


def test_delay_is_a_pure_shift():
    prof = make_profiles(QUIET, 2, "train", 16, steady=dict(rpm0=[1500.0, 2500.0], m0=[0, 1]))
    C = np.array([120.0 - 40j, 30.0 + 10j])
    y = []
    for dl in (0, 3):
        sim = DirectSim(QUIET, prof, delay=dl, trace=True)
        out = rollout_direct(sim, Const(C), warm=Const(C))
        y.append(out["e"] - sim.d[QUIET.pre * QUIET.ns:])
    # after the first scored samples the controlled part is identical up to a 3-sample shift
    assert np.allclose(y[1][3:], y[0][:-3], atol=1e-9)


def test_phase_memory_without_memory_is_inverse_model():
    prof = make_profiles(CFG, 4, "train", 17)
    a = rollout_direct(DirectSim(CFG, prof, noise_seed=2), InverseModel(0.4, 0.1))
    b = rollout_direct(DirectSim(CFG, prof, noise_seed=2), PhaseMemory(0.4, 0.1, (1, 0.1, 1, 0.1, 1, 0.1, 1, 0.1)))
    assert np.array_equal(a["cost"], b["cost"])


def test_direct_metrics_pair_with_fxlms_windows():
    prof = make_profiles(CFG, 4, "train", 18)
    s1, s2 = Sim(CFG, prof, noise_seed=5), DirectSim(CFG, prof, noise_seed=5)
    assert np.array_equal(s1.Pd, s2.Pd) and np.array_equal(s1.sn, s2.sn) and np.array_equal(s1.Pbar, s2.Pbar)
    met = metrics(s2, rollout_direct(s2, InverseModel(0.4)))
    assert np.isfinite(met["J"]).all()


def test_imc_cancels_on_exact_plant():
    from harmonic.direct import IMC
    prof = make_profiles(QUIET, 4, "train", 19, steady=dict(rpm0=[1100.0, 1600.0, 2300.0, 2800.0], m0=[1, 1, 0, 0]))
    sim = DirectSim(QUIET, prof, tau_e=0.04)
    out = rollout_direct(sim, IMC(0.5))
    late = out["Pe"][-50:].sum(0) / sim.Pd[-50:].sum(0)
    assert np.all(10 * np.log10(late) < -40), 10 * np.log10(late)


def test_imc_memory_without_memory_is_imc():
    from harmonic.direct import IMC, IMCMemory
    prof = make_profiles(CFG, 4, "train", 20)
    a = rollout_direct(DirectSim(CFG, prof, noise_seed=2), IMC(0.4, 1e-3))
    b = rollout_direct(DirectSim(CFG, prof, noise_seed=2), IMCMemory(0.4, 1e-3, (1, .02, 1, .02, 1, .02, 1, .02, .05)))
    assert np.array_equal(a["cost"], b["cost"])


def test_residual_arm_with_zero_actions_is_imc_memory():
    from harmonic.policy import PolicyCtrl, make_sim, warm_law
    from harmonic.ppo import PPON
    from harmonic.direct import IMC, IMCMemory
    import json, os
    fm = json.load(open(os.path.join(os.path.dirname(__file__), "..", "harmonic", "dev", "fit_memory.json")))
    prof = make_profiles(CFG, 6, "train", 21)
    from harmonic.policy import OBS_DIM
    pol = PPON(OBS_DIM, 12, seed=0).policy()                  # zero-initialised last layer: actions exactly 0
    a = rollout_direct(DirectSim(CFG, prof, noise_seed=4, trace=True), IMCMemory(fm["alpha"], CFG.lam, fm["p"]), warm=IMC(0.5, CFG.lam))
    b = rollout_direct(make_sim("residual", CFG, prof, noise_seed=4, trace=True), PolicyCtrl("residual", CFG, pol), warm=warm_law("residual", CFG))
    assert np.array_equal(a["u"], b["u"]) and np.array_equal(a["cost"], b["cost"])


def test_scratch_and_modelfree_start_without_control():
    from harmonic.policy import PolicyCtrl, make_sim
    from harmonic.ppo import PPON
    prof = make_profiles(CFG, 4, "train", 22)
    from harmonic.policy import OBS_DIM
    pol = PPON(OBS_DIM, 12, seed=0).policy()
    out = rollout_direct(make_sim("modelfree", CFG, prof, noise_seed=1, trace=True), PolicyCtrl("modelfree", CFG, pol))
    assert np.abs(out["u"]).max() == 0.0                      # no model, no feedforward, zero actions: no command
    s = make_sim("scratch", CFG, prof, noise_seed=1, trace=True)
    out = rollout_direct(s, PolicyCtrl("scratch", CFG, pol), warm=Const(0.0))
    C = np.abs(s.Cffb[CFG.pre:, s.idx, 1]).max()
    assert np.abs(out["u"]).max() <= C + 1e-9                 # only the shared inertia feedforward is applied


def test_observation_is_rotation_invariant():
    from harmonic.policy import Law
    rng = np.random.default_rng(0)
    B = 5
    cz = lambda: rng.normal(size=(B, 2)) * 80 + 1j * rng.normal(size=(B, 2)) * 80
    m = dict(Cfb=cz(), E=cz(), S=np.exp(1j * rng.uniform(-3, 3, (B, 2))) * rng.uniform(.7, 1.5, (B, 2)), Dc=cz(),
             D_lat=cz(), C_lat=cz(), has_lat=np.ones(B, bool), rpm=np.full(B, 2000.0), rate=np.zeros(B),
             mode=np.ones(B), since=np.full(B, .1), lat_dir=np.ones(B), rms=np.full(B, 30.0))
    rot = np.exp(1j * rng.uniform(-3, 3, (B, 2)))
    m2 = dict(m, **{k: m[k] * rot for k in ("Cfb", "E", "Dc", "D_lat", "C_lat")})
    for arm in ("residual", "scratch", "modelfree"):
        L = Law(arm, CFG)
        assert np.allclose(L.obs(m), L.obs(m2)), arm
        a = rng.uniform(-1, 1, (B, 12))
        if arm != "residual":                                 # equivariant outputs (residual prior is also equivariant)
            f1, m1 = L(None, m, a); f2, mm2 = L(None, m2, a)
            assert np.allclose(f1 * rot, f2) and np.allclose(m1 * rot, mm2)


def test_ppon_policy_gradient_matches_finite_differences():
    from harmonic.ppo import PPON
    rng = np.random.default_rng(1)
    ag = PPON(7, 3, seed=2, std0=0.3)
    for i in range(0, len(ag.pi.p), 2):                       # make the last layer non-zero for a meaningful check
        ag.pi.p[i] += 0.1 * rng.standard_normal(ag.pi.p[i].shape)
    s, a, ad = rng.normal(size=(32, 7)), rng.normal(size=(32, 3)), rng.normal(size=32)
    lp0 = ag.logp(s, a)[0] + 0.05 * rng.normal(size=32)
    loss, grads = ag.pi_loss_grad(s, a, ad, lp0)
    for (pi, idx) in ((0, (1, 2)), (4, (3, 1)), (5, (2,))):
        P, e = ag.pi.p[pi], 1e-6
        P[idx] += e; lp = ag.pi_loss_grad(s, a, ad, lp0)[0]; P[idx] -= 2 * e; lm = ag.pi_loss_grad(s, a, ad, lp0)[0]; P[idx] += e
        assert abs((lp - lm) / (2 * e) - grads[pi][idx]) < 1e-5 * max(1, abs(grads[pi][idx]))
    ls0 = ag.ls.copy()
    ag.ls[1] += 1e-6; lp = ag.pi_loss_grad(s, a, ad, lp0)[0]; ag.ls[1] -= 2e-6; lm = ag.pi_loss_grad(s, a, ad, lp0)[0]; ag.ls[:] = ls0
    assert abs((lp - lm) / 2e-6 - grads[-1][1]) < 1e-5 * max(1, abs(grads[-1][1]))
