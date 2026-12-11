"""CONFIRMATORY evaluation of plan 5 (ANALYSIS_PLAN_5.md): feedforward vs stacked-history direct PPO, each trained at
nominal delay or with episode-wise delay randomisation (2 x 2, ten seeds per arm), on a new bank, run once.

Preconditions (asserted): ANALYSIS_PLAN_5.md exists and contains the hash of the current code; MANIFEST_5.json refers
to that plan and every frozen artefact matches its hash; results_ext5/FROZEN_CHECK.md reports that plans 3 and 4 still
reproduce (ext5/check_frozen.sh); the bank has not been evaluated before (FRESH5_RERUN=1 only to reproduce).
FRESH5_DRYRUN=1 checks the code on a small scratch bank (seed 990301, never reported) without plan or manifest.
Writes results_ext5/fresh5/{eval.npz, summary.json, summary.md}.
  python3 ext5/fresh5.py"""
import glob, hashlib, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import CFG, RES, N_TEST, N_SEV, make_profiles, load_json, Fixed   # noqa: E402
from mount.sim import metrics, rollout                             # noqa: E402
from harmonic.direct import IMCMemory, rollout_direct, startup_db  # noqa: E402
from harmonic.policy import make_sim, warm_law                     # noqa: E402
from harmonic.ppo import PolicyN                                   # noqa: E402
from harmonic.fresh3 import StartSim, verdict, BAND, NBOOT         # noqa: E402  (frozen; imported, not changed)
from ext5.env import RandDelaySim, SeedHistPolicies, LAGSETS       # noqa: E402
from ext5.stats import boot_contrast                               # noqa: E402

FRESH5_SEED = 80_001                         # interpolation 80001, extrapolation 80002, severity 80003, noise 80001
TAU_E = 0.04
DELAYS = (0, 1, 2, 3, 4)                     # extra actuator delay [samples at 2 kHz]: 0-2 ms, the training range
STRESS = 6                                   # 3 ms: stress test outside the training range
ALL_D = DELAYS + (STRESS,)
D2 = 4                                       # 2 ms
BANDS = ((1000, 1500), (1500, 2000), (2000, 2500), (2500, 3000))   # block speed [rpm], interpolation bank
K_SW, WINDOWS = 137, (25, 50)                # delay step at the start of scored block 137 (episode block 237: 4.74 s
                                             # from the episode start incl. the 1.5 s warm-up = 3.24 s on the profile
                                             # clock); windows 0.5 s and 1 s after it
MARGIN, MARGIN_EXPL = 1.0, 0.5               # non-inferiority margin [dB] (primary) and the stricter exploratory one
HYP = [("T2-F", ("ffrand", "ffnom"), (1, -1), D2, "superiority"),
       ("T0-F", ("ffrand", "ffnom"), (1, -1), 0, "noninferiority"),
       ("T2-H", ("hrand", "hnom"), (1, -1), D2, "superiority"),
       ("T0-H", ("hrand", "hnom"), (1, -1), 0, "noninferiority"),
       ("H0", ("hnom", "ffnom"), (1, -1), 0, "two-sided"),
       ("H2", ("hrand", "ffrand"), (1, -1), D2, "two-sided"),
       ("X0", ("hrand", "hnom", "ffrand", "ffnom"), (1, -1, -1, 1), 0, "interaction"),
       ("X2", ("hrand", "hnom", "ffrand", "ffnom"), (1, -1, -1, 1), D2, "interaction")]
ALPHA = 0.05 / len(HYP)                      # Bonferroni over eight hypotheses: 99.375 % two-sided intervals
BOOT_SEED = 51
R5 = os.path.join(ROOT, "results_ext5")
SEL = json.load(open(os.path.join(R5, "selected_hp.json")))
PRIMARY = ("ffnom", "ffrand", "hnom", "hrand")
LEARNED = PRIMARY + ("ffrand_final", "hnom_final", "hrand_final")
REFS = ("fixed", "imcmem", "imcmem_rand")
NAMES = dict(ffnom="FF-nom (plan 3 policies)", ffrand="FF-rand", hnom="H-nom", hrand="H-rand",
             ffrand_final="FF-rand, final checkpoint", hnom_final="H-nom, final checkpoint", hrand_final="H-rand, final checkpoint",
             fixed="FxLMS, fixed step", imcmem="IMC + memory (plan 3 fit)", imcmem_rand="IMC + memory (refit over delays)")
CODE_FILES = (sorted(glob.glob(os.path.join(ROOT, "mount", "*.py"))) + [os.path.join(ROOT, "scripts", "common.py")]
              + [os.path.join(ROOT, "harmonic", f) for f in ("direct.py", "policy.py", "ppo.py", "fresh3.py")]
              + sorted(glob.glob(os.path.join(ROOT, "ext5", "*.py"))) + [os.path.join(ROOT, "ext5", "check_frozen.sh")])
DRY = os.environ.get("FRESH5_DRYRUN") == "1"
OUT = os.path.join(R5, "fresh5_dryrun" if DRY else "fresh5")
_h = lambda b: hashlib.sha256(b).hexdigest()
ms = lambda d: d * 1000.0 / CFG.fs
db = lambda x: 10 * np.log10(x)


def code_hash():
    return _h("".join(_h(open(f, "rb").read()) for f in CODE_FILES).encode())


def arm_files(name):
    if name == "ffnom":                      # the frozen plan-3 model-free policies (best validation checkpoint)
        return [os.path.join(ROOT, "results_ext", "pilot", "policies", f"modelfree_{i}.npz") for i in range(10)]
    arm, ck = name.split("_")[0], ("final" if name.endswith("_final") else "best")
    s = SEL[arm]
    return [os.path.join(R5, f"final_{arm}", "policies", f"{s['delay']}_{s['lags']}_{i}_{ck}.npz") for i in range(10)]


def lags_of(name):
    return () if name.startswith("ff") else LAGSETS[SEL[name.split("_")[0]]["lags"]]


def train_records(arm):
    s = SEL[arm]
    return [os.path.join(R5, f"final_{arm}", f"{s['delay']}_{s['lags']}_{i}.json") for i in range(10)]


def artefacts():
    files = [os.path.join(RES, "baselines.json"), os.path.join(ROOT, "harmonic", "dev", "fit_memory.json"),
             os.path.join(R5, "refs", "fixed_robust.json"), os.path.join(R5, "refs", "imcmem_robust.json"),
             os.path.join(R5, "selected_hp.json")]
    for name in LEARNED:
        files += arm_files(name)
    for arm in ("ffrand", "hnom", "hrand"):
        files += train_records(arm)
    return files


def load_pols(name):
    pols = [PolicyN.load(f) for f in arm_files(name)]
    assert len(pols) == 10, name
    return pols


def _bands(prof, s, out, n, K):
    rpm = prof["rpm_b"][CFG.pre:][:, s.idx]
    r = {}
    for b, (lo, hi) in enumerate(BANDS):
        mk = (rpm >= lo) & (rpm < hi)
        cnt = mk.sum(0)
        r[f"Jband{b}"] = np.where(cnt > 0, (out["cost"] * mk).sum(0) / np.maximum(cnt, 1), np.nan).reshape(n, K)
    return r


def _phys(s, out, n, K):
    """Uncapped physical measures over the scored blocks: share of blocks whose cost reached the cap (before the
    cap: (P_e + lam P_u) / P_bar >= cost_clip), the episode's peak |transmitted force| and the passive mount's."""
    raw = (out["Pe"] + CFG.lam * out["Pu"]) / s.Pbar[s.idx]
    return dict(cap_frac=(raw >= CFG.cost_clip).mean(0).reshape(n, K), peak_ep_N=out["peak"].max(0).reshape(n, K),
                peak_passive_N=s.Dpk[CFG.pre:, s.idx].max(0).reshape(n, K))


def evaluate(prof, seed, delay, startup=False, bands=False):
    """Every controller on `prof` at a constant extra delay (samples). Returns {name: {metric: (n_seeds, K)}}."""
    K, base = prof["K"], load_json("baselines.json")
    fm = json.load(open(os.path.join(ROOT, "harmonic", "dev", "fit_memory.json")))
    fr = json.load(open(os.path.join(R5, "refs", "imcmem_robust.json")))
    R = {}

    def add(name, s, out, n):
        r = {k: v.reshape(n, K) for k, v in metrics(s, out).items()}
        r.update(_phys(s, out, n, K))
        if startup:
            r["startup_db"] = startup_db(s, out).reshape(n, K)
        if bands:
            r.update(_bands(prof, s, out, n, K))
        R[name] = r
    s = StartSim(CFG, prof, delay=delay, rep=1, noise_seed=seed)
    out = rollout(s, Fixed(base["fixed"]["mu_J"]))
    out["startup_Pe"] = np.array(s.startup)
    add("fixed", s, out, 1)
    for name, p in (("imcmem", fm), ("imcmem_rand", fr)):
        s = make_sim("residual", CFG, prof, rep=1, noise_seed=seed, tau_e=TAU_E, delay=delay)
        add(name, s, rollout_direct(s, IMCMemory(p["alpha"], CFG.lam, p["p"]), warm=warm_law("residual", CFG)), 1)
    for name in LEARNED:                     # model-free: its own start-up from zero, no shared warm-up
        pols = load_pols(name)
        s = make_sim("modelfree", CFG, prof, rep=len(pols), noise_seed=seed, tau_e=TAU_E, delay=delay)
        add(name, s, rollout_direct(s, SeedHistPolicies(CFG, pols, K, lags_of(name)), warm=warm_law("modelfree", CFG)), len(pols))
    return R


def rollout_switch(sim, ctrl, k_sw, d1):
    """rollout_direct (own start-up) with every environment's delay set to d1 before scored block k_sw (None: never)."""
    m, n = sim.reset(ctrl), sim.cfg.nb - sim.cfg.pre
    cost = np.empty((n, sim.B))
    for k in range(n):
        if k == k_sw:
            sim.set_delays(np.full(sim.B, d1))
        m, cost[k], _ = sim.step_ctrl(ctrl, m)
    return cost


def delay_step(prof, seed):
    """Exploratory: delay step 0 -> 2 ms and 2 -> 0 ms at scored block K_SW, against the same episodes held at the
    post-step delay throughout (same simulator class and command buffer). Mean cost in each window after the step,
    and in the 0.5 s before it."""
    K, R = prof["K"], {}
    for name in PRIMARY:
        pols = load_pols(name)
        n = len(pols)
        for d0, d1 in ((0, D2), (D2, 0)):
            for tag, start, k_sw in (("step", d0, K_SW), ("const", d1, None)):
                s = RandDelaySim(CFG, prof, np.full(n * K, D2), rep=n, noise_seed=seed, tau_e=TAU_E, ff=False)
                s.set_delays(np.full(s.B, start))
                c = rollout_switch(s, SeedHistPolicies(CFG, pols, K, lags_of(name)), k_sw, d1)
                R[f"{name}|{d0}to{d1}|{tag}|before"] = c[K_SW - 25:K_SW].mean(0).reshape(n, K)
                for w in WINDOWS:
                    R[f"{name}|{d0}to{d1}|{tag}|w{w}"] = c[K_SW:K_SW + w].mean(0).reshape(n, K)
    return R


def fmt(r):
    return "{:+.2f} [{:+.2f}, {:+.2f}]".format(*r[:3])


def verdict_x(r):
    v = verdict(r, "H", "F")
    return {"H better": "randomisation helps the history policy more",
            "F better": "randomisation helps the feedforward policy more"}.get(v, v)


if __name__ == "__main__":
    plan, man = os.path.join(ROOT, "ANALYSIS_PLAN_5.md"), os.path.join(ROOT, "MANIFEST_5.json")
    files = artefacts()
    if DRY:
        M = dict(plan_sha256="dry-run", files={os.path.relpath(f, ROOT): _h(open(f, "rb").read()) for f in files})
    else:
        assert os.path.exists(plan), "write and date ANALYSIS_PLAN_5.md first"
        assert code_hash() in open(plan).read(), "the code differs from the code hashed in ANALYSIS_PLAN_5.md"
        assert os.path.exists(man), "write MANIFEST_5.json (artefact hashes) before this evaluation"
        M = json.load(open(man))
        assert M["plan_sha256"] == _h(open(plan, "rb").read()), "MANIFEST_5.json refers to another plan"
        fc = os.path.join(R5, "FROZEN_CHECK.md")
        assert os.path.exists(fc) and "ALL CHECKS PASSED" in open(fc).read(), "run ext5/check_frozen.sh first"
        assert os.path.getmtime(fc) > os.path.getmtime(man), "run ext5/check_frozen.sh after writing MANIFEST_5.json"
    assert len(files) == 5 + 7 * 10 + 3 * 10, f"expected 105 frozen files, found {len(files)}"
    assert [os.path.relpath(f, ROOT) for f in files] == list(M["files"]) and all(
        _h(open(f, "rb").read()) == M["files"][os.path.relpath(f, ROOT)] for f in files), "artefacts differ from MANIFEST_5.json"
    fx = json.load(open(os.path.join(R5, "refs", "fixed_robust.json")))
    assert np.isclose(fx["mu_robust"], load_json("baselines.json")["fixed"]["mu_J"]), \
        "the step re-selected over delays differs from plan 3's; evaluate it as a separate reference"
    os.makedirs(OUT, exist_ok=True)
    assert DRY or not os.path.exists(os.path.join(OUT, "eval.npz")) or os.environ.get("FRESH5_RERUN") == "1", \
        "the fifth fresh bank has already been evaluated; it is evaluated once (FRESH5_RERUN=1 only to reproduce)"

    seed0, nt, nsv = (990_301, 16, 16) if DRY else (FRESH5_SEED, N_TEST, N_SEV)
    sets = dict(interp=make_profiles(CFG, nt, "test_interp", seed0), extrap=make_profiles(CFG, nt, "test_extrap", seed0 + 1),
                sev=make_profiles(CFG, nsv, "test_sev", seed0 + 2))
    E = {}
    for cond, prof in sets.items():
        for d in ALL_D:
            for name, met in evaluate(prof, seed0, d, startup=(cond == "interp" and d == 0), bands=(cond == "interp")).items():
                for k, v in met.items():
                    E[f"{cond}|d{d}|{name}|{k}"] = v
            print("evaluated", cond, f"{ms(d):.1f} ms", flush=True)
    for k, v in delay_step(sets["interp"], seed0).items():
        E[f"step|{k}"] = v
    print("evaluated delay step", flush=True)
    E["sev_tau"] = sets["sev"]["meta"]["tau"]
    np.savez_compressed(os.path.join(OUT, "eval.npz"), **E)
    J = lambda n, d, c="interp": E[f"{c}|d{d}|{n}|J"]
    # completeness: every primary observation present, finite and positive (nothing is skipped)
    for n in PRIMARY:
        for d in (0, D2):
            X = J(n, d)
            assert X.shape == (10, nt) and np.isfinite(X).all() and (X > 0).all(), (n, d)

    # ---- pre-specified analysis (ANALYSIS_PLAN_5.md) ----
    S = dict(plan_sha256=M["plan_sha256"], code_sha256=code_hash(), fresh5_seed=seed0, alpha=ALPHA, margin_db=MARGIN,
             dry_run=DRY, selected=SEL)
    lines = [f"# Confirmatory evaluation (ANALYSIS_PLAN_5.md){' — DRY RUN, scratch bank' if DRY else ''}", "",
             f"Plan SHA-256 {M['plan_sha256']}; code {S['code_sha256']}; bank seed {seed0}; per-hypothesis alpha {ALPHA:.5f} "
             f"({100 * (1 - ALPHA):.3f} % two-sided intervals; directional tests one-sided at {100 * ALPHA / 2:.4f} %); "
             f"non-inferiority margin {MARGIN:.2f} dB. All primary observations present and finite.", "",
             "Overall cost J on the interpolation bank, 10 log10(mean J_A / mean J_B) [dB]; X = (H-rand vs H-nom) - (FF-rand vs FF-nom).", "",
             "| ID | contrast | delay | test | estimate [interval] (dB) | Monte Carlo error of endpoints (dB) | verdict |",
             "|---|---|---|---|---|---|---|"]
    for hid, arms, coefs, d, kind in HYP:
        r = boot_contrast([J(a, d) for a in arms], coefs, alpha=ALPHA, n=NBOOT, seed=BOOT_SEED)
        if kind == "superiority":
            v = "randomised training better" if r[2] < 0 else "not shown better"
        elif kind == "noninferiority":
            v = f"non-inferior within {MARGIN:g} dB" if r[2] < MARGIN else "not shown non-inferior"
        elif kind == "two-sided":
            v = verdict(r, NAMES[arms[0]], NAMES[arms[1]])
        else:
            v = verdict_x(r)
        lab = " vs ".join(NAMES[a].split(" (")[0] for a in arms) if len(arms) == 2 else "interaction"
        S[hid] = dict(arms=arms, coefs=coefs, delay_samples=d, test=kind, result=r, verdict=v)
        lines.append(f"| {hid} | {lab} | {ms(d):.0f} ms | {kind} | {fmt(r)} | {r[3]:.3f} / {r[4]:.3f} | {v} |")
        print(lines[-1], flush=True)
    for arch, a, b in (("feedforward", "T2-F", "T0-F"), ("history", "T2-H", "T0-H")):
        ok = S[a]["result"][2] < 0 and S[b]["result"][2] < MARGIN
        S[f"success_{arch}"] = bool(ok)
        lines.append(f"\nRandomised training, {arch} policy: {'SUCCEEDS' if ok else 'does not succeed'} "
                     f"(requires both {a} and {b}; intersection-union test). This is a statement about the capped "
                     f"cost J, not about vibration performance in general (see the physical measures below).")

    # ---- physical measures beside the primary results (descriptive: same contrasts and interval level, no verdicts) ----
    lines += ["", "### Physical measures beside the primary results (descriptive; no verdicts)", "",
              f"Same contrasts, delays and {100 * (1 - ALPHA):.3f} % paired intervals as above, on uncapped quantities of the "
              "interpolation bank: RMS transmitted force (10 log10 of the ratio of mean transmitted power over the scored "
              "blocks, i.e. of the pooled RMS force in dB), mean episode peak force (20 log10 of the ratio of mean peak "
              "|force|), and the share of scored blocks whose cost reached the cap (A / B, and the contrast in percentage points).", "",
              "| ID | delay | RMS force [dB] | peak force [dB] | blocks at the cap, A / B [%] | contrast [pp] |", "|---|---|---|---|---|---|"]
    for hid, arms, coefs, d, kind in HYP:
        q = lambda n, k: E[f"interp|d{d}|{n}|{k}"]
        rms = boot_contrast([q(a, "rms_N") ** 2 for a in arms], coefs, alpha=ALPHA, n=NBOOT // 5, seed=BOOT_SEED + 100)
        pk = boot_contrast([q(a, "peak_ep_N") for a in arms], [2 * c for c in coefs], alpha=ALPHA, n=NBOOT // 5, seed=BOOT_SEED + 101)
        cap = boot_contrast([100 * q(a, "cap_frac") for a in arms], coefs, alpha=ALPHA, n=NBOOT // 5, seed=BOOT_SEED + 102,
                            scale="linear")
        shares = " / ".join(f"{100 * q(a, 'cap_frac').mean():.1f}" for a in arms[:2]) if len(arms) == 2 else "—"
        S[f"phys|{hid}"] = dict(rms_db=rms, peak_db=pk, cap_pp=cap, cap_share_pct={a: float(100 * q(a, "cap_frac").mean()) for a in arms})
        lines.append(f"| {hid} | {ms(d):.0f} ms | {fmt(rms)} | {fmt(pk)} | {shares} | {fmt(cap)} |")
    for n in PRIMARY:
        for d in ALL_D:
            q = lambda k: E[f"interp|d{d}|{n}|{k}"]
            S[f"phys_arm|{n}|{d}"] = dict(rms_N=float(np.sqrt((q("rms_N") ** 2).mean())), rms_passive_N=float(np.sqrt((q("rms_passive_N") ** 2).mean())),
                                         peak_N=float(q("peak_ep_N").mean()), peak_passive_N=float(q("peak_passive_N").mean()),
                                         cap_pct=float(100 * q("cap_frac").mean()))
    hdr = "| arm | " + " | ".join(f"{ms(d):.1f} ms" + (" (stress)" if d == STRESS else "") for d in ALL_D) + " |"
    for title, key, pas, f in (("RMS transmitted force over the scored blocks, pooled over seeds and profiles [N]", "rms_N", "rms_passive_N", "{:.2f}"),
                               ("Mean episode peak transmitted force [N]", "peak_N", "peak_passive_N", "{:.1f}"),
                               ("Scored blocks at the cost cap [%]", "cap_pct", None, "{:.1f}")):
        lines += ["", f"Per arm, interpolation bank: {title}", "", hdr, "|---|" + "---|" * len(ALL_D)]
        for n in PRIMARY:
            lines.append(f"| {NAMES[n]} | " + " | ".join(f.format(S[f'phys_arm|{n}|{d}'][key]) for d in ALL_D) + " |")
        if pas:
            lines.append("| passive mount | " + " | ".join(f.format(S[f'phys_arm|ffnom|{d}'][pas]) for d in ALL_D) + " |")

    # ---- exploratory (95 %, unadjusted) ----
    PAIRS = (("R-F", ("ffrand", "ffnom")), ("R-H", ("hrand", "hnom")), ("Hist-nom", ("hnom", "ffnom")), ("Hist-rand", ("hrand", "ffrand")))
    XARMS = ("hrand", "hnom", "ffrand", "ffnom")
    ex = lambda arrays, coefs, seed: boot_contrast(arrays, coefs, alpha=0.05, n=20_000, seed=seed)
    lines += ["", "## Exploratory (95 % intervals, unadjusted)", "",
              f"Non-inferiority at the stricter {MARGIN_EXPL:g} dB margin (from the primary intervals): "
              + "; ".join(f"{h}: {'yes' if S[h]['result'][2] < MARGIN_EXPL else 'no'}" for h in ("T0-F", "T0-H")), "",
              "### Contrasts at every delay (interpolation bank; 3 ms is outside the training range)", "",
              "| delay | " + " | ".join(p for p, _ in PAIRS) + " | X |", "|---|---|---|---|---|---|"]
    for d in ALL_D:
        row = {p: ex([J(a, d) for a in arms], (1, -1), 52) for p, arms in PAIRS}
        row["X"] = ex([J(a, d) for a in XARMS], (1, -1, -1, 1), 52)
        S[f"expl_delay|{d}"] = row
        lines.append(f"| {ms(d):.1f} ms{' (stress)' if d == STRESS else ''} | " + " | ".join(fmt(row[p]) for p in row) + " |")
    lines += ["", "### By speed band (block speed; interpolation bank: J over the blocks in the band, profiles with any, "
              "bands with fewer than 4 such profiles omitted; above 3000 rpm: the whole extrapolation bank)", "",
              "| delay | band [rpm] | profiles | " + " | ".join(p for p, _ in PAIRS) + " |", "|---|---|---|---|---|---|---|"]
    for d in ALL_D:
        for b, (lo, hi) in enumerate(BANDS):
            Xs = {n: E[f"interp|d{d}|{n}|Jband{b}"] for n in PRIMARY}
            cols = np.all([np.isfinite(X).all(0) for X in Xs.values()], 0)
            if cols.sum() < 4:
                continue
            row = {p: ex([Xs[a][:, cols] for a in arms], (1, -1), 53) for p, arms in PAIRS}
            S[f"expl_band|{d}|{b}"] = dict(profiles=int(cols.sum()), **row)
            lines.append(f"| {ms(d):.1f} ms | {lo}-{hi} | {int(cols.sum())} | " + " | ".join(fmt(row[p]) for p in row) + " |")
        row = {p: ex([J(a, d, "extrap") for a in arms], (1, -1), 53) for p, arms in PAIRS}
        S[f"expl_band|{d}|extrap"] = dict(profiles=nt, **row)
        lines.append(f"| {ms(d):.1f} ms | 3000-4800 (extrapolation) | {nt} | " + " | ".join(fmt(row[p]) for p in row) + " |")
    lines += ["", "### Extrapolation bank and post-switch residual (each hypothesis at its delay)", "",
              "| ID | J extrapolation [dB] | RMS force extrapolation [dB] | post-switch residual, 20 ms ramps, contrast of means [dB] |",
              "|---|---|---|---|"]
    tau = E["sev_tau"]; fast = tau == 0.02
    for hid, arms, coefs, d, kind in HYP:
        row = dict(J_extrap=ex([J(a, d, "extrap") for a in arms], coefs, 55),
                   rms_extrap=ex([E[f"extrap|d{d}|{a}|rms_N"] ** 2 for a in arms], coefs, 54),
                   switch20=boot_contrast([E[f"sev|d{d}|{a}|switch_db"][:, fast] for a in arms], coefs, alpha=0.05, n=20_000,
                                          seed=56, scale="linear"))
        S[f"expl_hyp|{hid}"] = row
        lines.append(f"| {hid} | {fmt(row['J_extrap'])} | {fmt(row['rms_extrap'])} | {fmt(row['switch20'])} |")
    lines += ["", f"### Delay step within an episode (interpolation bank; the delay changes at the start of scored block {K_SW}, "
              f"i.e. episode block {CFG.pre + K_SW}: {(CFG.pre + K_SW) * CFG.ns / CFG.fs:.2f} s after the episode starts, including "
              f"the {CFG.t_warm:g} s warm-up, = {(CFG.pre + K_SW) * CFG.ns / CFG.fs - CFG.t_warm:.2f} s on the profile clock)", "",
              "Excess = 10 log10(mean J after the step / mean J of the same episodes held at the post-step delay throughout).", "",
              "| arm | 0→2 ms: excess 0.5 s / 1 s [dB] | 2→0 ms: excess 0.5 s / 1 s [dB] |", "|---|---|---|"]
    st = lambda n, dd, tag, w: E[f"step|{n}|{dd}|{tag}|w{w}"]
    for n in PRIMARY:
        row = {f"{dd}|w{w}": ex([st(n, dd, "step", w), st(n, dd, "const", w)], (1, -1), 57)
               for dd in (f"0to{D2}", f"{D2}to0") for w in WINDOWS}
        S[f"expl_step|{n}"] = row
        lines.append(f"| {NAMES[n]} | " + " / ".join(fmt(row[f'0to{D2}|w{w}']) for w in WINDOWS) + " | "
                     + " / ".join(fmt(row[f'{D2}to0|w{w}']) for w in WINDOWS) + " |")
    for a, b in (("hrand", "ffrand"), ("hnom", "ffnom")):
        row = {f"{dd}|w{w}": ex([st(a, dd, "step", w), st(a, dd, "const", w), st(b, dd, "step", w), st(b, dd, "const", w)],
                                (1, -1, -1, 1), 58) for dd in (f"0to{D2}", f"{D2}to0") for w in WINDOWS}
        S[f"expl_step_diff|{a}-{b}"] = row
        lines.append(f"| excess {NAMES[a]} - {NAMES[b]} | " + " / ".join(fmt(row[f'0to{D2}|w{w}']) for w in WINDOWS) + " | "
                     + " / ".join(fmt(row[f'{D2}to0|w{w}']) for w in WINDOWS) + " |")
    lines += ["", "### Per controller (interpolation bank unless stated)", "",
              "| controller | J at 0 / 0.5 / 1 / 1.5 / 2 / 3 ms [dB] | J extrap 0 / 2 ms [dB] | seeds above passive power at 0 / 2 / 3 ms "
              "| steady [dB] | post-switch 20 ms ramps [dB] | start-up [dB] | projection/resets |", "|---|---|---|---|---|---|---|---|"]
    for n in LEARNED + REFS:
        above = {d: int((db((E[f"interp|d{d}|{n}|rms_N"] ** 2).mean(1) / (E[f"interp|d{d}|{n}|rms_passive_N"] ** 2).mean(1))
                         > BAND).sum()) for d in (0, D2, STRESS)}
        row = dict(J={d: float(db(J(n, d).mean())) for d in ALL_D}, J_extrap={d: float(db(J(n, d, "extrap").mean())) for d in (0, D2)},
                   per_seed_J_db={d: [float(x) for x in db(J(n, d).mean(1))] for d in (0, D2)}, above_passive=above,
                   steady=float(np.nanmean(E[f"interp|d0|{n}|steady_db"])),
                   switch20=float(np.nanmean(E[f"sev|d0|{n}|switch_db"][:, fast])),
                   startup=float(np.mean(E[f"interp|d0|{n}|startup_db"])),
                   wd=int(sum(np.nansum(E[f"{c}|d{d}|{n}|wd"]) for c in sets for d in ALL_D)))
        S[f"expl|{n}"] = row
        lines.append(f"| {NAMES[n]} | " + " / ".join(f"{v:.2f}" for v in row["J"].values()) + " | "
                     + " / ".join(f"{v:.2f}" for v in row["J_extrap"].values()) + " | " + " / ".join(str(v) for v in above.values())
                     + f" | {row['steady']:.2f} | {row['switch20']:.2f} | {row['startup']:.2f} | {row['wd']} |")
    lines += ["", "### Training wall time (one core, two jobs on a two-core machine; validation scoring separate)", "",
              "| arm | training [min per seed] | validation scoring [min per seed] |", "|---|---|---|"]
    for arm in ("ffrand", "hnom", "hrand"):
        T = [json.load(open(f)) for f in train_records(arm)]
        S[f"time|{arm}"] = dict(train_s=float(np.mean([t["seconds_train"] for t in T])), eval_s=float(np.mean([t["seconds_eval"] for t in T])))
        lines.append(f"| {NAMES[arm]} | {S[f'time|{arm}']['train_s'] / 60:.1f} | {S[f'time|{arm}']['eval_s'] / 60:.1f} |")
    lines.append("\nFixed-step FxLMS: the step re-selected for mean validation cost over the five delays equals plan 3's step, "
                 "so one FxLMS reference is evaluated.")
    json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[lines.index("## Exploratory (95 % intervals, unadjusted)"):]))
