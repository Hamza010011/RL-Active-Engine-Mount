# Code for the report "Reinforcement learning for an active engine mount"

Hamza Boutera, INF8250AE, Fall 2026. Start with `START_HERE.md` and the report
(`Boutera_RL_project_report.pdf`, submitted with this package).

This package (`Boutera_RL_project_code.zip`) holds the code behind the report's experiments and figures:
- **the simulator** of the active engine mount (`mount/`, with the harmonic control interface in `harmonic/`);
- **the experiments** of every stage: training, evaluation and analysis code, configurations, tests, the result
  summaries and the training records;
- **the generation of the report's figures** (`report_figures/`), with the reference images and plotted data used to
  check them.

The stored trained policies and evaluation arrays come in seven separate data archives (Section 4). The project's
public GitHub repository (linked in the report) holds the same files, with the contents of the data archives already in
place. All paths below are relative to this folder (`rl-active-mount/`, or the repository's top folder). Section, table
and figure numbers are those of the report.

## 1. Setup

Python 3.13 was used. `requirements.txt` pins the exact package versions:

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # numpy, scipy, matplotlib, pillow, pytest
```

Everything runs on the CPU with NumPy. PPO, SAC, TD3 and REINFORCE are implemented in NumPy (`mount/rl.py`,
`harmonic/ppo.py`, `harmonic/sac.py`, `harmonic/td3.py`, `ext7/reinforce.py`); no deep-learning framework is needed.
The shell scripts (`*.sh`) need bash (on Windows: Git Bash or WSL, or run the Python commands they contain). The
archive stores them as executable; if your unzip tool drops that, run `find . -name '*.sh' -exec chmod +x {} +`.

## 2. Quick checks (this package alone)

```bash
python -m pytest -q tests ext5/tests ext6/tests ext7/tests ext8/tests ext9/tests ext10/tests   # 76 tests, ~2 min
python report_figures/make_all_figures.py --numeric-only                                        # the 6 figures, ~15 s
```

`make_all_figures.py` rebuilds Figures 1–5 and A.1 into `report_figures/out/` and runs two checks:
- **Numerical reproduction** (the portable check). `report_figures/figdata.py` records what each figure plots (lines,
  points, areas, bars, texts, in data coordinates) and compares it with `report_figures/reference/data/` within a
  relative tolerance of 1e-9. This does not depend on fonts or the renderer and should pass on any machine.
- **Pixel reproduction.** Each PNG is compared with the archived reference image in `report_figures/reference/`.
  Pixels depend on matplotlib, FreeType and the fonts, so they match only in an environment like the original one
  (`report_figures/reference/ENVIRONMENT.json`); elsewhere, expect pixel differences.

With `--numeric-only`, pixel differences are reported but do not fail the run (exit status 0 if the numerical check
passes, 1 if it fails). Without it, the exit status is 2 when only pixels differ. Nothing outside
`report_figures/out/` is written.

| Figure | File | Data |
|---|---|---|
| 1 (two-mass model) | `fig_mount` | none (diagram) |
| 2 (decision loop) | `fig_loop` | none (diagram) |
| 3 (Stage 5 robustness) | `fig_robustness` | `results_ext6/eval/eval_interp.npz`, or its extract `report_figures/data/fig3_stage5_power.npz` |
| 4 (PPO versus REINFORCE) | `fig_reinforce` | `results_ext7/summary.json` |
| 5 (learning curves) | `fig_learning` | `results_ext8/summary.json` |
| A.1 (model calculations) | `figA_physics` | `mount/config.py`, `mount/plant.py` |

All six are drawn by `report_figures/draw_figures.py`. Figure 3 plots one quantity of the Stage 5 evaluation file
`results_ext6/eval/eval_interp.npz` (in the data archives). The 56 arrays it reads are also stored unchanged, under the
same keys, in `report_figures/data/fig3_stage5_power.npz`, so the figures need no data archive; the script reads the
full file when it is present and the extract otherwise, and the figure is identical either way.
`python report_figures/extract_fig3_data.py --check` verifies the extract against the full file.

Colours: the learned configurations keep one colour each across figures (Okabe–Ito: F0 `#D55E00`, FR `#0072B2`, H0
`#E69F00`, HR `#009E73`; RE0 `#6A51A3`, RER `#CC79A7`), each with its own marker and line style. The orange has low
contrast against white, which is why every line also carries a marker and a legend entry.

## 3. Map of the code

| Part | Code |
|---|---|
| Simulator: two-mass mount, actuator, disturbance profiles, sensor noise, FxLMS and its watchdog | `mount/` (`config.py`, `plant.py`, `profiles.py`, `sim.py`, `analysis.py`) |
| Direct harmonic control: observations, actions, cost, estimator, IMC + memory | `harmonic/policy.py`, `harmonic/direct.py` |
| Learners | `mount/rl.py` (Stage 1), `harmonic/ppo.py`, `harmonic/sac.py`, `harmonic/td3.py`, `ext7/reinforce.py` |
| Delay randomisation and decision history | `ext5/env.py` |
| Statistics (bootstrap, crossed bootstrap) | `mount/analysis.py`, `scripts/bootdiff.py`, `ext5/stats.py` |
| Shared settings | `mount/config.py`, `scripts/common.py`, `ext6/config6.py`, `ext7/config7.py` |
| Data assembly; replay of the evaluations; values no summary prints | `tools/assemble_data.py`, `tools/replay_evaluations.py`, `tools/derived_results.py` |

| Report | Stage or extension | Code | Results |
|---|---|---|---|
| Section 3; App. A–B | model and baselines | `mount/`; `scripts/01_plant.py`, `02_baselines.py` | `results/plant.json`, `results/baselines.json` |
| Section 4 | Stage 1 (PPO supervising the FxLMS step size) | `mount/env.py`, `mount/rl.py`, `scripts/01_plant.py` to `05_evaluate.py`, `11_arms.py` | `results/` (`summary.json`, `fresh/`, `fresh2/`), `results_published/` |
| Sections 3–4 | Stage 2 (direct control) | `harmonic/` (`train_arms.py`, `select_hp.py`, `fresh3.py`, `train_matched.py`, `eval_matched.py`) | `results_ext/` (`fresh3/`, `pilot/`, `tune/`, `matched/`) |
| Section 4 | Stage 3 (PPO, SAC, TD3 at about 0.5M) | `harmonic/train_sac.py`, `train_td3.py`, `select_hp_sac.py`, `fresh4.py` | `results_sac/` |
| Sections 6, 8; Table 4 | Stage 4 (separately tuned designs) | `ext5/` (`train.py`, `select.py`, `references.py`, `fresh5.py`) | `results_ext5/` |
| Sections 5–6, 8; Tables 2, 4; Figure 3 | Stage 5 (controlled 2 × 2) | `ext6/` (`config6.py`, `train.py`, `evaluate.py`, `analyze.py`) | `results_ext6/` (`eval/summary.md`, `summary.json`, `train/`, `DEVIATIONS.md`, `correction/`) |
| Section 7; Table 3; Figure 4 | Extension R: PPO versus REINFORCE (exploratory) | `ext7/` | `results_ext7/` |
| Section 7; Figure 5 | Extension L: learning curves (exploratory) | `ext8/` | `results_ext8/` |
| Sections 4, 6 | start-up check (exploratory) | `ext9/startup9.py` | `results_ext9/` |
| Section 6 | Extension D: hidden delay changes within an episode | `ext10/` | `results_ext10/` |

Tables: Table 1 from `harmonic/policy.py`, `harmonic/direct.py` and `mount/config.py`; Table 2 from
`results_ext6/eval/summary.md` ("Primary", written by `ext6/analyze.py`); Table 3 from `results_ext7/summary.md`
(section 5); Table 4 from `results_ext6/eval/summary.json` (Stage 5) and `results_ext5/fresh5/eval.npz` (Stage 4);
Table B.1 from `results/hp_ppo.json` and `results_ext/tune/selected_hp.json`; Tables C.1–C.2 from the settings files
above. The few values that no stored summary prints verbatim (the Stage 4 row of Table 4, the 504,000-interaction
rerun in Table C.2 and the RMS forces in Section 4) are recomputed from the stored arrays by
`tools/derived_results.py`.
The extension folders (`results_ext7/` to `results_ext10/`) each have a `README.md` with findings and limits;
the `DEVIATIONS.md` files (Stage 5 and the extensions) record deviations and corrections, and `results_ext6/correction/`
holds the Stage 5 analysis script before and after its one correction.

## 4. Stored results: the data archives

**What they hold.** The stored trained policies and evaluation arrays of Stages 1–5 and the extensions (597 `.npz`
files, 159 MiB), in seven independent archives below 25 MiB each (`Boutera_RL_project_data_01.zip` to `_07.zip`, each
a complete ZIP):
- 01–05: the stored arrays and trained policies (596 files);
- 06–07: the Stage 5 evaluation file `results_ext6/eval/eval_interp.npz`, which at 47,721,049 bytes exceeds the
  archive limit. It is shipped as two parts in `data_parts/eval_interp/`, each a valid `.npz` holding a subset of
  its 1,434 arrays, and `tools/assemble_data.py` rebuilds the original file byte for byte.

**What needs them.** Without the data archives, this package runs the tests, the figures, the training of every stage
and `ext10/analyze10.py`. Everything that reads stored policies or arrays needs them: the analyses `ext6/analyze.py`,
`ext7/analyze7.py`, `ext7/posthoc7.py` and `ext8/analyze8.py`; the check `ext10/dev10.py`; `tools/derived_results.py`;
and the replays of the evaluations (Section 5).

**Assembly.** Unpack the code package and all seven data archives into the same folder; they share the top folder
`rl-active-mount/` and no file occurs twice. Then rebuild:

```bash
mkdir project && cd project                     # put the eight ZIPs here
unzip -q Boutera_RL_project_code.zip
for z in Boutera_RL_project_data_0*.zip; do unzip -q "$z"; done     # Windows: extract each ZIP into this same folder
cd rl-active-mount
python tools/assemble_data.py                   # must end with "ASSEMBLY: COMPLETE"
```

In a clone of the GitHub repository the archives' contents are already in place: run only the last command, from the
repository's top folder.

`tools/assemble_data.py` rebuilds `results_ext6/eval/eval_interp.npz` and checks its SHA-256 against the one the
Stage 5 evaluation recorded (`results_ext6/eval/eval_interp.json`). It writes only that one file. Afterwards
`data_parts/` may be deleted.

**Then work in a copy.** The analyses below rewrite stored summaries, and `ext10/dev10.py` rewrites
`results_ext10/dev_checks.json`. Keep the assembled folder as submitted:

```bash
cd .. && cp -r rl-active-mount rl-active-mount-run && cd rl-active-mount-run     # a clone: use its folder name
```

## 5. Running the experiments

### Training (this package alone)

Training scripts write into the `results*/` folders, so run them in a copy of this folder to keep the stored
records. Training is deterministic for a given seed on the same software: the 20 reruns of Extension L reproduced
their stored final policies exactly.

| Stage | Command | Time |
|---|---|---|
| Stage 1 (with model and baselines) | from `scripts/`: `python 01_plant.py`; `python 02_baselines.py`; `python 03_rl.py tune ppo` (likewise `td3`, `sac`); `python 03_rl.py train ppo` (likewise `sac`, `td3`; `--seeds 0-9` by default); `python 04_oracle.py`; `python 05_evaluate.py`; `python 11_arms.py ets_hist` (likewise `hist`, `residual`, `matched`). `MOUNT_QUICK=1` gives a short smoke run; `MOUNT_RES=<folder>` writes the results elsewhere | several hours on 2 cores (smoke run of the first three steps about 2 min) |
| Stage 2 | tuning: one `results_ext/tune/run_one.sh <arm> <lr> <std0> <seed>` per line of `results_ext/tune/jobs*.txt`, then `python harmonic/select_hp.py`; final runs `results_ext/pilot/run_pilot.sh` | several hours |
| Stage 2, budget-matched rerun | `python harmonic/train_matched.py modelfree --seeds 0-9`, then `python harmonic/eval_matched.py` | |
| Stage 3 | `results_sac/run_tune*.sh`, `results_sac/run_final.sh ppo` (likewise `sac`, `td3`) | several hours |
| Stage 4 | `results_ext5/run_tune.sh`, `results_ext5/run_final.sh ffrand` (likewise `hnom`, `hrand`) | several hours |
| Stage 5 | `python ext6/train.py --dev --out ../stage5_retrain --steps 3000000 --seeds 6100,6101,6102,6103,6104,6105,6106,6107,6108,6109 --worker A` (and `--worker B` with the same arguments on a second core; `--arms F0,FR,H0,HR` by default) | 40 runs, 7–17 min each |
| Stage 5, short run | `python ext6/train.py --dev --out ../stage5_dev --steps 12000 --arms FR --worker A` | seconds |
| Extension R, short run | `python ext7/train7.py --stage final --dev --out ../ext7_dev --steps 12000 --seeds 7999` | seconds |
| Extension D, short run | `python ext10/train10.py --dev --out ../ext10_dev --steps 18000 --seeds 992402` | seconds |

`--dev` runs the training code of the study with the budget and seeds given on the command line and writes to a
separate folder; without it, these scripts refuse to write into the stored results. The evaluation scripts of each
stage and extension (`harmonic/fresh3.py`, `harmonic/fresh4.py`, `ext5/fresh5.py`, `ext6/evaluate.py`,
`ext7/evaluate7.py`, `ext8/evaluate8.py`, `ext9/startup9.py`, `ext10/evaluate10.py`) evaluate their test bank once and
refuse to run again; `tools/replay_evaluations.py` reruns them from the stored policies (below).

### Analyses of the stored results (assembled copy)

Each command rewrites its summary from the stored arrays; the result is byte-identical to the stored one.

```bash
python ext6/analyze.py      # Stage 5 (Tables 2, 4)  -> results_ext6/eval/summary.md, summary.json
python ext7/analyze7.py     # Extension R (Table 3)   -> results_ext7/summary.md, summary.json
python ext7/posthoc7.py     # Extension R, post hoc   -> results_ext7/posthoc.md
python ext8/analyze8.py     # Extension L             -> results_ext8/summary.md, summary.json
python ext10/analyze10.py   # Extension D             -> results_ext10/summary.md, summary.json
python tools/derived_results.py   # values no summary prints: 23 of 23 must equal the report (reads only)
```

### Replaying the evaluations (assembled copy)

`tools/replay_evaluations.py` reruns the evaluation of each stage and extension with the stored trained controllers,
on the same test banks (same seeds), with the stage's own evaluation code (the evaluation functions of
`harmonic/fresh3.py`, `harmonic/fresh4.py`, `ext5/fresh5.py`, `ext6/evaluate.py`, `ext7/evaluate7.py`,
`ext9/startup9.py` and `ext10/evaluate10.py`, and the evaluation loop of the Stage 1 scripts). It writes the arrays to
`replay_out/` and compares each one with the stored result; it changes no stored file.

| Evaluation | Command | Time | Expected result |
|---|---|---|---|
| Stage 1, first fresh bank | `python tools/replay_evaluations.py stage1a` | 0.6 min | 216 of 216 arrays identical to `results/fresh/eval.npz` |
| Stage 1, second fresh bank | `python tools/replay_evaluations.py stage1b` | 0.9 min | 252 of 252 arrays identical to `results/fresh2/eval.npz` |
| Stage 2 | `python tools/replay_evaluations.py stage2` | 1.5 min | 361 of 361 arrays identical to `results_ext/fresh3/eval.npz` |
| Stage 3 | `python tools/replay_evaluations.py stage3` | 2.3 min | 491 of 491 arrays identical to `results_sac/fresh4/eval.npz` |
| Stage 4 | `python tools/replay_evaluations.py stage4` | 11 min | 2,999 of 2,999 arrays identical to `results_ext5/fresh5/eval.npz` |
| Stage 5, interpolation bank | `python tools/replay_evaluations.py stage5-interp` | 3.4 min | 1,434 of 1,434 arrays identical to `results_ext6/eval/eval_interp.npz` |
| Stage 5, extrapolation and severity banks | `python tools/replay_evaluations.py stage5-extsev` | 6.4 min | 1,651 of 1,651 arrays identical to `results_ext6/eval/eval_extsev.npz` |
| Extension R | `python tools/replay_evaluations.py reinforce` | 0.8 min | 225 of 225 arrays identical to `results_ext7/eval/eval_interp_re.npz` |
| Extension L | `python tools/replay_evaluations.py curves` | 1.8 min | 507 of 507 arrays identical to `results_ext8/eval/eval_curves.npz` |
| start-up check | `python tools/replay_evaluations.py startup` | 1.5 min | 1,001 of 1,001 arrays identical to `results_ext9/eval.npz` |
| Extension D | `python tools/replay_evaluations.py delay-change` | 0.4 min | 99 of 99 arrays identical to `results_ext10/eval/eval.npz` |

`python tools/replay_evaluations.py all` runs all eleven in order (about 30 min on one core); the exit status is 0 if
every array is identical. The analyses above start from these stored arrays.

## 6. What was checked (11 December 2026)

From a fresh unpack of this package alone: all 76 tests passed; `report_figures/make_all_figures.py` reproduced 6 of
6 figures numerically and 6 of 6 pixel for pixel, with Figure 3 drawn from the extract; the short training runs of
Stage 5, Extension R and Extension D completed; the first Stage 1 steps (`01_plant.py`, `02_baselines.py`,
`03_rl.py tune ppo`, `03_rl.py train ppo --seeds 0-0`) completed in a smoke run; `ext10/analyze10.py` passed.

From a fresh unpack of this package and the seven data archives, assembled as in Section 4:
- `tools/assemble_data.py`: `eval_interp.npz` rebuilt with the recorded SHA-256.
- In a copy: the five analyses rewrote nine summary files, all byte-identical to the stored ones; `dev10.py`
  reproduced its checks; the Figure 3 extract matched the full file.
- `tools/derived_results.py`: 23 of 23 values equal the report.
- `tools/replay_evaluations.py`: every stored evaluation array of Stages 1–5 and the extensions reproduced exactly
  (216, 252, 361, 491, 2,999, 1,434, 1,651, 225, 507, 1,001 and 99 arrays).
- Afterwards the assembled folder itself still passed `tools/assemble_data.py`, unchanged.
