# Development scripts (exploratory, December 2026)

Run from the repository root, e.g. `python3 harmonic/dev/fit_memory.py` (writes `fit_memory.json` in the working
directory). They use training and validation profiles and the already-public severity bank only; no confirmatory bank.

| Script | What it does |
|---|---|
| `attribution.py` | Switch attribution replay: both / order 1 only / order 2 only / neither amplitude switches (archived controllers) |
| `command.py` | Effect of giving PPO the switch command (mode change + timer reset), forcing unchanged |
| `tune_inverse.py` | Grid of estimator time constant and step for the residual-based inverse-model law |
| `imc_quick.py` | Same grid for the internal-model (disturbance-estimate) law |
| `fit_memory.py` | CEM fit of IMC + phase memory on training profiles (result in `fit_memory.json`) |
| `compare_first.py`, `pm_quick.py`, `compare2.py` | Development comparisons against FxLMS, ETS and PPO on validation and the old severity bank |
