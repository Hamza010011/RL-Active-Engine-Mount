# Reinforcement learning for an active engine mount

Code, stored results and figure generation for the project report **Reinforcement Learning for an Active Engine
Mount: Training under hidden actuator delay, PPO versus REINFORCE, and how the evaluation can mislead**
(Hamza Boutera, INF8250AE, Fall 2026). The report is [`Boutera_RL_project_report.pdf`](Boutera_RL_project_report.pdf), in the
repository's top folder (submitted alongside the code package).

- the simulator of the active engine mount (`mount/`, `harmonic/`);
- the experiments of every stage: training, evaluation and analysis code, configurations, tests, stored results;
- the generation of the report's figures (`report_figures/`).

Read [`START_HERE.md`](START_HERE.md) first, then [`README_CODE.md`](README_CODE.md) for the full guide: setup,
checks, the map from the report's sections, tables and figures to code and results, and how to run the experiments.

```bash
python -m venv .venv && source .venv/bin/activate        # Python 3.13; Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q tests ext5/tests ext6/tests ext7/tests ext8/tests ext9/tests ext10/tests   # 76 tests, ~2 min
python report_figures/make_all_figures.py --numeric-only                                        # the report's 6 figures
python tools/assemble_data.py                     # with the stored data in place: must end with "ASSEMBLY: COMPLETE"
```
