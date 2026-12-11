# Start here

This folder is the code for the project report

> **Reinforcement Learning for an Active Engine Mount: Training under hidden actuator delay, PPO versus REINFORCE,
> and how the evaluation can mislead.** Hamza Boutera, INF8250AE, Fall 2026.


Quick check, from this folder, after `pip install -r requirements.txt` (about 2 minutes):

```bash
python -m pytest -q tests ext5/tests ext6/tests ext7/tests ext8/tests ext9/tests ext10/tests   # 76 tests
python report_figures/make_all_figures.py --numeric-only                                        # the report's 6 figures
```

The stored trained policies and evaluation arrays come separately, in seven data archives
(`Boutera_RL_project_data_01.zip` to `_07.zip`). Unpack them into the same folder as this package, then run
`python tools/assemble_data.py`; in a clone of the project's GitHub repository they are already in place, so run only
that command. They are needed for the analyses of the stored results and for `tools/replay_evaluations.py`, which
reruns the evaluation of every stage and extension from the stored policies (`README_CODE.md`, Sections 4–5).
