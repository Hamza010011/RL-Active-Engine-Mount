# Plan 6: development-test limitation and added learning test (5 December 2026, after the evaluation)

`ext6/tests/test_ext6.py::test_final_checkpoint_and_determinism` trains for 6,000 interactions, one rollout. The
learner anneals its learning rate before each update (`agent.anneal(n / steps)`), so that single update runs at
learning rate zero: the test compared two unchanged initial actors. It did not show that learning changes the policy,
that the returned policy is a changed final one, or that optimisation is reproducible.

`ext6/tests/test_ext6_learning.py` (new; `ext6/tests/` is outside the hashed `CODE_FILES`, so the frozen and corrected
code hashes are unchanged) trains FR and HR for 12,000 interactions (two rollouts; one update at learning rate
lr0/2) with the development seed 990602, twice each, and asserts that the actor changed, including its zero-initialised
output layer, and that the two runs agree exactly. It passes (11.6 s). `dev_learning_test_check.txt` records the
direct check: maximum absolute actor change 0 after 6,000 interactions and 4.6e-2 after 12,000.

This concerns development checks only. No training run, evaluation, analysis output or reported result changes, and
the report claims evaluation reproducibility from saved policies, not deterministic retraining of the 40 runs.
