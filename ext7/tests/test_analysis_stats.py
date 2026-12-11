"""Tests of the exact tests in ext7/analyze7.py (extracted from the script without running it)."""
import ast, itertools, math, os
import numpy as np
SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analyze7.py")
tree = ast.parse(open(SRC).read())
ns = {"np": np, "itertools": itertools, "math": math}
exec(compile(ast.Module([n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("signflip_p", "mcnemar_p")],
                        type_ignores=[]), SRC, "exec"), ns)
signflip_p, mcnemar_p = ns["signflip_p"], ns["mcnemar_p"]


def test_signflip_exact_values():
    assert signflip_p(np.ones(10)) == 2 / 1024                     # only the all-plus and all-minus patterns reach it
    assert signflip_p(np.zeros(10)) == 1.0
    rng = np.random.default_rng(0)
    d = rng.normal(size=6)
    brute = np.mean([abs(np.mean(np.array(s) * d)) >= abs(d.mean()) - 1e-12 for s in itertools.product((1, -1), repeat=6)])
    assert signflip_p(d) == brute


def test_mcnemar_exact_values():
    f = lambda *x: np.array(x, bool)
    p, b, c = mcnemar_p(f(1, 1, 1, 1, 0, 0), f(0, 0, 0, 0, 0, 0))
    assert (b, c) == (4, 0) and abs(p - 0.125) < 1e-15          # 2 x (1/2)^4
    assert mcnemar_p(f(1, 0), f(0, 1))[0] == 1.0
    assert mcnemar_p(f(1, 1, 0), f(1, 1, 0))[0] == 1.0             # no discordant pairs
    p, b, c = mcnemar_p(f(*([1] * 7 + [0] * 3)), f(*([0] * 6 + [1] + [0] * 3)))
    assert (b, c) == (6, 0) and abs(p - 2 / 64) < 1e-15
