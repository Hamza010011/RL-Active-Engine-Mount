"""Paired-difference bootstrap used by the report scripts (06, 10). Kept outside mount/ so that the code hashed in
ANALYSIS_PLAN.md (mount/*.py, scripts/common.py, scripts/08_fresh_test.py) is unchanged since the confirmatory evaluation."""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mount.opt import _weights                                    # noqa: E402


def boot_diff(X, Y, n=100_000, alpha=0.05, seed=1, chunk=20_000):
    """Paired difference nanmean(X) - nanmean(Y) for X, Y (seeds, profiles) on the same profiles (NaN = metric
    undefined for that profile): profiles resampled jointly, seeds independently. Returns (point, lo, hi)."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    fx, fy = np.isfinite(X), np.isfinite(Y)
    X0, Y0 = np.where(fx, X, 0.0), np.where(fy, Y, 0.0)
    rng, v = np.random.default_rng(seed), []
    for c in range(0, n, chunk):
        m = min(chunk, n - c)
        P, Wx, Wy = _weights(rng, X.shape[1], m), _weights(rng, X.shape[0], m), _weights(rng, Y.shape[0], m)
        mx = np.einsum("bs,sk,bk->b", Wx, X0, P) / np.einsum("bs,sk,bk->b", Wx, fx.astype(float), P)
        my = np.einsum("bs,sk,bk->b", Wy, Y0, P) / np.einsum("bs,sk,bk->b", Wy, fy.astype(float), P)
        v.append(mx - my)
    v = np.concatenate(v)
    return float(np.nanmean(X) - np.nanmean(Y)), float(np.nanpercentile(v, 50 * alpha)), float(np.nanpercentile(v, 100 - 50 * alpha))
