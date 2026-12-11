"""Derivative-free tuning (cross-entropy method) and bootstrap confidence intervals."""
import numpy as np


def cem(f, mean, std, lo, hi, pop=64, iters=30, elite=0.2, seed=0, groups=1, callback=None):
    """Minimise f over a box. f maps (pop, groups, D) -> (pop, groups) costs; `groups` independent
    problems are solved in parallel (groups=1 for one shared parameter vector). Returns the best
    point evaluated (the initial mean is evaluated first) and its cost.
    callback(iteration, mean) is called after every update of the sampling distribution."""
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    mean = np.broadcast_to(np.asarray(mean, float), (groups, len(lo))).copy()
    std = np.broadcast_to(np.asarray(std, float), mean.shape).copy()
    best_x, best_f, ne, g = mean.copy(), np.full(groups, np.inf), max(2, int(round(pop * elite))), np.arange(groups)
    for it in range(iters):
        X = np.clip(mean + std * rng.standard_normal((pop, groups, len(lo))), lo, hi)
        X[0] = best_x if it else mean
        c = f(X)
        j = c.argmin(0)
        better = c[j, g] < best_f
        best_f = np.where(better, c[j, g], best_f)
        best_x[better] = X[j, g][better]
        el = np.take_along_axis(X, np.argsort(c, 0)[:ne, :, None], 0)
        mean, std = el.mean(0), el.std(0) + 1e-3 * (hi - lo)
        if callback is not None:
            callback(it, mean)
    return best_x, best_f


def boot_ci(x, n=5000, seed=0):
    """Mean and 95% percentile-bootstrap CI. x is (profiles,) or (seeds, profiles); in the 2-D case
    seeds and profiles are resampled jointly. NaNs are ignored."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    if x.ndim == 1:
        means = np.nanmean(x[rng.integers(len(x), size=(n, len(x)))], 1)
    else:
        S, P = x.shape
        means = np.empty(n)
        for b in range(n):
            means[b] = np.nanmean(x[np.ix_(rng.integers(S, size=S), rng.integers(P, size=P))])
    lo, hi = np.nanpercentile(means, [2.5, 97.5])
    return float(np.nanmean(x)), float(lo), float(hi)


def boot_stat(fn, S, P, n=5000, seed=0):
    """95% percentile-bootstrap CI of fn(seed_idx, profile_idx), resampling seeds and profiles jointly.
    Returns (point estimate on the full data, lo, hi)."""
    rng = np.random.default_rng(seed)
    v = np.array([fn(rng.integers(S, size=S), rng.integers(P, size=P)) for _ in range(n)])
    lo, hi = np.nanpercentile(v, [2.5, 97.5])
    return float(fn(np.arange(S), np.arange(P))), float(lo), float(hi)


def _weights(rng, n, size):
    """Bootstrap weights: counts of a resample of size n, divided by n (shape (size, n))."""
    return rng.multinomial(n, np.full(n, 1.0 / n), size=size) / n


def boot_mean(X, n=100_000, alpha=0.05, seed=0, chunk=20_000):
    """Mean of X (seeds, profiles) and its percentile-bootstrap interval, seeds and profiles resampled jointly."""
    X = np.asarray(X, float)
    rng, v = np.random.default_rng(seed), []
    for c in range(0, n, chunk):
        m = min(chunk, n - c)
        v.append(np.einsum("bs,sk,bk->b", _weights(rng, X.shape[0], m), X, _weights(rng, X.shape[1], m)))
    v = np.concatenate(v)
    return float(X.mean()), float(np.percentile(v, 50 * alpha)), float(np.percentile(v, 100 - 50 * alpha)), v


def boot_ratio_db(X, Y, n=100_000, alpha=0.05, seed=0, chunk=20_000, batches=10):
    """Paired cost ratio 10 log10(mean X / mean Y) for X, Y (seeds, profiles) on the same profiles: profiles are
    resampled jointly for X and Y, seeds independently. Returns (point, lo, hi, mc_se_lo, mc_se_hi), where the
    Monte Carlo standard errors of the endpoints are batch-means estimates over `batches` equal batches."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    assert X.shape[1] == Y.shape[1]
    rng, v = np.random.default_rng(seed), []
    for c in range(0, n, chunk):
        m = min(chunk, n - c)
        P = _weights(rng, X.shape[1], m)
        mx = np.einsum("bs,sk,bk->b", _weights(rng, X.shape[0], m), X, P)
        my = np.einsum("bs,sk,bk->b", _weights(rng, Y.shape[0], m), Y, P)
        v.append(10 * np.log10(mx / my))
    v = np.concatenate(v)
    q = (50 * alpha, 100 - 50 * alpha)
    lo, hi = np.percentile(v, q)
    bq = np.array([np.percentile(b, q) for b in np.array_split(v, batches)])
    se = bq.std(0, ddof=1) / np.sqrt(batches)
    return float(10 * np.log10(X.mean() / Y.mean())), float(lo), float(hi), float(se[0]), float(se[1])
