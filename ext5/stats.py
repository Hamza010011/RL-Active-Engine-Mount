"""Bootstrap for plan-5 contrasts of ratios of mean costs (dB), including the 2 x 2 interaction.

contrast = sum_g coef_g * 10 log10(mean X_g)  (scale="db")  or  sum_g coef_g * mean X_g  (scale="linear"),
X_g (seeds, profiles) on the SAME profiles. Percentile bootstrap; profiles resampled jointly for every array.
Seeds (rows):
  seeds="paired" (plan 5, default): row s is training seed s in every array (the arms share training profiles and
    noise by seed), so ONE draw of seed IDs is applied to every multi-seed array; a deterministic controller (one row)
    keeps its row. Every multi-seed array must have the same number of rows.
  seeds="independent": seeds resampled independently per array. With two arrays and coefs (+1, -1) this draws exactly
    as harmonic.fresh3.boot(X, Y, 'ratio') and returns the same interval (tested).
Every value must be finite (and positive on the dB scale); asserted, never skipped."""
import numpy as np
from mount.opt import _weights


def boot_contrast(arrays, coefs, alpha=0.05, n=100_000, seed=0, chunk=20_000, batches=10, seeds="paired", scale="db"):
    """Returns (point, lo, hi, mc_se_lo, mc_se_hi)."""
    assert seeds in ("paired", "independent") and scale in ("db", "linear")
    arrays = [np.asarray(X, float) for X in arrays]
    K = arrays[0].shape[1]
    assert all(X.ndim == 2 and X.shape[1] == K for X in arrays), "same profiles for every array"
    assert all(np.isfinite(X).all() for X in arrays), "every value finite"
    assert scale == "linear" or all((X > 0).all() for X in arrays), "every value positive on the dB scale"
    nseed = {X.shape[0] for X in arrays if X.shape[0] > 1}
    assert seeds == "independent" or len(nseed) <= 1, "paired seeds: every multi-seed array needs the same seed IDs"
    S = next(iter(nseed)) if nseed else 1
    f = (lambda mu: 10 * np.log10(mu)) if scale == "db" else (lambda mu: mu)
    rng, v = np.random.default_rng(seed), []
    for c in range(0, n, chunk):
        m = min(chunk, n - c)
        P = _weights(rng, K, m)
        if seeds == "paired":
            Ws = _weights(rng, S, m)
            W = [Ws if X.shape[0] > 1 else np.ones((m, 1)) for X in arrays]
        else:
            W = [_weights(rng, X.shape[0], m) for X in arrays]
        means = [np.einsum("bs,sk,bk->b", w, X, P) for w, X in zip(W, arrays)]   # weights sum to 1 in s and k
        v.append(sum(cf * f(mu) for cf, mu in zip(coefs, means)))
    v = np.concatenate(v)
    q = (50 * alpha, 100 - 50 * alpha)
    lo, hi = np.percentile(v, q)
    se = np.array([np.percentile(b, q) for b in np.array_split(v, batches)]).std(0, ddof=1) / np.sqrt(batches)
    pt = sum(cf * f(X.mean()) for cf, X in zip(coefs, arrays))
    return float(pt), float(lo), float(hi), float(se[0]), float(se[1])
