"""Monte Carlo convergence diagnostics.

* ``running_estimate``: the sample mean at increasing path counts with its standard error
  s / sqrt(n) and a normal confidence interval. The error shrinks like 1 / sqrt(n) *in
  expectation*; any single sequence need not converge monotonically.
* ``quantile_ci``: a distribution-free confidence interval for a quantile from order
  statistics (the number of samples below the true q-quantile is Binomial(n, q)).
* ``batch_means_se``: standard error of the mean from batch means - robust when samples are
  not independent (e.g. antithetic pairs or block-bootstrap paths).
* ``seed_stability``: the spread of an estimator across seeds at several path counts.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from scipy import stats


def running_estimate(samples, checkpoints: Sequence[int] | None = None, level: float = 0.95) -> pd.DataFrame:
    x = np.asarray(samples, dtype=float)
    if x.ndim != 1 or len(x) < 2:
        raise ValueError("need a one-dimensional sample of at least two values")
    if checkpoints is None:
        checkpoints = sorted({int(v) for v in np.unique(np.geomspace(2, len(x), 12).astype(int))})
    z = stats.norm.ppf(0.5 + level / 2)
    rows = []
    for n in checkpoints:
        if not 2 <= n <= len(x):
            raise ValueError(f"checkpoint {n} outside [2, {len(x)}]")
        s = x[:n]
        mean, se = s.mean(), s.std(ddof=1) / np.sqrt(n)
        rows.append({"n": n, "estimate": mean, "se": se, "ci_low": mean - z * se, "ci_high": mean + z * se})
    return pd.DataFrame(rows)


def quantile_ci(samples, q: float, level: float = 0.95) -> tuple:
    """(estimate, low, high) for the q-quantile; order-statistic (binomial) interval."""
    x = np.sort(np.asarray(samples, dtype=float))
    n = len(x)
    if not 0 < q < 1 or n < 2:
        raise ValueError("q must be in (0, 1) and the sample needs at least two values")
    est = float(np.quantile(x, q))
    a = (1 - level) / 2
    lo = int(stats.binom.ppf(a, n, q))
    hi = int(stats.binom.ppf(1 - a, n, q))
    return est, float(x[max(lo - 1, 0)]), float(x[min(hi, n - 1)])


def batch_means_se(samples, n_batches: int = 20) -> float:
    x = np.asarray(samples, dtype=float)
    if len(x) < 2 * n_batches:
        raise ValueError("need at least two samples per batch")
    m = len(x) // n_batches
    means = x[: m * n_batches].reshape(n_batches, m).mean(axis=1)
    return float(means.std(ddof=1) / np.sqrt(n_batches))


def seed_stability(estimator: Callable[[int, int], float], seeds: Sequence[int], n_values: Sequence[int]) -> pd.DataFrame:
    """estimator(seed, n) -> float; mean and standard deviation across seeds for each n."""
    rows = []
    for n in n_values:
        vals = np.array([estimator(s, n) for s in seeds], dtype=float)
        rows.append({"n": n, "mean": vals.mean(), "std_across_seeds": vals.std(ddof=1), "seeds": len(seeds)})
    return pd.DataFrame(rows)
