"""Block bootstrap for time-series performance statistics.

Resampling individual returns i.i.d. destroys autocorrelation and
volatility clustering, which makes confidence intervals for drawdown and
Sharpe too narrow. Block bootstraps resample *consecutive* blocks:

* moving block bootstrap (Kunsch 1989): fixed block length, blocks start
  uniformly at random, concatenated and truncated to the original length.
* stationary bootstrap (Politis & Romano 1994): geometric block lengths
  with mean ``block_len`` and circular wrap-around; the resampled series is
  itself stationary.

Default block length: ceil(n ** (1/3)), the usual rate-optimal order.
Confidence intervals are percentile intervals.
"""

import numpy as np
import pandas as pd


def default_block_length(n):
    return int(np.ceil(n ** (1 / 3)))


def iid_indices(n, rng):
    return rng.integers(0, n, n)


def moving_block_indices(n, block_len, rng):
    if not 1 <= block_len <= n:
        raise ValueError("block_len must be in [1, n]")
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, n - block_len + 1, n_blocks)
    idx = (starts[:, None] + np.arange(block_len)[None, :]).ravel()
    return idx[:n]


def stationary_indices(n, mean_block_len, rng):
    p = 1.0 / mean_block_len
    idx = np.empty(n, dtype=np.int64)
    idx[0] = rng.integers(0, n)
    new_block = rng.random(n) < p
    starts = rng.integers(0, n, n)
    for i in range(1, n):
        idx[i] = starts[i] if new_block[i] else (idx[i - 1] + 1) % n
    return idx


def stationary_indices_vectorized(n, mean_block_len, rng):
    """Same output as ``stationary_indices`` for the same ``rng`` state, without a Python loop.

    It consumes the identical random draws in the identical order; position i continues the
    block that started at the last block start j <= i: index = (start_j + i - j) mod n."""
    p = 1.0 / mean_block_len
    first = rng.integers(0, n)
    new_block = rng.random(n) < p
    starts = rng.integers(0, n, n)
    pos = np.arange(n)
    is_start = new_block.copy()
    is_start[0] = True
    last = np.maximum.accumulate(np.where(is_start, pos, 0))
    base = np.where(last == 0, first, starts[last])
    return ((base + pos - last) % n).astype(np.int64)


def resample(returns, method="stationary", block_len=None, n_boot=1000, seed=0):
    """Yield ``n_boot`` resampled return arrays."""
    r = np.asarray(returns, dtype=float)
    n = len(r)
    block_len = block_len or default_block_length(n)
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        if method == "iid":
            idx = iid_indices(n, rng)
        elif method == "moving":
            idx = moving_block_indices(n, block_len, rng)
        elif method == "stationary":
            idx = stationary_indices(n, block_len, rng)
        else:
            raise ValueError(f"unknown method {method!r}")
        yield r[idx]


def bootstrap_metrics(returns, metrics: dict, method="stationary", block_len=None,
                      n_boot=1000, ci=0.95, seed=0) -> pd.DataFrame:
    """Point estimate and percentile CI for each metric(returns) -> float."""
    r = pd.Series(returns).dropna().to_numpy()
    draws = {k: [] for k in metrics}
    for sample in resample(r, method, block_len, n_boot, seed):
        for k, fn in metrics.items():
            draws[k].append(fn(sample))
    lo, hi = (1 - ci) / 2, 1 - (1 - ci) / 2
    rows = {}
    for k, fn in metrics.items():
        d = np.asarray(draws[k], dtype=float)
        d = d[np.isfinite(d)]
        rows[k] = {"estimate": fn(r), "boot_mean": d.mean(), "boot_std": d.std(ddof=1),
                   f"ci_{lo:.3f}": np.quantile(d, lo), f"ci_{hi:.3f}": np.quantile(d, hi)}
    out = pd.DataFrame(rows).T
    out.attrs.update(method=method, block_len=block_len or default_block_length(len(r)),
                     n_boot=n_boot, ci=ci)
    return out


def compare_methods(returns, metric, block_lens=(5, 20, 60), n_boot=1000, seed=0):
    """Bootstrap std / CI width of one metric under i.i.d. vs block schemes."""
    rows = {}
    configs = [("iid", 1)] + [(m, b) for b in block_lens for m in ("moving", "stationary")]
    for method, b in configs:
        res = bootstrap_metrics(returns, {"m": metric}, method, b, n_boot, seed=seed).loc["m"]
        cols = [c for c in res.index if c.startswith("ci_")]
        rows[f"{method}" + ("" if method == "iid" else f" (L={b})")] = {
            "estimate": res["estimate"], "boot_std": res["boot_std"],
            "ci_low": res[cols[0]], "ci_high": res[cols[1]],
            "ci_width": res[cols[1]] - res[cols[0]],
        }
    return pd.DataFrame(rows).T
