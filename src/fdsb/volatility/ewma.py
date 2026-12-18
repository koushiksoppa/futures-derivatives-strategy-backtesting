"""Exponentially weighted moving-average (EWMA) variance, RiskMetrics style.

    sigma^2_t = lambda * sigma^2_{t-1} + (1 - lambda) * r^2_{t-1}

``sigma^2_t`` is the forecast for period t made with returns up to t - 1 (causal). The mean
return is taken as zero. ``lambda`` is an input (0.94 is the RiskMetrics daily convention,
not an estimate). The recursion is seeded with the mean squared return of the first
``init_window`` observations; forecasts are reported from index ``init_window`` on, so the
seed never uses data from the period it forecasts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ewma_variance(returns: pd.Series, lam: float = 0.94, init_window: int = 30) -> pd.Series:
    if not 0 < lam < 1:
        raise ValueError("lambda must be in (0, 1)")
    r = pd.Series(returns, dtype=float).dropna()
    if len(r) <= init_window or init_window < 1:
        raise ValueError(f"need more than init_window={init_window} returns")
    x = r.to_numpy()
    out = np.full(len(x), np.nan)
    var = float(np.mean(x[:init_window] ** 2))
    if var <= 0:
        raise ValueError("initial variance is zero (constant returns)")
    for t in range(init_window, len(x)):
        out[t] = var                                   # forecast for t from data up to t - 1
        var = lam * var + (1 - lam) * x[t] ** 2
    return pd.Series(out, index=r.index, name=f"ewma_var_{lam}")


def ewma_vol(returns: pd.Series, lam: float = 0.94, init_window: int = 30, periods_per_year: float = 252.0) -> pd.Series:
    return np.sqrt(ewma_variance(returns, lam, init_window) * periods_per_year)
