"""Tail-loss and drawdown analysis.

``tail_report``     VaR / ES at several levels (historical, positive = loss), worst loss,
                    exceedance counts, skewness and excess kurtosis of the P&L.
``hill_tail_index`` Hill estimator of the tail index from the k largest losses:
                    alpha_hat = k / sum_{i<=k} ln(L_(i) / L_(k+1)). Sensitive to k and only
                    meaningful for heavy (power-law) tails and large samples - reported with k.
``drawdown_distribution`` quantiles of path maximum drawdowns (currency and fraction of the
                    running peak), reusing ``fdsb.simulation.monte_carlo.equity_drawdowns``.
``portfolio_drawdown_reducer`` a ``simulate_gbm`` reducer that revalues a ``PortfolioSnapshot``
                    at every step of each simulated path and returns its maximum drawdown,
                    so drawdowns of option portfolios never require storing every path.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from fdsb.risk.portfolio import PortfolioSnapshot
from fdsb.risk.var import historical_var
from fdsb.simulation.monte_carlo import equity_drawdowns


def tail_report(pnl, levels=(0.95, 0.99, 0.995)) -> pd.DataFrame:
    p = np.asarray(pnl, dtype=float)
    p = p[np.isfinite(p)]
    losses = -p
    rows = []
    for lv in levels:
        est = historical_var(p, lv, ci_level=None)
        rows.append({"level": lv, "var": est.var, "es": est.es, "exceedances": int((losses > est.var).sum()),
                     "expected_exceedances": (1 - lv) * len(p)})
    out = pd.DataFrame(rows).set_index("level")
    out.attrs.update(n=len(p), worst_loss=float(losses.max()), skew=float(stats.skew(p)),
                     excess_kurtosis=float(stats.kurtosis(p)), loss_convention="positive = loss")
    return out


def hill_tail_index(losses, k: int) -> float:
    L = np.sort(np.asarray(losses, dtype=float))[::-1]
    L = L[L > 0]
    if not 1 <= k < len(L):
        raise ValueError("k must be between 1 and the number of positive losses - 1")
    return float(k / np.sum(np.log(L[:k] / L[k])))


def drawdown_distribution(equity_paths, quantiles=(0.5, 0.95, 0.99)) -> pd.Series:
    dd, dd_pct = equity_drawdowns(np.asarray(equity_paths, dtype=float))
    out = {f"max_drawdown_p{int(q * 100)}": float(np.quantile(dd, 1 - q)) for q in quantiles}
    out.update({f"max_drawdown_pct_p{int(q * 100)}": float(np.nanquantile(dd_pct, 1 - q)) for q in quantiles})
    out["mean_max_drawdown"] = float(dd.mean())
    return pd.Series(out)


def portfolio_drawdown_reducer(snapshot: PortfolioSnapshot, price_names: dict, vols=None, r: float = 0.0,
                               horizon_years: float = 1.0):
    """Reducer for ``simulate_gbm``: max drawdown of portfolio value along each path (currency).

    ``price_names`` maps the snapshot's price keys to path-set asset positions (int);
    simulated levels are used directly as those prices."""
    def reducer(block):                                 # block: (m, steps + 1, k)
        steps = block.shape[1] - 1
        values = np.empty(block.shape[:2])
        for t in range(steps + 1):
            prices = {key: block[:, t, i] for key, i in price_names.items()}
            values[:, t] = snapshot.value(prices, vols, r, days_forward=365.0 * horizon_years * t / steps)
        peak = np.maximum.accumulate(values, axis=1)
        return (values - peak).min(axis=1)
    return reducer
