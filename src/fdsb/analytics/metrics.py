"""Performance statistics.

Futures P&L is already an *excess* return (no capital is invested; margin
collateral earns the risk-free rate separately), so Sharpe is computed
with rf = 0 by default.
"""

import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252


def drawdown(returns):
    curve = (1 + returns.fillna(0)).cumprod()
    return curve / curve.cummax() - 1


def summary(returns, name=None, benchmark=None, rf=0.0):
    r = returns.dropna()
    r = r.loc[r.ne(0).idxmax():] if r.ne(0).any() else r  # drop warm-up period
    n = len(r)
    ann_ret = (1 + r).prod() ** (TRADING_DAYS / n) - 1 if n else np.nan
    vol = r.std() * np.sqrt(TRADING_DAYS)
    ex = r - rf / TRADING_DAYS
    downside = np.sqrt((np.minimum(ex, 0) ** 2).mean())
    mdd = drawdown(r).min()
    out = {
        "CAGR": ann_ret,
        "Volatility": vol,
        "Sharpe": ex.mean() / ex.std() * np.sqrt(TRADING_DAYS) if ex.std() > 0 else np.nan,
        "Sortino": ex.mean() / downside * np.sqrt(TRADING_DAYS) if downside > 0 else np.nan,
        "Max Drawdown": mdd,
        "Calmar": ann_ret / abs(mdd) if mdd < 0 else np.nan,
        "Skew": stats.skew(r),
        "Excess Kurtosis": stats.kurtosis(r),
        "VaR 99% (1d)": -np.quantile(r, 0.01),
        "CVaR 99% (1d)": -r[r <= np.quantile(r, 0.01)].mean(),
        "Best Month": r.resample("ME").apply(lambda x: (1 + x).prod() - 1).max(),
        "Worst Month": r.resample("ME").apply(lambda x: (1 + x).prod() - 1).min(),
    }
    if benchmark is not None:
        df = pd.concat([r, benchmark], axis=1).dropna()
        out["Corr to benchmark"] = df.corr().iloc[0, 1]
    return pd.Series(out, name=name)


def crisis_performance(returns: dict, periods: dict):
    """Cumulative return of each strategy over named stress periods."""
    rows = {}
    for label, (start, end) in periods.items():
        rows[label] = {k: (1 + v.loc[start:end]).prod() - 1 if v.index[0] <= pd.Timestamp(start)
                       else np.nan for k, v in returns.items()}
    return pd.DataFrame(rows).T


STRESS_PERIODS = {
    "2011 Euro crisis (Jul-Sep 2011)": ("2011-07-01", "2011-09-30"),
    "2015 China deval (Aug 2015)": ("2015-08-01", "2015-08-31"),
    "Q4 2018 sell-off": ("2018-10-01", "2018-12-24"),
    "COVID crash (Feb-Mar 2020)": ("2020-02-19", "2020-03-23"),
    "2022 inflation / rate shock": ("2022-01-01", "2022-10-31"),
    "Apr 2025 tariff shock": ("2025-04-01", "2025-04-30"),
}
