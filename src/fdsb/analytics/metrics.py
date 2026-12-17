"""Performance statistics.

Futures P&L is already an *excess* return (no capital is invested; margin
collateral earns the risk-free rate separately), so Sharpe is computed
with rf = 0 by default.

Conventions for the reusable functions below
--------------------------------------------
* Inputs are *net* simple returns per period (after costs) unless noted;
  ``pnl`` arguments are per-trade net P&L in currency.
* ``periods_per_year`` sets annualisation: 252 for daily bars,
  252 * 390 = 98,280 for 1-minute bars of a 6.5-hour session, etc.
* CAGR compounds simple returns; volatility scales by sqrt(periods_per_year);
  Sharpe / Sortino use the arithmetic mean excess return per period.
* Sortino's downside deviation is the root-mean-square of min(excess, 0)
  over *all* periods (target = rf).
* VaR / CVaR are historical, reported as positive loss fractions.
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
        df = pd.concat([r, benchmark], axis=1, sort=True).dropna()
        out["Corr to benchmark"] = df.corr().iloc[0, 1]
    return pd.Series(out, name=name)


# ----------------------------------------------------------------- reusable metrics
def cagr(returns, periods_per_year=TRADING_DAYS):
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if r.size == 0:
        return np.nan
    growth = np.prod(1 + r)
    return growth ** (periods_per_year / r.size) - 1 if growth > 0 else -1.0


def annualized_volatility(returns, periods_per_year=TRADING_DAYS):
    r = np.asarray(returns, dtype=float)
    return np.nanstd(r, ddof=1) * np.sqrt(periods_per_year)


def sharpe_ratio(returns, rf=0.0, periods_per_year=TRADING_DAYS):
    ex = np.asarray(returns, dtype=float) - rf / periods_per_year
    sd = np.nanstd(ex, ddof=1)
    return np.nanmean(ex) / sd * np.sqrt(periods_per_year) if sd > 0 else np.nan


def sortino_ratio(returns, rf=0.0, periods_per_year=TRADING_DAYS):
    ex = np.asarray(returns, dtype=float) - rf / periods_per_year
    dd = np.sqrt(np.nanmean(np.minimum(ex, 0) ** 2))
    return np.nanmean(ex) / dd * np.sqrt(periods_per_year) if dd > 0 else np.nan


def max_drawdown(returns):
    """Largest peak-to-trough fall of the compounded equity curve (<= 0)."""
    curve = np.cumprod(1 + np.nan_to_num(np.asarray(returns, dtype=float)))
    curve = np.concatenate([[1.0], curve])
    return float(np.min(curve / np.maximum.accumulate(curve) - 1))


def max_drawdown_from_equity(equity):
    e = np.asarray(equity, dtype=float)
    return float(np.min(e / np.maximum.accumulate(e) - 1))


def calmar_ratio(returns, periods_per_year=TRADING_DAYS):
    mdd = max_drawdown(returns)
    return cagr(returns, periods_per_year) / abs(mdd) if mdd < 0 else np.nan


def win_rate(pnl):
    p = np.asarray(pnl, dtype=float)
    p = p[~np.isnan(p)]
    return float((p > 0).mean()) if p.size else np.nan


def profit_factor(pnl):
    p = np.asarray(pnl, dtype=float)
    losses = -p[p < 0].sum()
    return float(p[p > 0].sum() / losses) if losses > 0 else np.nan


def value_at_risk(returns, level=0.99):
    r = np.asarray(returns, dtype=float)
    return float(-np.nanquantile(r, 1 - level))


def conditional_var(returns, level=0.99):
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    cut = np.quantile(r, 1 - level)
    return float(-r[r <= cut].mean())


def risk_of_ruin(trade_pnl, initial_capital, ruin_level=0.0, n_sims=10_000, seed=0):
    """Monte Carlo probability that equity touches ``ruin_level`` (see simulation.monte_carlo)."""
    from fdsb.simulation.monte_carlo import trade_sequence_mc

    return float(trade_sequence_mc(trade_pnl, initial_capital, n_sims, "bootstrap",
                                   ruin_level=ruin_level, seed=seed).ruined.mean())


def metric_table(returns, periods_per_year=TRADING_DAYS, rf=0.0, trade_pnl=None):
    out = {
        "CAGR": cagr(returns, periods_per_year),
        "Volatility": annualized_volatility(returns, periods_per_year),
        "Sharpe": sharpe_ratio(returns, rf, periods_per_year),
        "Sortino": sortino_ratio(returns, rf, periods_per_year),
        "Calmar": calmar_ratio(returns, periods_per_year),
        "Max Drawdown": max_drawdown(returns),
        "VaR 99%": value_at_risk(returns, 0.99),
        "CVaR 99%": conditional_var(returns, 0.99),
    }
    if trade_pnl is not None:
        out["Win Rate"] = win_rate(trade_pnl)
        out["Profit Factor"] = profit_factor(trade_pnl)
    return pd.Series(out)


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
