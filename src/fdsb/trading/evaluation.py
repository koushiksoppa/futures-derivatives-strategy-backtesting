"""Chronological strategy evaluation.

Protocol
--------
1. Every parameter set in the grid is backtested once over the full history
   (indicators are causal, so earlier data never sees later data).
2. Net returns are cut into three consecutive periods: train, validation,
   test (calendar boundaries fixed *before* looking at results).
3. Parameters are chosen by the train-period objective only (default:
   Sharpe, requiring a minimum number of round trips).
4. The validation period is reported for the chosen set as a confirmation
   step; the test period is reported once, for the chosen set only, next
   to the benchmark. Nothing is re-tuned after looking at test results.

Metric conventions follow ``fdsb.analytics.metrics`` (net returns,
``periods_per_year`` annualisation, rf = 0 for futures).

Disclosures: returns are stamped at the bar close, so the last bar of a
period is attributed to the next period; positions carry across period
boundaries; trade statistics are assigned by entry date and exclude
positions still open; if no parameter set reaches ``min_trades`` the choice
falls back to all sets; the buy-and-hold benchmark is unlevered and
cost-free (compare by Sharpe, not CAGR).
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from fdsb.analytics import metrics as M
from fdsb.trading.backtest import CandleBacktester, BacktestConfig


def trade_stats(trades: pd.DataFrame) -> dict:
    pnl = trades["pnl"].to_numpy(float) if len(trades) else np.array([])
    if pnl.size == 0:
        return {"Trades": 0, "Win Rate": np.nan, "Profit Factor": np.nan, "Avg Trade": np.nan,
                "Expectancy": np.nan}
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    p_win = wins.size / pnl.size
    avg_win = wins.mean() if wins.size else 0.0
    avg_loss = -losses.mean() if losses.size else 0.0
    return {"Trades": int(pnl.size), "Win Rate": p_win, "Profit Factor": M.profit_factor(pnl),
            "Avg Trade": float(pnl.mean()),
            "Expectancy": p_win * avg_win - (1 - p_win) * avg_loss}   # == mean P&L per trade


def performance(returns: pd.Series, trades: pd.DataFrame | None, periods_per_year: float) -> pd.Series:
    r = returns.dropna().to_numpy()
    out = {
        "CAGR": M.cagr(r, periods_per_year),
        "Volatility": M.annualized_volatility(r, periods_per_year),
        "Sharpe": M.sharpe_ratio(r, 0.0, periods_per_year),
        "Sortino": M.sortino_ratio(r, 0.0, periods_per_year),
        "Max Drawdown": M.max_drawdown(r),
        "Calmar": M.calmar_ratio(r, periods_per_year),
        "VaR 99%": M.value_at_risk(r, 0.99) if r.size else np.nan,
        "CVaR 99%": M.conditional_var(r, 0.99) if r.size > 100 else np.nan,
        "Exposure": float(np.mean(r != 0)) if r.size else np.nan,
    }
    if trades is not None:
        out.update(trade_stats(trades))
    return pd.Series(out)


def _slice(res, start, end):
    r = res.returns.loc[start:end]
    t = res.trades
    if len(t):
        et = pd.to_datetime(t["entry_ts"], utc=True)
        t = t[(et >= pd.Timestamp(start, tz="UTC")) & (et <= pd.Timestamp(end, tz="UTC"))]
    return r, t


def grid(**space):
    keys = list(space)
    for combo in itertools.product(*(space[k] for k in keys)):
        yield dict(zip(keys, combo))


def evaluate_strategy(bars, strategy_cls, param_space: dict, contract, costs, config: BacktestConfig,
                      periods: dict, objective="Sharpe", min_trades=5, risk_factory=None):
    """Run the protocol above. ``periods`` = {"train": (start, end), "validation": ..., "test": ...}."""
    ppy = config.periods_per_year
    rows, results = [], {}
    for params in grid(**param_space):
        strat = strategy_cls(**params)
        res = CandleBacktester(bars, strat, contract, costs, config,
                               risk_factory() if risk_factory else None).run()
        key = tuple(sorted(params.items()))
        results[key] = res
        row = dict(params)
        for name in ("train", "validation"):
            r, t = _slice(res, *periods[name])
            perf = performance(r, t, ppy)
            row[f"{name}_{objective}"] = perf[objective]
            row[f"{name}_trades"] = perf["Trades"]
        rows.append(row)
    table = pd.DataFrame(rows)
    eligible = table[table["train_trades"] >= min_trades]
    pick_from = eligible if len(eligible) else table
    best = pick_from.sort_values(f"train_{objective}", ascending=False).iloc[0]
    best_params = {k: best[k] for k in param_space}
    best_params = {k: (type(param_space[k][0])(v) if not isinstance(param_space[k][0], bool) else bool(v))
                   for k, v in best_params.items()}
    chosen = results[tuple(sorted(best_params.items()))]

    perf = {}
    for name, (start, end) in periods.items():
        r, t = _slice(chosen, start, end)
        perf[name] = performance(r, t, ppy)
    return {"params": best_params, "grid": table, "result": chosen,
            "performance": pd.DataFrame(perf), "eligible": len(eligible)}


def benchmark_buy_and_hold(bars, periods, periods_per_year, price_col="close"):
    """Unlevered buy-and-hold of the underlying price series (no costs) per period."""
    px = bars[price_col].astype(float)
    if "signal_close" in bars and bars["signal_close"].notna().any():
        px = bars["signal_close"].astype(float)         # back-adjusted: no roll gaps
    r = pd.Series(px.pct_change().fillna(0).to_numpy(),
                  index=pd.to_datetime(bars["ts_event"], utc=True))
    return pd.DataFrame({name: performance(r.loc[s:e], None, periods_per_year)
                         for name, (s, e) in periods.items()})


def sensitivity(bars, strategy_cls, params, contract, costs, config: BacktestConfig, period,
                knob: str, values, periods_per_year=None):
    """Net performance over ``period`` as one config knob varies (slippage, latency, costs...)."""
    from dataclasses import replace

    out = {}
    for v in values:
        cfg = replace(config, **{knob: v}) if hasattr(config, knob) else config
        c = costs(v) if callable(costs) and knob == "cost_multiplier" else costs
        res = CandleBacktester(bars, strategy_cls(**params), contract, c, cfg).run()
        r, t = _slice(res, *period)
        out[v] = performance(r, t, periods_per_year or config.periods_per_year)
    return pd.DataFrame(out).T.rename_axis(knob)
