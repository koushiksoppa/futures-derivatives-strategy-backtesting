"""Trade-sequence Monte Carlo.

Given the per-trade net P&L of a backtest, generate alternative equity
curves by re-ordering or re-sampling the trades:

* ``method="shuffle"``   - random permutations (sampling without
  replacement). Terminal P&L is identical in every path; only the *order*
  changes, so this isolates path risk (drawdowns, ruin).
* ``method="bootstrap"`` - i.i.d. sampling with replacement. Terminal P&L
  varies too, giving a distribution for the final outcome.

Equity is additive in currency (fixed position size, no compounding):
``equity_k = initial_capital + sum(pnl_1..k)``.

Risk of ruin is defined explicitly as the probability that equity touches
or falls below ``ruin_level`` (a currency amount) at any point in the path.

Limitations: both methods assume trades are exchangeable / independent.
They destroy serial correlation, regime clustering and volatility
clustering in the real trade sequence, so they tend to *understate* the
probability of long losing streaks when trades are positively
autocorrelated. Use ``bootstrap.py`` (block bootstrap) for that.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class MonteCarloResult:
    paths: np.ndarray          # (n_sims, n_trades + 1) equity
    terminal: np.ndarray       # final equity
    max_drawdown: np.ndarray   # currency, <= 0
    max_drawdown_pct: np.ndarray  # fraction of running peak, <= 0
    ruined: np.ndarray         # bool
    initial_capital: float
    method: str

    def summary(self, quantiles=(0.01, 0.05, 0.5, 0.95, 0.99)):
        out = {
            "method": self.method,
            "simulations": len(self.terminal),
            "trades_per_path": self.paths.shape[1] - 1,
            "mean_terminal_pnl": float(self.terminal.mean() - self.initial_capital),
            "prob_loss": float((self.terminal < self.initial_capital).mean()),
            "risk_of_ruin": float(self.ruined.mean()),
            "mean_max_drawdown": float(self.max_drawdown.mean()),
        }
        for q in quantiles:
            out[f"terminal_pnl_p{int(q * 100):02d}"] = float(np.quantile(self.terminal, q) - self.initial_capital)
        for q in (0.5, 0.95, 0.99):
            out[f"max_drawdown_p{int(q * 100):02d}"] = float(np.quantile(self.max_drawdown, 1 - q))
        return pd.Series(out)


def equity_drawdowns(paths):
    """Max drawdown per path in currency and as a fraction of the running peak."""
    peak = np.maximum.accumulate(paths, axis=1)
    dd = paths - peak
    with np.errstate(divide="ignore", invalid="ignore"):
        dd_pct = np.where(peak > 0, dd / peak, np.nan)
    return dd.min(axis=1), np.nanmin(dd_pct, axis=1)


def trade_sequence_mc(trade_pnl, initial_capital, n_sims=10_000, method="bootstrap",
                      n_trades=None, ruin_level=None, seed=0) -> MonteCarloResult:
    pnl = np.asarray(trade_pnl, dtype=float)
    pnl = pnl[~np.isnan(pnl)]
    if pnl.size == 0:
        raise ValueError("no trades to simulate")
    n = n_trades or pnl.size
    rng = np.random.default_rng(seed)

    if method == "shuffle":
        if n != pnl.size:
            raise ValueError("shuffle keeps the original number of trades")
        idx = np.argsort(rng.random((n_sims, n)), axis=1)
    elif method == "bootstrap":
        idx = rng.integers(0, pnl.size, size=(n_sims, n))
    else:
        raise ValueError(f"unknown method {method!r}")

    steps = pnl[idx]
    paths = np.empty((n_sims, n + 1))
    paths[:, 0] = initial_capital
    np.cumsum(steps, axis=1, out=paths[:, 1:])
    paths[:, 1:] += initial_capital

    dd, dd_pct = equity_drawdowns(paths)
    ruin_level = 0.0 if ruin_level is None else float(ruin_level)
    ruined = (paths <= ruin_level).any(axis=1)
    return MonteCarloResult(paths, paths[:, -1], dd, dd_pct, ruined, float(initial_capital), method)


def gamblers_ruin_probability(p, start_units, target_units=None):
    """Closed-form ruin probability for a +/-1 unit random walk.

    With ``target_units=None`` the game runs forever (ruin before
    infinity); used to validate the simulator.
    """
    q = 1 - p
    if target_units is None:
        return 1.0 if p <= q else (q / p) ** start_units
    if p == q:
        return 1 - start_units / target_units
    r = q / p
    return (r**start_units - r**target_units) / (1 - r**target_units)
