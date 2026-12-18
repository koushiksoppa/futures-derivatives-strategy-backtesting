"""Stress tests: price, volatility, combined, historical and custom extreme scenarios.

A ``Scenario`` moves each underlying's prices by a relative amount (every price key of that
underlying - all expiries - moves together), shifts implied volatility by an absolute amount
per underlying (``"*"`` = all), and optionally moves time forward. The portfolio is fully
revalued through ``PortfolioSnapshot`` (T5 Black-76 for options, linear for futures); P&L is
value(scenario) - value(now), positive = gain. Underlyings a scenario does not mention are
left unchanged and listed in the output, never shocked by assumption.

Historical scenarios replay the compounded return of each underlying over named periods
(e.g. ``fdsb.analytics.metrics.STRESS_PERIODS``) from observed data, labelled with the data's
source; they carry no volatility shock unless one is supplied. Scenario sizes are inputs, not
probabilities - read stress results as sensitivities.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fdsb.risk.portfolio import PortfolioSnapshot


def _finite_number(x) -> bool:
    return (not isinstance(x, (bool, np.bool_)) and isinstance(x, (int, float, np.integer, np.floating))
            and bool(np.isfinite(x)))


@dataclass(frozen=True)
class Scenario:
    name: str
    price_shocks: dict = field(default_factory=dict)     # underlying -> relative move (-0.1 = -10 %)
    vol_shocks: dict = field(default_factory=dict)       # underlying or "*" -> absolute vol change
    days_forward: float = 0.0
    source: str = "hypothetical"

    def __post_init__(self):
        for kind, shocks in (("price", self.price_shocks), ("vol", self.vol_shocks)):
            for und, m in shocks.items():
                if not _finite_number(m):
                    raise ValueError(f"{kind} shock for {und!r} must be a finite number (no NaN or +/-inf)")
        if any(m <= -1 for m in self.price_shocks.values()):
            raise ValueError("a price shock of -100 % or worse is not a valid relative move")
        d = self.days_forward
        if not _finite_number(d) or d < 0:
            raise ValueError("days_forward must be a finite, non-negative number")


def price_grid(underlyings, moves) -> list[Scenario]:
    return [Scenario(f"price {m:+.1%}", {u: m for u in underlyings}) for m in moves]


def vol_grid(moves, underlyings=("*",)) -> list[Scenario]:
    return [Scenario(f"vol {m:+.1%}", {}, {u: m for u in underlyings}) for m in moves]


def combined_grid(underlyings, price_moves, vol_moves, days_forward=0.0) -> list[Scenario]:
    return [Scenario(f"price {p:+.1%} / vol {v:+.1%}", {u: p for u in underlyings}, {"*": v}, days_forward)
            for v in vol_moves for p in price_moves]


def historical_scenarios(returns: pd.DataFrame, periods: Mapping, columns: Mapping, source: str,
                         vol_shocks: Mapping | None = None) -> list[Scenario]:
    """Compounded simple returns per period; ``columns`` maps underlying -> returns column."""
    if not source:
        raise ValueError("source is required for historical scenarios")
    out = []
    for name, (start, end) in periods.items():
        window = returns.loc[start:end]
        shocks = {}
        for und, col in columns.items():
            r = window[col].dropna()
            if len(r):
                shocks[und] = float((1 + r).prod() - 1)
        if shocks:
            out.append(Scenario(f"historical: {name}", shocks, dict((vol_shocks or {}).get(name, {})), 0.0,
                                f"{source}, {start} to {end}"))
    return out


def _shift_vols(snapshot: PortfolioSnapshot, vols: Mapping | None, shocks: Mapping) -> dict:
    if not vols:
        return {}
    out = dict(vols)
    for h in snapshot.holdings:
        if h.kind != "OPT":
            continue
        base = vols.get(h.key, vols.get(h.underlying))
        if base is None:
            continue
        shock = shocks.get(h.underlying, shocks.get("*", 0.0))
        out[h.key] = max(base + shock, 1e-8)
    return out


def run_stress(snapshot: PortfolioSnapshot, base_prices: Mapping, base_vols: Mapping | None, scenarios,
               r: float = 0.0) -> pd.DataFrame:
    base_value = float(snapshot.value(base_prices, base_vols, r))
    rows = []
    for sc in scenarios:
        prices = {}
        for key, p in base_prices.items():
            und = key[0] if isinstance(key, tuple) else key
            prices[key] = p * (1 + sc.price_shocks.get(und, 0.0))
        vols = _shift_vols(snapshot, base_vols, sc.vol_shocks)
        value = float(snapshot.value(prices, vols, r, days_forward=sc.days_forward))
        untouched = [u for u in snapshot.underlyings if u not in sc.price_shocks]
        rows.append({"scenario": sc.name, "pnl": value - base_value, "value": value, "days_forward": sc.days_forward,
                     "unshocked_underlyings": ",".join(untouched), "source": sc.source})
    out = pd.DataFrame(rows)
    out.attrs["base_value"] = base_value
    out.attrs["basis"] = "full revaluation (T5 Black-76 for options); scenario sizes are assumptions"
    return out


def stress_matrix(snapshot: PortfolioSnapshot, base_prices, base_vols, underlyings, price_moves, vol_moves,
                  days_forward=0.0, r=0.0) -> pd.DataFrame:
    """P&L grid: rows price move, columns vol move."""
    res = run_stress(snapshot, base_prices, base_vols, combined_grid(underlyings, price_moves, vol_moves, days_forward), r)
    grid = np.asarray(res["pnl"]).reshape(len(vol_moves), len(price_moves)).T
    return pd.DataFrame(grid, index=pd.Index(list(price_moves), name="price_move"),
                        columns=pd.Index(list(vol_moves), name="vol_move"))
