"""Independent portfolio ledger rebuilt from fills, and reconciliation with the execution engine.

The multi-instrument engine (``fdsb.execution``) keeps cash, positions, fees and round trips
itself. This module rebuilds the same quantities **from the fills alone**, with an explicit
average-cost method, and checks that both agree - so risk numbers built on positions and
marks rest on verified accounting.

Conventions (quantities in lots, prices per unit, point value = lot size x multiplier)
-----------------------------------------------------------------------------------------
cash          = initial capital - sum(side * qty * price * point value + fee)
average cost  : adding to a position moves the average price; reducing it realizes
                (price - average) * closed lots * point value * sign(position); a fill that
                flips the position closes the old side at the average and opens the
                remainder at the fill price
unrealized    = sum(position * (mark - average price) * point value)
equity        = cash + sum(position * mark * point value)
identity      : equity - initial = realized + unrealized - fees

``reconcile`` checks against a ``MultiBacktestResult``:
positions and fees per contract, final equity (marked at the engine's last mid), the
identity above, and - when the portfolio is flat - that the engine's round-trip P&L equals
realized P&L minus fees. A position without a mark is reported, never guessed.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class _Pos:
    lots: float = 0.0
    avg: float = 0.0
    realized: float = 0.0
    fees: float = 0.0
    traded: float = 0.0


def _point_values(specs) -> dict:
    out = {}
    for k, s in (specs.items() if isinstance(specs, Mapping) else ((s.key, s) for s in specs)):
        if isinstance(s, tuple):
            out[k] = float(s[0]) * float(s[1])
        else:
            out[k] = float(s.lot_size) * float(s.multiplier)
    return out


@dataclass
class Ledger:
    initial_capital: float
    point_value: dict
    cash: float = 0.0
    positions: dict = field(default_factory=dict)

    @classmethod
    def from_fills(cls, fills: pd.DataFrame, specs, initial_capital: float) -> "Ledger":
        """Replay fills (columns instrument, side, qty, price, fee) in their recorded order."""
        led = cls(float(initial_capital), _point_values(specs))
        led.cash = led.initial_capital
        for f in fills.itertuples(index=False):
            led.apply(f.instrument, int(f.side), float(f.qty), float(f.price), float(f.fee))
        return led

    def apply(self, key, side, qty, price, fee):
        if key not in self.point_value:
            raise KeyError(f"no lot size / multiplier for {key}")
        pv = self.point_value[key]
        p = self.positions.setdefault(key, _Pos())
        self.cash -= side * qty * price * pv + fee
        p.fees += fee
        p.traded += qty
        if p.lots == 0 or np.sign(p.lots) == side:
            new = abs(p.lots) + qty
            p.avg = (abs(p.lots) * p.avg + qty * price) / new
            p.lots += side * qty
            return
        close = min(qty, abs(p.lots))
        p.realized += close * (price - p.avg) * np.sign(p.lots) * pv
        p.lots += side * close
        rest = qty - close
        if abs(p.lots) < 1e-12:
            p.lots, p.avg = 0.0, 0.0
        if rest > 1e-12:                                 # flip: the remainder opens at the fill price
            p.lots, p.avg = side * rest, price

    # ------------------------------------------------------------------ views
    def table(self, marks: Mapping[str, float] | None = None) -> pd.DataFrame:
        rows = []
        for k, p in sorted(self.positions.items()):
            mark = (marks or {}).get(k, np.nan)
            pv = self.point_value[k]
            unreal = 0.0 if p.lots == 0 else p.lots * (mark - p.avg) * pv
            rows.append({"instrument": k, "lots": p.lots, "avg_price": p.avg if p.lots else np.nan,
                         "mark": mark, "point_value": pv, "realized": p.realized, "unrealized": unreal,
                         "fees": p.fees, "lots_traded": p.traded,
                         "market_value": p.lots * mark * pv if p.lots else 0.0})
        return pd.DataFrame(rows, columns=["instrument", "lots", "avg_price", "mark", "point_value", "realized",
                                           "unrealized", "fees", "lots_traded", "market_value"])

    def totals(self, marks=None) -> dict:
        t = self.table(marks)
        missing = t[(t["lots"] != 0) & t["mark"].isna()]["instrument"].tolist()
        equity = self.cash + t["market_value"].sum() if not missing else np.nan
        return {"cash": self.cash, "realized": float(t["realized"].sum()),
                "unrealized": float(t["unrealized"].sum()) if not missing else np.nan,
                "fees": float(t["fees"].sum()), "equity": equity, "unmarked_positions": missing,
                "flat": bool((t["lots"].abs() < 1e-12).all())}


@dataclass
class Reconciliation:
    checks: pd.DataFrame          # check, expected, actual, difference, passed, note
    ledger: Ledger

    @property
    def passed(self) -> bool:
        return bool(self.checks["passed"].all())


def reconcile(result, specs, initial_capital: float, rel_tol: float = 1e-9) -> Reconciliation:
    """Rebuild the ledger from ``result.fills`` and check it against the engine's own numbers."""
    led = Ledger.from_fills(result.fills, specs, initial_capital)
    pos = result.positions.set_index("instrument")
    marks = {k: float(v) for k, v in pos["last_mid"].items() if np.isfinite(v)}
    tot = led.totals(marks)
    gross = float((result.fills["qty"] * result.fills["price"] *
                   result.fills["instrument"].map(led.point_value)).abs().sum()) if len(result.fills) else 0.0
    tol = rel_tol * max(1.0, gross, abs(initial_capital))
    rows = []

    def check(name, expected, actual, note=""):
        diff = actual - expected if np.isfinite(expected) and np.isfinite(actual) else np.nan
        rows.append({"check": name, "expected": expected, "actual": actual, "difference": diff,
                     "passed": bool(np.isfinite(diff) and abs(diff) <= tol), "note": note})

    tab = led.table(marks).set_index("instrument")
    for k in pos.index:
        check(f"position lots {k}", float(pos.loc[k, "position_lots"]),
              float(tab.loc[k, "lots"]) if k in tab.index else 0.0)
        check(f"fees {k}", float(pos.loc[k, "fees"]), float(tab.loc[k, "fees"]) if k in tab.index else 0.0)
    if tot["unmarked_positions"]:
        rows.append({"check": "final equity", "expected": np.nan, "actual": np.nan, "difference": np.nan,
                     "passed": False, "note": f"no mark for {tot['unmarked_positions']}"})
    elif len(result.equity):
        check("final equity", float(result.equity.iloc[-1]), tot["equity"])
        check("equity - initial = realized + unrealized - fees", tot["equity"] - initial_capital,
              tot["realized"] + tot["unrealized"] - tot["fees"])
    if tot["flat"] and len(result.round_trips):
        check("round-trip P&L (flat) = realized - fees", float(result.round_trips["pnl"].sum()),
              tot["realized"] - tot["fees"])
    return Reconciliation(pd.DataFrame(rows), led)
