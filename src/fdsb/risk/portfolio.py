"""Portfolio snapshot and full revaluation for risk (T6).

A ``PortfolioSnapshot`` is cash plus holdings (signed lots of futures, options or plain
linear instruments) at a point in time. It is built from the reconciled ledger of a T4 run
(``from_multi_result``) or from executed T5 strategies (``from_strategies``) - it never keeps
its own trade accounting.

Valuation (no new pricing model):
* option holdings: ``units * fdsb.options.payoff.leg_value`` (Black-76 / intrinsic, T5);
* futures and linear holdings: ``units * price``;
* ``units`` = lots x lot size x multiplier.

Inputs are explicit:
``prices``   {underlying or (underlying, expiry): futures / forward price}. A (underlying,
             expiry) entry wins over the plain underlying, so options of different expiries can
             use their own forwards.
``vols``     {contract key or underlying: implied volatility} for options (no surface).
``T``        time to expiry = calendar days from ``as_of`` to the expiry *date* / 365 (ACT/365,
             expiry time of day ignored), minus ``days_forward`` / 365 in scenarios.
``r``        discount rate for Black-76.

Cash is held constant over the risk horizon (no financing or margin interest); P&L is the
change in total value.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from fdsb.events.contracts import ContractId, ContractKind
from fdsb.options.payoff import leg_value
from fdsb.options.risk import leg_greeks
from fdsb.options.strategy import OptionLeg
from fdsb.risk.accounting import reconcile


@dataclass(frozen=True)
class Holding:
    key: str
    lots: float
    lot_size: float
    multiplier: float
    underlying: str
    kind: str                     # FUT, OPT or LINEAR
    expiry: date | None = None

    @property
    def units(self) -> float:
        return self.lots * self.lot_size * self.multiplier

    @classmethod
    def from_key(cls, key: str, lots: float, lot_size: float, multiplier: float) -> "Holding":
        try:
            c = ContractId.from_key(key)
        except ValueError:
            return cls(key, lots, lot_size, multiplier, key, "LINEAR")
        kind = {ContractKind.FUTURE: "FUT", ContractKind.OPTION: "OPT"}.get(c.kind, "LINEAR")
        return cls(key, lots, lot_size, multiplier, c.underlying, kind, c.expiry)

    def leg(self) -> OptionLeg:
        side = 1 if self.lots >= 0 else -1
        return OptionLeg(ContractId.from_key(self.key), side, abs(self.lots) or 1.0, self.lot_size, self.multiplier)


def year_fraction(as_of, expiry: date | None) -> float:
    if expiry is None:
        return 0.0
    return max((pd.Timestamp(expiry) - pd.Timestamp(pd.Timestamp(as_of).date())).days, 0) / 365.0


@dataclass
class PortfolioSnapshot:
    holdings: tuple
    cash: float
    as_of: pd.Timestamp
    currency: str
    source: str
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_multi_result(cls, result, specs, initial_capital: float, as_of, source: str = "") -> "PortfolioSnapshot":
        """Holdings and cash from the ledger rebuilt from a T4 run; refuses an unreconciled run."""
        rec = reconcile(result, specs, initial_capital)
        if not rec.passed:
            raise ValueError("ledger does not reconcile with the engine:\n" +
                             rec.checks[~rec.checks["passed"]].to_string())
        sp = {s.key: s for s in specs}
        hold = tuple(Holding.from_key(k, p.lots, sp[k].lot_size, sp[k].multiplier)
                     for k, p in sorted(rec.ledger.positions.items()) if abs(p.lots) > 1e-12)
        currency = result.stats.get("currency", "")
        return cls(hold, rec.ledger.cash, pd.Timestamp(as_of), currency, source or "T4 MultiBacktestResult (reconciled)",
                   {"reconciliation": rec.checks})

    @classmethod
    def from_strategies(cls, strategies, as_of, cash: float = 0.0, currency: str = "", source: str = "") -> "PortfolioSnapshot":
        """Holdings from (executed) T5 strategies; quantities of the same contract are added."""
        agg = {}
        for s in strategies:
            for lg in s.legs:
                lots, lot_size, mult = agg.get(lg.key, (0.0, lg.lot_size, lg.multiplier))
                if (lot_size, mult) != (lg.lot_size, lg.multiplier):
                    raise ValueError(f"{lg.key}: inconsistent lot size / multiplier across strategies")
                agg[lg.key] = (lots + lg.side * lg.lots, lot_size, mult)
        hold = tuple(Holding.from_key(k, v[0], v[1], v[2]) for k, v in sorted(agg.items()) if abs(v[0]) > 1e-12)
        return cls(hold, float(cash), pd.Timestamp(as_of), currency, source or "T5 strategies")

    # ------------------------------------------------------------------ inputs
    @property
    def underlyings(self) -> list[str]:
        return sorted({h.underlying for h in self.holdings})

    def _price(self, prices: Mapping, h: Holding):
        p = prices.get((h.underlying, h.expiry), prices.get(h.underlying, prices.get(h.key)))
        if p is None:
            raise KeyError(f"no price for {h.key} (underlying {h.underlying}, expiry {h.expiry})")
        return p

    def _vol(self, vols: Mapping, h: Holding):
        v = vols.get(h.key, vols.get(h.underlying)) if vols else None
        if v is None:
            raise KeyError(f"no implied volatility for option {h.key}")
        return v

    # ------------------------------------------------------------------ valuation
    def holding_values(self, prices, vols=None, r: float = 0.0, days_forward: float = 0.0,
                       vol_shift: float = 0.0) -> np.ndarray:
        """Value of each holding; ``prices`` entries may be arrays (one value per scenario)."""
        out = []
        for h in self.holdings:
            F = np.asarray(self._price(prices, h), dtype=float)
            if h.kind == "OPT":
                T = max(year_fraction(self.as_of, h.expiry) - days_forward / 365.0, 0.0)
                v = max(self._vol(vols, h) + vol_shift, 1e-8) if T > 0 else 0.0
                lg = h.leg()
                out.append(h.units * leg_value(lg, F, T, v, r))
            else:
                out.append(h.units * F)
        return np.array(out)

    def value(self, prices, vols=None, r: float = 0.0, days_forward: float = 0.0, vol_shift: float = 0.0):
        hv = self.holding_values(prices, vols, r, days_forward, vol_shift)
        return self.cash + (hv.sum(axis=0) if len(hv) else 0.0)

    def scenario_pnl(self, base_prices, scenario_prices, vols=None, r: float = 0.0, days_forward: float = 0.0,
                     vol_shift: float = 0.0) -> np.ndarray:
        """P&L per scenario: value(scenario) - value(base) (positive = gain)."""
        return np.asarray(self.value(scenario_prices, vols, r, days_forward, vol_shift), dtype=float) \
            - float(self.value(base_prices, vols, r))

    def exposures(self, prices, vols=None, r: float = 0.0) -> pd.DataFrame:
        """Delta (value per point), delta notional, gamma and vega per underlying (T5 Greeks)."""
        rows = {}
        for h in self.holdings:
            F = float(self._price(prices, h))
            if h.kind == "OPT":
                T = year_fraction(self.as_of, h.expiry)
                g = leg_greeks(h.leg(), F, T, self._vol(vols, h) if T > 0 else 0.0, r)   # position-level (signed)
                d, gm, vg = g["delta"], g["gamma"], g["vega_point"]
            else:
                d, gm, vg = h.units, 0.0, 0.0
            row = rows.setdefault(h.underlying, {"delta": 0.0, "delta_notional": 0.0, "gamma": 0.0, "vega_point": 0.0,
                                                 "gross_notional": 0.0})
            row["delta"] += d
            row["delta_notional"] += d * F
            row["gamma"] += gm
            row["vega_point"] += vg
            row["gross_notional"] += abs(h.units) * F
        return pd.DataFrame(rows).T
