"""Expiry settlement of option positions from explicit, contract-specific terms.

Nothing about settlement is assumed. Each contract needs ``SettlementTerms``
(exercise style, cash or physical settlement, what the settlement price is,
and where those terms came from) and a final settlement price supplied by
the caller from exchange data. Expiry dates come from the contract identity
(i.e. from the contract master), never from weekday rules.

What is implemented
-------------------
* **Cash-settled European options** (e.g. NSE index options): an
  in-the-money option settles at ``units * intrinsic(final settlement price)``
  - long positions receive, short positions pay; out-of-the-money options
  expire worthless. An optional ``exercise_tax`` (rate on the intrinsic value
  of long exercised options, e.g. a securities transaction tax) is applied
  only when its rate is passed.

What is refused (listed in ``unsettled`` with the reason, never guessed)
------------------------------------------------------------------------
* **Physical settlement** (e.g. NSE stock options, which settle by delivery):
  not implemented - delivery obligations, delivery margins and the
  underlying stock position are outside this module.
* **American exercise**: early exercise is not modelled; such contracts are
  settled at expiry only if ``allow_american_at_expiry=True``, and flagged.
* Missing terms or a missing final settlement price.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date

import pandas as pd

from fdsb.events.contracts import ContractId, ContractKind, OptionType

EXERCISE_STYLES = ("european", "american")
SETTLEMENTS = ("cash", "physical")


@dataclass(frozen=True)
class SettlementTerms:
    contract_key: str
    exercise_style: str
    settlement: str
    price_basis: str            # what the final settlement price is, e.g. "exchange final settlement price"
    source: str                 # where these terms came from (circular, contract specification, file)

    def __post_init__(self):
        if self.exercise_style not in EXERCISE_STYLES:
            raise ValueError(f"exercise_style must be one of {EXERCISE_STYLES}")
        if self.settlement not in SETTLEMENTS:
            raise ValueError(f"settlement must be one of {SETTLEMENTS}")
        if not self.price_basis or not self.source:
            raise ValueError("price_basis and source are required - settlement terms are never assumed")
        ContractId.from_key(self.contract_key)


@dataclass
class SettlementResult:
    settled: pd.DataFrame       # one row per settled contract
    unsettled: pd.DataFrame     # contract, lots, reason
    cash_flow: float            # total settlement cash (+ received / - paid), after exercise tax

    @property
    def complete(self) -> bool:
        return self.unsettled.empty


def settle_at_expiry(positions: Mapping[str, float], sizes: Mapping[str, tuple], terms: Mapping[str, SettlementTerms],
                     settlement_prices: Mapping[str, float], on: date | str,
                     exercise_tax_rate: float | None = None, allow_american_at_expiry: bool = False
                     ) -> SettlementResult:
    """Settle option positions that expire on or before ``on``.

    positions          {contract key: signed lots}
    sizes              {contract key: (lot_size, multiplier)}
    terms              {contract key: SettlementTerms}
    settlement_prices  {contract key or underlying: final settlement price}
    """
    on = pd.Timestamp(on).date()
    settled, unsettled = [], []
    for key, lots in positions.items():
        if not lots:
            continue
        c = ContractId.from_key(key)
        if c.kind is not ContractKind.OPTION or c.expiry > on:
            continue
        t = terms.get(key)
        price = settlement_prices.get(key, settlement_prices.get(c.underlying))
        reason = None
        if t is None:
            reason = "no settlement terms"
        elif t.settlement == "physical":
            reason = "physical settlement not supported"
        elif t.exercise_style == "american" and not allow_american_at_expiry:
            reason = "american exercise: early exercise not modelled"
        elif price is None:
            reason = "no final settlement price"
        elif key not in sizes:
            reason = "no lot size / multiplier"
        if reason:
            unsettled.append({"contract": key, "lots": lots, "expiry": c.expiry, "reason": reason})
            continue
        lot_size, mult = sizes[key]
        k = float(c.strike)
        intr = max(price - k, 0.0) if c.option_type is OptionType.CALL else max(k - price, 0.0)
        units = lots * lot_size * mult
        cash = units * intr
        tax = exercise_tax_rate * cash if (exercise_tax_rate and lots > 0 and intr > 0) else 0.0
        settled.append({"contract": key, "lots": lots, "expiry": c.expiry, "settlement_price": price, "strike": k,
                        "intrinsic": intr, "exercised": intr > 0, "cash": cash, "exercise_tax": tax,
                        "net_cash": cash - tax, "exercise_style": t.exercise_style, "terms_source": t.source,
                        "flag": "american settled at expiry only" if t.exercise_style == "american" else ""})
    s = pd.DataFrame(settled, columns=["contract", "lots", "expiry", "settlement_price", "strike", "intrinsic",
                                       "exercised", "cash", "exercise_tax", "net_cash", "exercise_style",
                                       "terms_source", "flag"])
    u = pd.DataFrame(unsettled, columns=["contract", "lots", "expiry", "reason"])
    return SettlementResult(s, u, float(s["net_cash"].sum()) if len(s) else 0.0)
