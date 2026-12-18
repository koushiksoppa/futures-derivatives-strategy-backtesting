"""Configurable transaction costs for option legs.

``OptionChargeSchedule`` follows the usual structure of Indian options
charges - brokerage per order, a tax on the sell-side premium, exchange and
regulatory charges on premium turnover, stamp duty on the buy side and GST
on brokerage + exchange + regulatory charges - but **ships no rates**: every
rate must be supplied, with the date and source it was taken from, because
these rates change by regulation and broker. (Tax on exercised options is
applied at settlement, ``fdsb.options.settlement``.)

It is a cost callable for ``fdsb.execution.InstrumentSpec(fee=...)``:
``schedule(side, lots, price, spec)`` with premium turnover
``lots * spec.lot_size * spec.multiplier * price``. The engine charges costs
per fill, so an order filled in several parts pays the per-order brokerage on
each part (a conservative simplification).
"""

from __future__ import annotations

from dataclasses import dataclass

CRORE = 1e7


@dataclass(frozen=True)
class OptionChargeSchedule:
    brokerage_per_order: float
    sell_premium_tax_rate: float       # e.g. securities transaction tax on sold premium
    exchange_txn_rate: float           # on premium turnover
    regulatory_per_crore: float        # e.g. SEBI fee per crore of turnover
    stamp_buy_rate: float              # on buy-side premium turnover
    gst_rate: float                    # on brokerage + exchange + regulatory charges
    as_of: str
    source: str

    def __post_init__(self):
        rates = [self.brokerage_per_order, self.sell_premium_tax_rate, self.exchange_txn_rate,
                 self.regulatory_per_crore, self.stamp_buy_rate, self.gst_rate]
        if any(r < 0 for r in rates):
            raise ValueError("charges cannot be negative")
        if not self.as_of or not self.source:
            raise ValueError("as_of and source are required - rates must be traceable")

    def breakdown(self, side: int, turnover: float) -> dict:
        brokerage = self.brokerage_per_order if turnover > 0 else 0.0
        tax = self.sell_premium_tax_rate * turnover if side < 0 else 0.0
        txn = self.exchange_txn_rate * turnover
        reg = self.regulatory_per_crore * turnover / CRORE
        stamp = self.stamp_buy_rate * turnover if side > 0 else 0.0
        gst = self.gst_rate * (brokerage + txn + reg)
        parts = {"brokerage": brokerage, "sell_premium_tax": tax, "exchange_txn": txn, "regulatory": reg,
                 "stamp": stamp, "gst": gst}
        parts["total"] = sum(parts.values())
        return parts

    def __call__(self, side: int, lots: float, price: float, spec) -> float:
        turnover = abs(lots) * spec.lot_size * spec.multiplier * price
        return self.breakdown(side, turnover)["total"]
