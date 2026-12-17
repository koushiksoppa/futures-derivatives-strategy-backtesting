"""Transaction-cost models (all rates configurable; defaults dated and sourced).

``ZerodhaFuturesCharges`` - NSE equity/index futures through Zerodha.
Defaults transcribed from https://zerodha.com/charges/ on 2026-12-17:
  brokerage     0.03% of turnover or Rs 20 per executed order, whichever is lower
  STT           0.05% on the sell side
  exchange txn  0.00183% (NSE)
  SEBI fee      Rs 10 per crore
  stamp duty    0.002% (Rs 200 per crore) on the buy side
  IPFT          Rs 0.01 per crore
  GST           18% on (brokerage + SEBI fee + exchange transaction charges)
These change with regulation and pricing - override the dataclass fields
instead of editing code. Exchange-side rates differ between NSE and BSE.

``PerContractCharges`` - CME-style per-contract commission + exchange fee.
"""

from __future__ import annotations

from dataclasses import dataclass

CRORE = 1e7


@dataclass(frozen=True)
class ZerodhaFuturesCharges:
    brokerage_rate: float = 0.0003
    brokerage_cap: float = 20.0
    stt_sell_rate: float = 0.0005
    exchange_txn_rate: float = 0.0000183
    sebi_per_crore: float = 10.0
    stamp_buy_rate: float = 0.00002
    ipft_per_crore: float = 0.01
    gst_rate: float = 0.18
    as_of: str = "2026-12-17"
    source: str = "https://zerodha.com/charges/ (Equity Futures)"

    def order_cost(self, side: int, turnover: float) -> dict:
        """Charges for one executed order. ``side`` +1 buy / -1 sell; turnover in rupees."""
        brokerage = min(self.brokerage_rate * turnover, self.brokerage_cap)
        stt = self.stt_sell_rate * turnover if side < 0 else 0.0
        txn = self.exchange_txn_rate * turnover
        sebi = self.sebi_per_crore * turnover / CRORE
        stamp = self.stamp_buy_rate * turnover if side > 0 else 0.0
        ipft = self.ipft_per_crore * turnover / CRORE
        gst = self.gst_rate * (brokerage + sebi + txn)
        parts = {"brokerage": brokerage, "stt": stt, "exchange_txn": txn, "sebi": sebi,
                 "stamp": stamp, "ipft": ipft, "gst": gst}
        parts["total"] = sum(parts.values())
        return parts

    def __call__(self, side: int, quantity: float, price: float, contract) -> float:
        turnover = abs(quantity) * contract.lot_size * contract.multiplier * price
        return self.order_cost(side, turnover)["total"]


@dataclass(frozen=True)
class PerContractCharges:
    """Commission + exchange fee per contract (lot) per side, e.g. CME ES $2 + $1.38."""
    commission: float = 2.0
    exchange_fee: float = 0.0

    def __call__(self, side: int, quantity: float, price: float, contract) -> float:
        return abs(quantity) * (self.commission + self.exchange_fee)


# Zerodha equity *intraday* rates (same source, 2026-12-17) - used for the NIFTYBEES ETF proxy study
ZERODHA_EQUITY_INTRADAY = ZerodhaFuturesCharges(
    stt_sell_rate=0.00025, exchange_txn_rate=0.0000307, stamp_buy_rate=0.00003,
    source="https://zerodha.com/charges/ (Equity intraday)")
