"""Market-agnostic futures contract description.

Both market adapters produce ``FuturesContract`` objects from exchange or
broker metadata (Databento definition records for CME, the Kite instrument
dump for NSE) so the backtester, risk manager and paper trader never
hard-code contract specifications.

Units
-----
``lot_size``    exchange quantity per lot (NSE NIFTY: 65 from the Jan-2026 series;
                CME ES: 1 - quantities are in contracts)
``multiplier``  currency per 1.0 price point per unit of quantity
                (NSE index futures: 1 rupee per point per unit; CME ES: $50 per point)
P&L of ``n`` lots for a price move ``dp`` = n * lot_size * multiplier * dp.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd


@dataclass(frozen=True)
class FuturesContract:
    symbol: str                  # tradingsymbol / raw_symbol, e.g. NIFTY26JANFUT, ESH6
    underlying: str              # NIFTY, BANKNIFTY, ES
    exchange: str                # NFO, XCME
    expiry: date | None          # None for proxies without expiry (index / ETF data)
    lot_size: int
    tick_size: float
    multiplier: float
    currency: str
    instrument_id: int | None = None   # Kite instrument_token / Databento instrument_id
    source: str = ""                   # where the specification came from

    def notional(self, price: float, lots: float = 1.0) -> float:
        return price * lots * self.lot_size * self.multiplier

    def pnl(self, price_change: float, lots: float) -> float:
        return price_change * lots * self.lot_size * self.multiplier

    @property
    def tick_value(self) -> float:
        return self.tick_size * self.lot_size * self.multiplier

    def days_to_expiry(self, on: date | pd.Timestamp) -> int | None:
        if self.expiry is None:
            return None
        return (pd.Timestamp(self.expiry) - pd.Timestamp(on).normalize().tz_localize(None)).days
