"""Order objects, order-state machine and the broker interface.

The same ``Order`` / ``Fill`` objects flow through the candle backtester,
the paper broker and the (disabled-by-default) Kite live broker, so
strategies never know which one executes them.

State machine::

    NEW -> REJECTED                       (risk or validation failure)
    NEW -> OPEN -> PARTIALLY_FILLED -> FILLED
                 \\-> CANCELLED / EXPIRED (remaining quantity)
"""

from __future__ import annotations

import enum
import itertools
from dataclasses import dataclass, field
from typing import Protocol


class OrderType(str, enum.Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"          # stop-market (Kite: SL-M)


class OrderStatus(str, enum.Enum):
    NEW = "NEW"
    OPEN = "OPEN"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


TERMINAL = {OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.REJECTED, OrderStatus.EXPIRED}
_ids = itertools.count(1)


@dataclass
class Order:
    symbol: str
    side: int                       # +1 buy, -1 sell
    lots: float
    order_type: OrderType = OrderType.MARKET
    limit_price: float | None = None
    stop_price: float | None = None
    tag: str = ""
    ts_created: int = 0             # decision time (ns): the data the strategy had seen
    id: int = field(default_factory=lambda: next(_ids))
    status: OrderStatus = OrderStatus.NEW
    filled_lots: float = 0.0
    avg_fill_price: float = 0.0
    reject_reason: str = ""
    broker_order_id: str = ""

    @property
    def remaining(self) -> float:
        return self.lots - self.filled_lots

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL

    def validate(self) -> str:
        if self.side not in (1, -1):
            return "side must be +1 or -1"
        if not self.lots > 0:
            return "lots must be positive"
        if self.order_type == OrderType.LIMIT and not (self.limit_price and self.limit_price > 0):
            return "limit order needs a positive limit_price"
        if self.order_type == OrderType.STOP and not (self.stop_price and self.stop_price > 0):
            return "stop order needs a positive stop_price"
        return ""

    def apply_fill(self, lots: float, price: float):
        total = self.filled_lots + lots
        self.avg_fill_price = (self.avg_fill_price * self.filled_lots + price * lots) / total
        self.filled_lots = total
        self.status = OrderStatus.FILLED if self.remaining <= 1e-9 else OrderStatus.PARTIALLY_FILLED


@dataclass
class Fill:
    order_id: int
    symbol: str
    side: int
    lots: float
    price: float
    fees: float
    ts_decision: int                # when the strategy decided (data it had seen)
    ts_exec: int                    # when the fill happened (always > ts_decision)
    reason: str = ""                # entry / exit / stop / target / roll / flatten


class Broker(Protocol):
    """Execution venue: candle backtester, PaperBroker or KiteLiveBroker."""

    def submit(self, order: Order) -> Order: ...
    def cancel(self, order_id: int) -> Order | None: ...
    def open_orders(self) -> list[Order]: ...
