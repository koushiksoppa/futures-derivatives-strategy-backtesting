"""Event types flowing through the event-driven backtester.

    MarketEvent -> Strategy -> SignalEvent (target contracts)
    -> Portfolio -> OrderEvent -> ExecutionHandler -> FillEvent -> Portfolio
"""

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class MarketEvent:
    timestamp: pd.Timestamp
    type: str = field(default="MARKET", init=False)


@dataclass
class SignalEvent:
    timestamp: pd.Timestamp
    targets: dict               # symbol -> target position (contracts, signed)
    type: str = field(default="SIGNAL", init=False)


@dataclass
class OrderEvent:
    timestamp: pd.Timestamp
    symbol: str
    quantity: int               # signed contracts
    order_type: str = "MKT"
    type: str = field(default="ORDER", init=False)


@dataclass
class FillEvent:
    timestamp: pd.Timestamp
    symbol: str
    quantity: int
    fill_price: float
    commission: float
    slippage_cost: float
    type: str = field(default="FILL", init=False)
