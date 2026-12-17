"""Event-driven daily backtest loop."""

from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

from fdsb.config import INITIAL_CAPITAL
from fdsb.engine.events import MarketEvent, SignalEvent
from fdsb.engine.execution import SimulatedExecution
from fdsb.engine.portfolio import Portfolio


@dataclass
class BacktestResult:
    name: str
    equity: pd.Series
    daily: pd.DataFrame          # pnl, costs, exposures per day
    positions: pd.DataFrame      # contracts held at each close
    trades: pd.DataFrame         # every fill

    @property
    def returns(self):
        return self.equity.pct_change().fillna(0.0).rename(self.name)


class Backtester:
    """Drives MarketEvents through strategy -> portfolio -> execution.

    Strategies implement::

        prepare(bars)                       # optional, vectorised pre-compute
        on_bar(i, timestamp, bars, portfolio) -> dict | None   # target contracts

    ``on_bar`` is called after the close of bar i; resulting orders are
    filled at the open of bar i + latency.
    """

    def __init__(self, bars, strategy, initial_capital=INITIAL_CAPITAL,
                 execution=None, max_margin_to_equity=0.5, buffer=0.1, name=None):
        self.bars = bars
        self.symbols = list(bars["close"].columns)
        self.strategy = strategy
        self.execution = execution or SimulatedExecution()
        self.portfolio = Portfolio(self.symbols, initial_capital, max_margin_to_equity, buffer)
        self.name = name or type(strategy).__name__
        self.adv = bars["volume"].rolling(20, min_periods=5).mean().shift(1)

    def run(self):
        bars, pf = self.bars, self.portfolio
        index = bars["close"].index
        opens = bars["open"].to_numpy()
        closes = bars["close"].to_numpy()
        adv = self.adv.to_numpy()
        col = {s: j for j, s in enumerate(self.symbols)}

        if hasattr(self.strategy, "prepare"):
            self.strategy.prepare(bars)

        queue = deque()          # (due_bar_index, OrderEvent)
        daily, pos_hist, fills = [], [], []

        for i, ts in enumerate(index):
            pf.reset_day()
            _ = MarketEvent(ts)

            # 1) fills at today's open for orders that are due
            still_pending = deque()
            while queue:
                due, order = queue.popleft()
                j = col[order.symbol]
                if due > i or np.isnan(opens[i, j]):
                    still_pending.append((due, order))
                    continue
                fill = self.execution.fill(order, opens[i, j], adv[i, j])
                fill.timestamp = ts
                pf.on_fill(fill)
                fills.append(fill)
            queue = still_pending

            # 2) end-of-day settlement
            pnl = pf.mark_to_market(closes[i])

            # 3) strategy decision with data up to today's close
            targets = self.strategy.on_bar(i, ts, bars, pf)
            if targets:
                signal = SignalEvent(ts, targets)
                pending = {}
                for _, o in queue:
                    pending[o.symbol] = pending.get(o.symbol, 0) + o.quantity
                for order in pf.target_orders(ts, signal.targets, pending):
                    queue.append((i + self.execution.latency_bars, order))

            daily.append({"date": ts, "equity": pf.equity, "pnl": pnl,
                          "commission": pf.day_commission, "slippage": pf.day_slippage,
                          "contracts_traded": pf.day_trades, **pf.exposures()})
            pos_hist.append(pf.positions.copy())

        daily = pd.DataFrame(daily).set_index("date")
        trades = pd.DataFrame([{
            "date": f.timestamp, "symbol": f.symbol, "quantity": f.quantity,
            "price": f.fill_price, "commission": f.commission, "slippage": f.slippage_cost,
        } for f in fills])
        return BacktestResult(
            name=self.name,
            equity=daily["equity"].rename(self.name),
            daily=daily,
            positions=pd.DataFrame(pos_hist, index, self.symbols),
            trades=trades,
        )
