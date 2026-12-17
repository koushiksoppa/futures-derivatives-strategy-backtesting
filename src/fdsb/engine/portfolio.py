"""Contract-level portfolio accounting with daily variation margin.

Futures are marked to market every day: the change in settlement price
times the multiplier is credited/debited to cash (variation margin). P&L
is therefore computed in currency per contract, never from percentage
returns - which is also what keeps the engine correct when a price goes
negative (WTI crude, 20-Apr-2020).
"""

import numpy as np

from fdsb.contracts import get_contract
from fdsb.engine.events import OrderEvent


class Portfolio:
    def __init__(self, symbols, initial_capital, max_margin_to_equity=0.5, buffer=0.1):
        self.symbols = list(symbols)
        self.specs = {s: get_contract(s) for s in self.symbols}
        self.mult = np.array([self.specs[s].multiplier for s in self.symbols])
        self.margin = np.array([self.specs[s].initial_margin for s in self.symbols])
        self.idx = {s: i for i, s in enumerate(self.symbols)}

        self.cash = float(initial_capital)        # equity (futures need no cash outlay)
        self.positions = np.zeros(len(self.symbols), dtype=np.int64)
        self.marks = np.full(len(self.symbols), np.nan)
        self.max_margin_to_equity = max_margin_to_equity
        self.buffer = buffer

        self.day_commission = 0.0
        self.day_slippage = 0.0
        self.day_trades = 0

    # ------------------------------------------------------------ accounting
    @property
    def equity(self):
        return self.cash

    def on_fill(self, fill):
        i = self.idx[fill.symbol]
        mark = self.marks[i]
        if np.isnan(mark):
            mark = fill.fill_price
            self.marks[i] = mark
        # book the trade at the mark; the difference to the fill price is a cost/gain now
        self.cash += fill.quantity * (mark - fill.fill_price) * self.mult[i]
        self.cash -= fill.commission
        self.positions[i] += fill.quantity
        self.day_commission += fill.commission
        self.day_slippage += fill.slippage_cost
        self.day_trades += abs(fill.quantity)

    def mark_to_market(self, closes):
        valid = ~np.isnan(closes)
        first = valid & np.isnan(self.marks)
        self.marks[first] = closes[first]
        move = np.where(valid, closes - self.marks, 0.0)
        pnl = float(np.sum(self.positions * move * self.mult))
        self.cash += pnl
        self.marks = np.where(valid, closes, self.marks)
        return pnl

    def exposures(self):
        notional = self.positions * np.nan_to_num(self.marks) * self.mult
        return {
            "gross_notional": float(np.abs(notional).sum()),
            "net_notional": float(notional.sum()),
            "margin_used": float(np.abs(self.positions) @ self.margin),
        }

    def reset_day(self):
        self.day_commission = self.day_slippage = 0.0
        self.day_trades = 0

    # ------------------------------------------------------------ orders
    def target_orders(self, timestamp, targets, pending):
        """Translate target contracts into orders.

        * scales the whole book down if initial margin would exceed
          ``max_margin_to_equity`` of equity;
        * position inertia: skip trades smaller than ``buffer`` x target
          (cuts turnover from noisy volatility estimates).
        """
        tgt = np.array([targets.get(s, self.positions[i] + pending.get(s, 0))
                        for i, s in enumerate(self.symbols)], dtype=float)
        tgt = np.nan_to_num(tgt)

        margin_needed = np.abs(tgt) @ self.margin
        cap = self.max_margin_to_equity * max(self.equity, 0.0)
        if margin_needed > cap > 0:
            tgt *= cap / margin_needed
        tgt = np.round(tgt).astype(np.int64)

        orders = []
        for i, s in enumerate(self.symbols):
            current = self.positions[i] + pending.get(s, 0)
            delta = int(tgt[i] - current)
            if delta == 0:
                continue
            if tgt[i] != 0 and current != 0 and np.sign(tgt[i]) == np.sign(current) \
                    and abs(delta) <= self.buffer * abs(tgt[i]):
                continue
            orders.append(OrderEvent(timestamp, s, delta))
        return orders
