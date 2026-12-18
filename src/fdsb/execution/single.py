"""Run an existing single-instrument ``TickStrategy`` inside the multi-instrument engine.

``SingleInstrumentStrategy(strategy, key)`` gives the wrapped strategy the
``fdsb.tick.engine.Context`` interface for contract ``key`` (book, position,
open orders, order entry). It lets every existing tick strategy trade one
contract of a multi-contract replay unchanged, and is how the engines are
checked against each other: on one contract with the same configuration the
multi-instrument engine reproduces ``TickBacktester``'s fills exactly.
"""

from __future__ import annotations

from fdsb.execution.engine import MultiStrategy


class _SingleContext:
    def __init__(self, ctx, key, counter):
        self._c, self._k, self._n = ctx, key, counter

    @property
    def index(self):
        return self._n[0]

    t = property(lambda self: self._c.t)
    event_type = property(lambda self: self._c.event_type)
    last_trade = property(lambda self: self._c.last_trade)
    bid_px = property(lambda self: self._c.book(self._k).bid_px)
    bid_sz = property(lambda self: self._c.book(self._k).bid_sz)
    ask_px = property(lambda self: self._c.book(self._k).ask_px)
    ask_sz = property(lambda self: self._c.book(self._k).ask_sz)
    position = property(lambda self: self._c.position(self._k))
    open_orders = property(lambda self: self._c.open_orders(self._k))

    def equity(self):
        return self._c.equity()

    def submit_market(self, side, qty):
        return self._c.submit_market(self._k, side, qty)

    def submit_limit(self, side, qty, price):
        return self._c.submit_limit(self._k, side, qty, price)

    def cancel(self, order_id):
        return self._c.cancel(order_id)


class SingleInstrumentStrategy(MultiStrategy):
    def __init__(self, strategy, key: str):
        self.strategy, self.key = strategy, key
        self._n = [-1]
        self._ctx = None

    def _view(self, ctx):
        if self._ctx is None:
            self._ctx = _SingleContext(ctx, self.key, self._n)
        return self._ctx

    def on_start(self, ctx):
        self.strategy.on_start(self._view(ctx))

    def on_event(self, ctx, instrument):
        if instrument == self.key:
            self._n[0] = ctx._e.events_seen[self.key] - 1
            self.strategy.on_event(self._view(ctx))

    def on_fill(self, ctx, fill):
        if fill.instrument == self.key:
            self.strategy.on_fill(self._view(ctx), fill)
