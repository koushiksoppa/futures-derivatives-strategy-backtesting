"""Demonstration microstructure strategy for the tick engine.

``ImbalanceStrategy`` trades the EWMA of top-of-book (or depth) imbalance:

* ``mode="taker"``  - market order when |signal| > threshold.
* ``mode="maker"``  - join the touch with a limit order on the signal side;
                       cancel if unfilled after ``order_timeout_s``.

Positions are closed with a market order after ``hold_s`` seconds. One
position / working order at a time, fixed size. This is a research probe of
whether book imbalance is *tradable* after spread, fees and latency - not a
claim of profitability.
"""

import numpy as np

from fdsb.tick.engine import TickStrategy
from fdsb.tick.features import IncrementalImbalance


class ImbalanceStrategy(TickStrategy):
    def __init__(self, threshold=0.4, hold_s=10.0, qty=1, mode="taker", halflife_events=20,
                 n_levels=1, order_timeout_s=2.0, cooldown_s=1.0):
        self.threshold, self.qty, self.mode = threshold, qty, mode
        self.hold_ns = int(hold_s * 1e9)
        self.timeout_ns = int(order_timeout_s * 1e9)
        self.cooldown_ns = int(cooldown_s * 1e9)
        self.signal = IncrementalImbalance(halflife_events, n_levels)

    def on_start(self, ctx):
        self.entry_order = None
        self.entry_order_ts = None
        self.position_since = None
        self.exit_sent = False
        self.next_allowed = 0

    def on_fill(self, ctx, fill):
        if ctx.position != 0 and self.position_since is None:
            self.position_since = fill.ts_exec
        if ctx.position == 0:
            self.position_since = None
            self.exit_sent = False
            self.next_allowed = fill.ts_exec + self.cooldown_ns

    def on_event(self, ctx):
        if ctx.event_type == 0:
            self.signal.update(ctx.bid_sz, ctx.ask_sz)
        t = ctx.t

        # manage an open position: exit after the holding period
        if ctx.position != 0:
            held_long_enough = self.position_since is not None and t - self.position_since >= self.hold_ns
            if held_long_enough:
                live = ctx.open_orders
                if not self.exit_sent:
                    for oid in live:          # cancel any unfilled part of a passive entry
                        ctx.cancel(oid)
                    self.exit_sent = True
                    live = {}
                if not live:                  # (re)send exit; covers partial exit fills
                    ctx.submit_market(-int(np.sign(ctx.position)), abs(ctx.position))
            return

        # manage a working passive entry
        if self.entry_order is not None:
            if self.entry_order not in ctx.open_orders:
                self.entry_order = None
            elif t - self.entry_order_ts >= self.timeout_ns:
                ctx.cancel(self.entry_order)
                self.entry_order = None
            return

        if t < self.next_allowed or self.exit_sent:
            return
        s = self.signal.value
        if abs(s) < self.threshold:
            return
        side = 1 if s > 0 else -1
        if self.mode == "taker":
            self.entry_order = ctx.submit_market(side, self.qty)
        else:
            px = ctx.bid_px[0] if side > 0 else ctx.ask_px[0]
            self.entry_order = ctx.submit_limit(side, self.qty, px)
        self.entry_order_ts = t
