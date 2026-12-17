"""Simulated execution with realistic futures frictions.

* Orders generated at the close of bar t are filled at the *open* of bar
  t + latency_bars (default 1) - no same-bar fills, no look-ahead.
* Slippage is charged in ticks: a fixed component plus an impact term
  that grows with order size relative to average daily volume
  (square-root market impact).
* Commission is charged per contract per side.
"""

import numpy as np

from fdsb.contracts import get_contract
from fdsb.engine.events import FillEvent


class SimulatedExecution:
    def __init__(self, slippage_ticks=1.0, impact_coef=0.1, latency_bars=1):
        self.slippage_ticks = slippage_ticks
        self.impact_coef = impact_coef
        self.latency_bars = latency_bars

    def fill(self, order, bar_open, adv=None):
        spec = get_contract(order.symbol)
        side = np.sign(order.quantity)
        qty = abs(order.quantity)

        ticks = self.slippage_ticks
        if adv and adv > 0:
            # sqrt impact, in ticks: 0.1 * sqrt(qty / adv) * 100 ticks
            ticks += self.impact_coef * np.sqrt(qty / adv) * 100
        price = bar_open + side * ticks * spec.tick_size

        return FillEvent(
            timestamp=order.timestamp,
            symbol=order.symbol,
            quantity=order.quantity,
            fill_price=price,
            commission=spec.commission * qty,
            slippage_cost=ticks * spec.tick_value * qty,
        )
