"""Strategy base class for the event-driven engine.

Signals are pre-computed vectorially in ``prepare`` using only rolling /
lagged operations, then read row-by-row in ``on_bar``. The causality test
in ``tests/test_strategies.py`` verifies that the pre-computed signal at
bar i equals the signal recomputed on data truncated at bar i.
"""

import numpy as np
import pandas as pd

from fdsb.strategies.sizing import dollar_vol_per_contract


class SignalStrategy:
    """Turns a forecast in [-1, 1] into vol-targeted contract targets."""

    def __init__(self, target_vol=0.15, rebalance_every=1, idm_cap=2.5):
        self.target_vol = target_vol
        self.rebalance_every = rebalance_every
        self.idm_cap = idm_cap

    # subclasses implement
    def forecast(self, bars) -> pd.DataFrame:
        raise NotImplementedError

    def prepare(self, bars):
        self.signal = self.forecast(bars).reindex(bars["close"].index)
        self.dollar_vol = dollar_vol_per_contract(bars["close"])
        self._sig = self.signal.to_numpy()
        self._dv = self.dollar_vol.to_numpy()
        self._cols = list(bars["close"].columns)

    def on_bar(self, i, ts, bars, portfolio):
        if i % self.rebalance_every:
            return None
        sig, dv = self._sig[i], self._dv[i]
        active = ~np.isnan(sig) & ~np.isnan(dv) & (dv > 0)
        n = active.sum()
        if n == 0:
            return {s: 0 for s in self._cols}
        idm = min(np.sqrt(n), self.idm_cap)
        budget = max(portfolio.equity, 0.0) * self.target_vol * idm / n
        targets = {}
        for j, s in enumerate(self._cols):
            targets[s] = sig[j] * budget / dv[j] if active[j] else 0.0
        return targets
