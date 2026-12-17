"""Inter-market spread mean reversion (relative value).

Trades the residual of one futures contract against another (e.g. 5Y vs
10Y Treasury futures = a curve trade; gold vs silver; ES vs NQ), using a
rolling hedge ratio estimated on *dollar* price changes so both legs are
in P&L units.
"""

import numpy as np
import pandas as pd

from fdsb.contracts import get_contract


class SpreadMeanReversion:
    def __init__(self, leg_y, leg_x, lookback=120, z_window=40, entry_z=2.0,
                 exit_z=0.0, stop_z=4.0, risk_fraction=0.10):
        self.y, self.x = leg_y, leg_x
        self.lookback, self.z_window = lookback, z_window
        self.entry_z, self.exit_z, self.stop_z = entry_z, exit_z, stop_z
        self.risk_fraction = risk_fraction
        self.state = 0

    def prepare(self, bars):
        close = bars["close"]
        my, mx = get_contract(self.y).multiplier, get_contract(self.x).multiplier
        dy, dx = close[self.y] * my, close[self.x] * mx  # $ value of one contract

        # hedge ratio: contracts of x per contract of y from $ changes
        cov = dy.diff().rolling(self.lookback).cov(dx.diff())
        var = dx.diff().rolling(self.lookback).var()
        self.hedge = cov / var

        spread = dy - self.hedge * dx
        mean = spread.rolling(self.z_window).mean()
        std = spread.rolling(self.z_window).std()
        self.z = (spread - mean) / std
        self.spread_vol = (dy.diff() - self.hedge * dx.diff()).rolling(self.lookback).std() * np.sqrt(252)

        self._z, self._h, self._v = self.z.to_numpy(), self.hedge.to_numpy(), self.spread_vol.to_numpy()

    def on_bar(self, i, ts, bars, portfolio):
        z, h, v = self._z[i], self._h[i], self._v[i]
        if np.isnan(z) or np.isnan(h) or np.isnan(v) or v <= 0:
            self.state = 0
            return {self.y: 0, self.x: 0}

        if self.state == 0:
            if -self.stop_z < z <= -self.entry_z:
                self.state = 1
            elif self.entry_z <= z < self.stop_z:
                self.state = -1
        elif self.state == 1 and (z >= -self.exit_z or z <= -self.stop_z):
            self.state = 0
        elif self.state == -1 and (z <= self.exit_z or z >= self.stop_z):
            self.state = 0

        units = self.state * portfolio.equity * self.risk_fraction / v
        return {self.y: units, self.x: -units * h}
