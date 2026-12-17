"""Managed-futures style trend following."""

import numpy as np
import pandas as pd

from fdsb.strategies.base import SignalStrategy


def _scaled_price_vol(close, span=36):
    return close.diff().ewm(span=span, min_periods=20).std()


class TimeSeriesMomentum(SignalStrategy):
    """Ensemble of EWMA crossovers (Carver / AQR style), risk-normalised.

    For each (fast, slow) pair the raw forecast is
    (EWMA_fast - EWMA_slow) / price-change volatility, scaled to an
    average absolute value of ~1 and capped at +/-2, then averaged and
    rescaled so the combined forecast also averages ~1 in absolute value
    (so realised risk is close to the volatility target).
    """

    def __init__(self, speeds=((8, 32), (16, 64), (32, 128), (64, 256)), cap=2.0, **kw):
        super().__init__(**kw)
        self.speeds = speeds
        self.cap = cap

    def forecast(self, bars):
        close = bars["close"]
        vol = _scaled_price_vol(close)
        forecasts = []
        for fast, slow in self.speeds:
            raw = (close.ewm(span=fast, min_periods=slow).mean()
                   - close.ewm(span=slow, min_periods=slow).mean()) / vol
            # scale with an *expanding* mean abs value -> no look-ahead
            scale = raw.abs().expanding(min_periods=252).mean()
            forecasts.append((raw / scale).clip(-self.cap, self.cap))
        combined = sum(forecasts) / len(forecasts)
        combined = combined / combined.abs().expanding(min_periods=252).mean()
        return combined.clip(-self.cap, self.cap)


class DonchianBreakout(SignalStrategy):
    """Turtle-style channel breakout: long above the N-day high, short
    below the N-day low, exit on the opposite M-day channel."""

    def __init__(self, entry=55, exit=20, **kw):
        super().__init__(**kw)
        self.entry, self.exit = entry, exit

    def forecast(self, bars):
        close, high, low = bars["close"], bars["high"], bars["low"]
        hi_entry = high.rolling(self.entry).max().shift(1)
        lo_entry = low.rolling(self.entry).min().shift(1)
        hi_exit = high.rolling(self.exit).max().shift(1)
        lo_exit = low.rolling(self.exit).min().shift(1)

        out = np.zeros(close.shape)
        c, he, le, hx, lx = (x.to_numpy() for x in (close, hi_entry, lo_entry, hi_exit, lo_exit))
        state = np.zeros(close.shape[1])
        for t in range(len(close)):
            for j in range(close.shape[1]):
                if np.isnan(he[t, j]) or np.isnan(c[t, j]):
                    continue
                if state[j] == 0:
                    if c[t, j] > he[t, j]:
                        state[j] = 1
                    elif c[t, j] < le[t, j]:
                        state[j] = -1
                elif state[j] == 1 and c[t, j] < lx[t, j]:
                    state[j] = 0
                elif state[j] == -1 and c[t, j] > hx[t, j]:
                    state[j] = 0
            out[t] = state
        return pd.DataFrame(out, close.index, close.columns).where(hi_entry.notna())


class BuyAndHold(SignalStrategy):
    """Constant long risk (vol-targeted): the benchmark for trend."""

    def forecast(self, bars):
        return pd.DataFrame(1.0, bars["close"].index, bars["close"].columns).where(bars["close"].notna())
