"""Bar-strategy interface and the strategy library.

A strategy maps the bars seen so far to a ``Signal``: desired direction
(-1 / 0 / +1) plus optional protective stop and take-profit prices. Sizing,
risk checks and execution belong to the backtester / paper trader, so the
same strategy object runs unchanged in both.

Causality contract: ``prepare(bars)`` may only use rolling / expanding /
shifted computations (value at row i depends on rows <= i). This is
enforced by tests that recompute features on truncated data. ``on_bar(i)``
reads row i only after bar i has closed. Execution happens later
(next bar open at the earliest).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Signal:
    direction: int                 # -1 short, 0 flat, +1 long
    stop: float | None = None      # protective stop price (absolute)
    target: float | None = None    # take-profit price (absolute)


class DataRequirementError(ValueError):
    """The strategy needs a field the dataset does not contain (e.g. depth)."""


class BarStrategy:
    name = "base"
    requires: tuple = ("open", "high", "low", "close")
    warmup = 1

    def params(self) -> dict:
        return {k: v for k, v in vars(self).items() if not k.startswith("_")}

    def check_data(self, bars: pd.DataFrame):
        for c in self.requires:
            if c not in bars or bars[c].isna().all():
                raise DataRequirementError(f"{self.name} needs '{c}', which this dataset does not provide")

    def prepare(self, bars: pd.DataFrame) -> None:
        self.check_data(bars)

    def on_bar(self, i: int) -> Signal | None:
        raise NotImplementedError


def _atr(bars, n):
    h, l, c = bars["high"], bars["low"], bars["close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def _px(bars):
    """Indicator price: back-adjusted continuous close if present, else close."""
    return bars["signal_close"] if "signal_close" in bars and bars["signal_close"].notna().any() else bars["close"]


class MovingAverageCrossover(BarStrategy):
    """Trend following: long when the fast EMA is above the slow EMA (short below if allowed).

    Intuition: futures returns show time-series persistence over weeks to months
    (Moskowitz, Ooi & Pedersen 2012); EMA crossovers are a smooth way to ride it.
    Exit: opposite crossover, or ATR stop.
    """
    name = "ma_crossover"

    def __init__(self, fast=20, slow=100, allow_short=False, stop_atr=3.0, atr_n=20):
        self.fast, self.slow, self.allow_short, self.stop_atr, self.atr_n = fast, slow, allow_short, stop_atr, atr_n
        self.warmup = slow

    def prepare(self, bars):
        super().prepare(bars)
        p = _px(bars)
        f = p.ewm(span=self.fast, adjust=False, min_periods=self.fast).mean()
        s = p.ewm(span=self.slow, adjust=False, min_periods=self.slow).mean()
        d = np.sign(f - s)
        if not self.allow_short:
            d = d.clip(lower=0)
        self._dir = d.fillna(0).to_numpy()
        self._atr = _atr(bars, self.atr_n).to_numpy()
        self._close = bars["close"].to_numpy()

    def on_bar(self, i):
        d = int(self._dir[i])
        stop = None
        if d and np.isfinite(self._atr[i]):
            stop = self._close[i] - d * self.stop_atr * self._atr[i]
        return Signal(d, stop=stop)


class TimeSeriesMomentum(BarStrategy):
    """Go with the sign of the trailing ``lookback``-bar return if it exceeds ``threshold``.

    Intuition: slow information diffusion and hedging flows make past returns
    weakly predictive of future returns in index futures. Exit when the sign
    flips or the return falls inside the threshold band; ATR stop.
    """
    name = "momentum"

    def __init__(self, lookback=60, threshold=0.0, allow_short=False, stop_atr=3.0, atr_n=20):
        self.lookback, self.threshold, self.allow_short = lookback, threshold, allow_short
        self.stop_atr, self.atr_n = stop_atr, atr_n
        self.warmup = lookback + 1

    def prepare(self, bars):
        super().prepare(bars)
        r = _px(bars).pct_change(self.lookback)
        d = np.where(r > self.threshold, 1, np.where(r < -self.threshold, -1, 0))
        if not self.allow_short:
            d = np.maximum(d, 0)
        self._dir = np.where(r.notna(), d, 0)
        self._atr = _atr(bars, self.atr_n).to_numpy()
        self._close = bars["close"].to_numpy()

    def on_bar(self, i):
        d = int(self._dir[i])
        stop = self._close[i] - d * self.stop_atr * self._atr[i] if d and np.isfinite(self._atr[i]) else None
        return Signal(d, stop=stop)


class MeanReversion(BarStrategy):
    """Fade stretched moves: long when the z-score of price vs its rolling mean < -entry_z.

    Intuition: short-horizon over-reaction and liquidity-provision premia make
    large deviations partially revert. Exit when z recovers above -exit_z
    (mirror for shorts); take-profit at the rolling mean; ATR stop.
    """
    name = "mean_reversion"

    def __init__(self, lookback=20, entry_z=2.0, exit_z=0.0, allow_short=False, stop_atr=3.0, atr_n=20):
        self.lookback, self.entry_z, self.exit_z, self.allow_short = lookback, entry_z, exit_z, allow_short
        self.stop_atr, self.atr_n = stop_atr, atr_n
        self.warmup = lookback

    def prepare(self, bars):
        super().prepare(bars)
        p = _px(bars)
        mean = p.rolling(self.lookback, min_periods=self.lookback).mean()
        std = p.rolling(self.lookback, min_periods=self.lookback).std()
        self._z = ((p - mean) / std).to_numpy()
        self._mean_gap = (mean - p).to_numpy()      # distance to the mean in indicator-price units
        self._atr = _atr(bars, self.atr_n).to_numpy()
        self._close = bars["close"].to_numpy()
        self._state = 0

    def on_bar(self, i):
        z = self._z[i]
        if not np.isfinite(z):
            self._state = 0
            return Signal(0)
        if self._state == 0:
            if z < -self.entry_z:
                self._state = 1
            elif z > self.entry_z and self.allow_short:
                self._state = -1
        elif self._state == 1 and z > -self.exit_z:
            self._state = 0
        elif self._state == -1 and z < self.exit_z:
            self._state = 0
        d = self._state
        if not d:
            return Signal(0)
        stop = self._close[i] - d * self.stop_atr * self._atr[i] if np.isfinite(self._atr[i]) else None
        target = self._close[i] + self._mean_gap[i] if d * self._mean_gap[i] > 0 else None
        return Signal(d, stop=stop, target=target)

    def reset(self):
        self._state = 0


class VWAPReversion(BarStrategy):
    """Intraday: buy when price is ``k`` rolling deviations below session VWAP, exit at VWAP.

    Intuition: intraday VWAP is the reference price for institutional execution;
    temporary order-flow imbalances push price away from it and tend to revert
    within the session. VWAP is cumulative from the first bar of each trading
    session (causal). Sessions start at ``session_start`` local time: "17:00"
    for CME Globex (the session crosses midnight), "09:15" for NSE. Flat before
    the session ends (engine ``flatten_time`` / ``session_open``).
    Requires real traded volume.
    """
    name = "vwap_reversion"
    requires = ("open", "high", "low", "close", "volume")

    def __init__(self, k=2.0, dev_n=20, allow_short=True, stop_k=4.0, session_tz="Asia/Kolkata",
                 session_start="09:15"):
        self.k, self.dev_n, self.allow_short, self.stop_k, self.session_tz = k, dev_n, allow_short, stop_k, session_tz
        self.session_start = session_start
        self.warmup = dev_n

    def prepare(self, bars):
        super().prepare(bars)
        if not (bars["volume"] > 0).any():
            raise DataRequirementError("vwap_reversion needs positive traded volume")
        typical = (bars["high"] + bars["low"] + bars["close"]) / 3
        hh, mm = map(int, self.session_start.split(":"))
        local = pd.to_datetime(bars["ts_event"], utc=True).dt.tz_convert(self.session_tz)
        # session key: shift back by the session start so a 17:00->15:00 CME session is one key
        day = (local - pd.Timedelta(hours=hh, minutes=mm)).dt.date
        pv = (typical * bars["volume"]).groupby(day).cumsum()
        vv = bars["volume"].groupby(day).cumsum()
        vwap = pv / vv.replace(0, np.nan)
        dev = bars["close"] - vwap
        sd = dev.rolling(self.dev_n, min_periods=self.dev_n).std()
        self._z = (dev / sd).to_numpy()
        self._vwap = vwap.to_numpy()
        self._sd = sd.to_numpy()
        self._close = bars["close"].to_numpy()

    def on_bar(self, i):
        z, vw, sd = self._z[i], self._vwap[i], self._sd[i]
        if not (np.isfinite(z) and np.isfinite(vw) and sd > 0):
            return Signal(0)
        if z < -self.k:
            return Signal(1, stop=self._close[i] - self.stop_k * sd, target=vw)
        if z > self.k and self.allow_short:
            return Signal(-1, stop=self._close[i] + self.stop_k * sd, target=vw)
        if abs(z) < 0.25:                     # back at VWAP: flat
            return Signal(0)
        return None                           # keep current position / protective orders


class DepthImbalance(BarStrategy):
    """Trade the EWMA of top-of-book imbalance (bid_sz - ask_sz) / (bid_sz + ask_sz).

    Only meaningful with genuine depth: live Kite "full" ticks (5 levels) or
    CME MBP data. Raises ``DataRequirementError`` on candle-only datasets; the
    tick-level variant lives in ``fdsb.tick.strategies.ImbalanceStrategy``.
    """
    name = "depth_imbalance"
    requires = ("close", "bid_sz", "ask_sz")

    def __init__(self, threshold=0.3, span=10, allow_short=True):
        self.threshold, self.span, self.allow_short = threshold, span, allow_short
        self.warmup = span

    def prepare(self, bars):
        super().prepare(bars)
        imb = (bars["bid_sz"] - bars["ask_sz"]) / (bars["bid_sz"] + bars["ask_sz"])
        self._s = imb.ewm(span=self.span, adjust=False).mean().to_numpy()

    def on_bar(self, i):
        s = self._s[i]
        if not np.isfinite(s):
            return Signal(0)
        if s > self.threshold:
            return Signal(1)
        if s < -self.threshold and self.allow_short:
            return Signal(-1)
        return Signal(0)


STRATEGIES = {c.name: c for c in (MovingAverageCrossover, TimeSeriesMomentum, MeanReversion,
                                  VWAPReversion, DepthImbalance)}
