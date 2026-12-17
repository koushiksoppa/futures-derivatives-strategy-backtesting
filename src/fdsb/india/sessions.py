"""NSE equity-derivatives (F&O) session boundaries, Asia/Kolkata time.

Normal market: 09:15-15:30 IST, Monday-Friday. The trade date is the IST
calendar date. Exchange holidays and special sessions (e.g. Muhurat
trading) change every year and are announced by NSE circular; they are not
hard-coded - pass the published list as ``holidays`` (dates) when needed,
otherwise the absence of data on a weekday is treated as "no session" and
reported, never filled.
"""

from __future__ import annotations

from datetime import time

import numpy as np
import pandas as pd

EXCHANGE_TZ = "Asia/Kolkata"
MARKET_OPEN, MARKET_CLOSE = time(9, 15), time(15, 30)


def to_ist(ts_ns):
    return pd.to_datetime(np.asarray(ts_ns, dtype=np.int64), utc=True).tz_convert(EXCHANGE_TZ)


def trade_date(ts_ns) -> np.ndarray:
    return np.asarray(to_ist(ts_ns).date)


def in_session(ts_ns, holidays=()) -> np.ndarray:
    """True for timestamps inside 09:15 <= t < 15:30 IST on a weekday that is not a holiday."""
    t = to_ist(ts_ns)
    m = np.asarray(t.hour * 60 + t.minute)
    inside = (m >= MARKET_OPEN.hour * 60 + MARKET_OPEN.minute) & (m < MARKET_CLOSE.hour * 60 + MARKET_CLOSE.minute)
    weekday = np.asarray(t.day_of_week) < 5
    hol = np.isin(np.asarray(t.date), np.asarray(list(holidays), dtype=object)) if len(holidays) else False
    return inside & weekday & ~hol


def bar_in_session(interval_minutes: int, holidays=()):
    """Session filter for bars stamped at their *start* time (Kite convention)."""
    def f(ts_ns):
        return in_session(ts_ns, holidays)
    return f
