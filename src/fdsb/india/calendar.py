"""NSE equity-derivatives (F&O) exchange calendar.

Implements ``fdsb.events.calendar.ExchangeCalendar`` for NSE:

* trade date = IST calendar date (NSE F&O has no overnight session);
* trading day = Monday-Friday that is not an exchange holiday, plus any
  special session (e.g. Muhurat trading, which may fall on a weekend);
* session phases: ``regular``, ``special`` and ``closed``.

Nothing year-specific is hard-coded. Holidays and special sessions come from
the lists NSE publishes by circular (load them with ``load_holidays_csv`` /
pass ``special_sessions``). Session hours are an *effective-dated* table:
the default has only the regular market 09:15-15:30 IST (the hours used by
``fdsb.india.sessions``).

F&O pre-open is **unsupported**: its hours and start date have not been
verified against an NSE circular, so a schedule with a ``pre_open`` window is
rejected. Pre-open activity in the data (e.g. NSE historical records with
indicator ``PO``) therefore falls in the ``closed`` phase and is reported as
out-of-session by the quality report, never silently accepted.

Without a holiday list a weekday holiday looks like a normal trading day
(``holidays_loaded`` is False and quality reports say so); missing data on
such a day is then reported as missing, never filled.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from fdsb.india.sessions import EXCHANGE_TZ, MARKET_CLOSE, MARKET_OPEN


@dataclass(frozen=True)
class SessionWindow:
    start: time
    end: time               # exclusive

    def __post_init__(self):
        if not self.start < self.end:
            raise ValueError(f"session window must start before it ends ({self.start}-{self.end})")


@dataclass(frozen=True)
class SessionSchedule:
    """Session hours that apply from ``effective_from`` until the next schedule."""
    effective_from: date
    regular: SessionWindow
    pre_open: SessionWindow | None = None
    source: str = ""

    def __post_init__(self):
        if self.pre_open is not None:
            raise ValueError("F&O pre-open is unsupported until its hours and effective date are "
                             "verified against an NSE circular")


@dataclass(frozen=True)
class SpecialSession:
    day: date
    window: SessionWindow
    name: str = "special session"


DEFAULT_SCHEDULES = (
    SessionSchedule(date(1900, 1, 1), SessionWindow(MARKET_OPEN, MARKET_CLOSE),
                    source="NSE F&O normal market 09:15-15:30 IST (fdsb.india.sessions)"),
)

PHASES = ("regular", "special", "closed")


def _date(value) -> date:
    return value if type(value) is date else pd.Timestamp(value).date()


def load_holidays_csv(path, date_column="date") -> list[date]:
    """Holiday dates from a CSV transcribed from the NSE holiday circular.

    Only ``date_column`` is required; other columns (description, circular
    number) are kept by the caller as documentation.
    """
    df = pd.read_csv(Path(path))
    if date_column not in df.columns:
        raise ValueError(f"holiday file needs a {date_column!r} column")
    return sorted(pd.to_datetime(df[date_column], dayfirst=False).dt.date.unique())


class NSECalendar:
    exchange = "NSE"
    timezone = EXCHANGE_TZ
    main_phases = ("regular", "special")

    def __init__(self, holidays: Iterable = None, special_sessions: Iterable[SpecialSession] = (),
                 schedules: Iterable[SessionSchedule] = DEFAULT_SCHEDULES, holiday_source: str = ""):
        self.holidays_loaded = holidays is not None
        self.holidays = frozenset(_date(d) for d in (holidays or ()))
        self.special = {s.day: s for s in special_sessions}
        self.schedules = sorted(schedules, key=lambda s: s.effective_from)
        if not self.schedules:
            raise ValueError("at least one session schedule is required")
        self.holiday_source = holiday_source

    # ------------------------------------------------------------------ days
    def schedule_for(self, day) -> SessionSchedule:
        d = _date(day)
        eligible = [s for s in self.schedules if s.effective_from <= d]
        if not eligible:
            raise KeyError(f"no session schedule effective on {d}")
        return eligible[-1]

    def is_trading_day(self, day) -> bool:
        d = _date(day)
        if d in self.special:
            return True
        return d.weekday() < 5 and d not in self.holidays

    def trading_days(self, start, end) -> list[date]:
        d, last = _date(start), _date(end)
        out = []
        while d <= last:
            if self.is_trading_day(d):
                out.append(d)
            d += timedelta(days=1)
        return out

    def windows(self, day) -> dict[str, SessionWindow]:
        """Session windows of a day: {} when closed; a special session replaces the normal hours."""
        d = _date(day)
        if d in self.special:
            return {"special": self.special[d].window}
        if not self.is_trading_day(d):
            return {}
        return {"regular": self.schedule_for(d).regular}

    def session_bounds_ns(self, day, phase=None) -> tuple[int, int] | None:
        """(open, close) of the day's trading session in UTC nanoseconds.

        ``phase`` None means the main session (regular or special)."""
        w = self.windows(day)
        if not w:
            return None
        key = phase or ("special" if "special" in w else "regular")
        if key not in w:
            return None
        win = w[key]
        d = _date(day)
        to_ns = lambda t: pd.Timestamp(datetime.combine(d, t), tz=EXCHANGE_TZ).value   # noqa: E731
        return to_ns(win.start), to_ns(win.end)

    # ------------------------------------------------------------------ ExchangeCalendar
    def trade_date(self, ts_ns) -> np.ndarray:
        local = pd.to_datetime(np.asarray(ts_ns, dtype=np.int64), utc=True).tz_convert(EXCHANGE_TZ)
        return local.tz_localize(None).normalize().to_numpy().astype("datetime64[D]")

    def session_phase(self, ts_ns) -> np.ndarray:
        ts = np.asarray(ts_ns, dtype=np.int64)
        days = self.trade_date(ts)
        out = np.full(len(ts), "closed", dtype=object)
        for d in np.unique(days):
            day = pd.Timestamp(d).date()
            mask = days == d
            for phase in ("regular", "special"):
                b = self.session_bounds_ns(day, phase)
                if b is not None:
                    out[mask & (ts >= b[0]) & (ts < b[1])] = phase
        return out.astype(str)

    def in_session(self, ts_ns) -> np.ndarray:
        """Inside the main (regular or special) session."""
        return np.isin(self.session_phase(ts_ns), ("regular", "special"))
