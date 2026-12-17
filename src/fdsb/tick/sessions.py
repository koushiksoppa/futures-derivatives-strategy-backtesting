"""CME Globex session boundaries in exchange (America/Chicago) time.

E-mini equity-index futures trade Sunday-Friday from 17:00 CT to 16:00 CT
the next day, with a daily maintenance break 16:00-17:00 CT. CME assigns
activity after 17:00 CT to the *next* trade date, so a Sunday-evening open
belongs to Monday's trade date.

``session_phase`` labels:
  ``rth``          08:30-15:00 CT  (regular trading hours of the cash index)
  ``eth``          17:00-08:30 and 15:00-16:00 CT  (electronic / overnight)
  ``maintenance``  16:00-17:00 CT  (no trading expected)

This module encodes the *standard* schedule only. Holidays, early closes,
historical schedule changes (e.g. the 15:15-15:30 CT pause that existed
until 2021) and halts are NOT inferred from the clock - use the venue's
STATUS records (``databento.normalize_status``) as the source of truth.
"""

from datetime import time

import numpy as np
import pandas as pd

EXCHANGE_TZ = "America/Chicago"
SESSION_OPEN = time(17, 0)
MAINTENANCE_START = time(16, 0)
RTH_START, RTH_END = time(8, 30), time(15, 0)


def to_exchange_time(ts_ns):
    return pd.to_datetime(np.asarray(ts_ns, dtype=np.int64), utc=True).tz_convert(EXCHANGE_TZ)


def trade_date(ts_ns) -> np.ndarray:
    """CME trade date (datetime64[D]) for each nanosecond UTC timestamp."""
    local = to_exchange_time(ts_ns)
    minutes = local.hour * 60 + local.minute
    roll = minutes >= SESSION_OPEN.hour * 60 + SESSION_OPEN.minute
    day = local.tz_localize(None).normalize().to_numpy().astype("datetime64[D]")
    return day + roll.astype("timedelta64[D]")


def session_phase(ts_ns) -> np.ndarray:
    local = to_exchange_time(ts_ns)
    m = np.asarray(local.hour * 60 + local.minute)
    rth = (m >= RTH_START.hour * 60 + RTH_START.minute) & (m < RTH_END.hour * 60)
    maint = (m >= MAINTENANCE_START.hour * 60) & (m < SESSION_OPEN.hour * 60)
    return np.where(maint, "maintenance", np.where(rth, "rth", "eth"))


def add_session_columns(events: pd.DataFrame, clock="ts_event") -> pd.DataFrame:
    out = events.copy()
    ts = out[clock].to_numpy(np.int64)
    out["trade_date"] = trade_date(ts)
    out["session_phase"] = session_phase(ts)
    return out
