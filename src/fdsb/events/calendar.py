"""Exchange calendars behind one interface.

Storage partitions, session filters and data-quality checks ask the
calendar of the event's exchange for trade dates and session phases instead
of assuming one market. ``CMEGlobexCalendar`` delegates to
``fdsb.tick.sessions`` unchanged, so CME trade dates (17:00 CT roll) and
session phases are exactly what they were. Other exchanges register their
own calendar; the NSE calendar (``fdsb.india.calendar``) is loaded on first use.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from fdsb.tick import sessions as cme_sessions


@runtime_checkable
class ExchangeCalendar(Protocol):
    exchange: str
    timezone: str

    def trade_date(self, ts_ns) -> np.ndarray:
        """Trade date (datetime64[D]) of each UTC nanosecond timestamp."""

    def session_phase(self, ts_ns) -> np.ndarray:
        """Session label of each timestamp (exchange-specific vocabulary)."""


class CMEGlobexCalendar:
    """CME Globex: 17:00 CT trade-date roll, RTH / ETH / maintenance phases."""

    exchange = "CME"
    timezone = cme_sessions.EXCHANGE_TZ

    def trade_date(self, ts_ns) -> np.ndarray:
        return cme_sessions.trade_date(ts_ns)

    def session_phase(self, ts_ns) -> np.ndarray:
        return cme_sessions.session_phase(ts_ns)


_CALENDARS: dict[str, ExchangeCalendar] = {"CME": CMEGlobexCalendar()}

# Market modules that provide a default calendar, imported only when first asked for, so this
# market-independent module never imports exchange-specific code eagerly.
_DEFAULT_PROVIDERS = {"NSE": ("fdsb.india.calendar", "NSECalendar")}


def register_calendar(calendar: ExchangeCalendar, replace=False) -> None:
    if not isinstance(calendar, ExchangeCalendar):
        raise TypeError("calendar must implement trade_date and session_phase")
    key = calendar.exchange.upper()
    if key in _CALENDARS and not replace:
        raise ValueError(f"a calendar for {key} is already registered")
    _CALENDARS[key] = calendar


def get_calendar(exchange: str) -> ExchangeCalendar:
    """Registered calendar, else the market module's default (e.g. NSE without a holiday list)."""
    key = exchange.upper()
    if key not in _CALENDARS and key in _DEFAULT_PROVIDERS:
        import importlib
        module, cls = _DEFAULT_PROVIDERS[key]
        _CALENDARS[key] = getattr(importlib.import_module(module), cls)()
    try:
        return _CALENDARS[key]
    except KeyError:
        raise KeyError(f"no calendar registered for exchange {exchange!r} "
                       f"(available: {registered_exchanges()})") from None


def registered_exchanges() -> list[str]:
    return sorted(set(_CALENDARS) | set(_DEFAULT_PROVIDERS))
