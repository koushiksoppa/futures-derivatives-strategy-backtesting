"""NSE calendar and NSE F&O contract master.

All inputs are hand-built FIXTURES in the documented Kite instrument-dump
layout; dates, strikes, tokens and lot sizes are chosen for the test and are
not exchange data (e.g. the lot-size change below is invented to exercise
dated lookups).
"""

from datetime import date, time

import numpy as np
import pandas as pd
import pytest

from fdsb.events.calendar import get_calendar, register_calendar
from fdsb.events.contracts import NO_ALIASES, ContractId, UnderlyingAliases
from fdsb.india.calendar import (
    NSECalendar, SessionSchedule, SessionWindow, SpecialSession, load_holidays_csv,
)
from fdsb.india.contracts import NSEContractMaster, contract_from_kite

IST = "Asia/Kolkata"


def ist(s):
    return pd.Timestamp(s, tz=IST).value


# ------------------------------------------------------------------ calendar
HOLIDAY = date(2026, 12, 25)
MUHURAT = SpecialSession(date(2026, 11, 8), SessionWindow(time(18, 0), time(19, 0)), "Muhurat (fixture)")


def cal(**kw):
    return NSECalendar(holidays=[HOLIDAY], special_sessions=[MUHURAT], **kw)


def test_trade_date_is_ist_date():
    c = cal()
    ts = [ist("2026-12-28 00:30"), ist("2026-12-28 23:59")]
    assert [str(d) for d in c.trade_date(ts)] == ["2026-12-28", "2026-12-28"]   # UTC date of the first is 12-27


def test_session_phases_weekends_holidays_and_special_sessions():
    c = cal()
    ts = [ist("2026-12-28 09:14:59"), ist("2026-12-28 09:15"), ist("2026-12-28 15:29:59"),
          ist("2026-12-28 15:30"), ist("2026-12-26 10:00"),              # Saturday
          ist("2026-12-25 10:00"),                                         # holiday
          ist("2026-11-08 18:30"), ist("2026-11-08 10:00")]               # Sunday special session
    assert list(c.session_phase(ts)) == ["closed", "regular", "regular", "closed", "closed", "closed",
                                         "special", "closed"]
    assert list(c.in_session(ts)) == [False, True, True, False, False, False, True, False]


def test_effective_dated_schedules_and_unsupported_pre_open():
    sched = (SessionSchedule(date(1900, 1, 1), SessionWindow(time(9, 15), time(15, 30))),
             SessionSchedule(date(2026, 12, 15), SessionWindow(time(9, 30), time(15, 30)), source="fixture"))
    c = NSECalendar(holidays=[], schedules=sched)
    ts = [ist("2026-12-14 09:20"), ist("2026-12-15 09:20"), ist("2026-12-15 09:30")]
    assert list(c.session_phase(ts)) == ["regular", "closed", "regular"]        # hours change by date
    with pytest.raises(ValueError, match="pre-open is unsupported"):
        SessionSchedule(date(2026, 1, 1), SessionWindow(time(9, 15), time(15, 30)),
                        pre_open=SessionWindow(time(9, 0), time(9, 8)))
    # pre-open activity is "closed" (out of session), never a recognised phase
    assert list(NSECalendar(holidays=[]).session_phase([ist("2026-12-28 09:05")])) == ["closed"]


def test_trading_days_and_bounds():
    c = cal()
    assert c.trading_days("2026-12-24", "2026-12-29") == [date(2026, 12, 24), date(2026, 12, 28), date(2026, 12, 29)]
    assert c.trading_days("2026-11-07", "2026-11-08") == [date(2026, 11, 8)]          # special Sunday only
    o, cl = c.session_bounds_ns("2026-12-28")
    assert (o, cl) == (ist("2026-12-28 09:15"), ist("2026-12-28 15:30"))
    assert c.session_bounds_ns("2026-12-25") is None
    assert c.session_bounds_ns("2026-11-08") == (ist("2026-11-08 18:00"), ist("2026-11-08 19:00"))


def test_default_registration_and_holiday_file(tmp_path):
    default = get_calendar("nse")
    assert isinstance(default, NSECalendar) and not default.holidays_loaded
    f = tmp_path / "nse_holidays.csv"
    f.write_text("date,description\n2026-12-25,Christmas (fixture)\n2026-10-02,Gandhi Jayanti (fixture)\n")
    hol = load_holidays_csv(f)
    assert hol == [date(2026, 10, 2), date(2026, 12, 25)]
    with pytest.raises(ValueError):
        register_calendar(NSECalendar(holidays=hol))                         # already registered
    register_calendar(NSECalendar(holidays=hol), replace=True)
    try:
        assert get_calendar("NSE").holidays_loaded
    finally:
        register_calendar(NSECalendar(), replace=True)


# ------------------------------------------------------------------ contract master
HEADER = ("instrument_token,exchange_token,tradingsymbol,name,last_price,expiry,strike,tick_size,lot_size,"
          "instrument_type,segment,exchange\n")
SNAP1 = HEADER + (
    "500001,1953,NIFTY26D2226000CE,NIFTY,0,2026-12-22,26000,0.05,65,CE,NFO-OPT,NFO\n"
    "500002,1954,NIFTY26D2226000PE,NIFTY,0,2026-12-22,26000,0.05,65,PE,NFO-OPT,NFO\n"
    "500003,1955,NIFTY26D2226050CE,NIFTY,0,2026-12-22,26050,0.05,65,CE,NFO-OPT,NFO\n"
    "500004,1956,NIFTY26DEC26000CE,NIFTY,0,2026-12-29,26000,0.05,65,CE,NFO-OPT,NFO\n"
    "500005,1957,NIFTY26DEC26000PE,NIFTY,0,2026-12-29,26000,0.05,65,PE,NFO-OPT,NFO\n"
    "500006,1958,NIFTY26DECFUT,NIFTY,0,2026-12-29,0,0.1,65,FUT,NFO-FUT,NFO\n"
    "500007,1959,BANKNIFTY26DECFUT,BANKNIFTY,0,2026-12-29,0,0.2,30,FUT,NFO-FUT,NFO\n"
    "500008,1960,BANKNIFTY26DEC59000CE,BANKNIFTY,0,2026-12-29,59000,0.05,30,CE,NFO-OPT,NFO\n"
    "500009,1961,GOLD26DECFUT,GOLD,0,2026-12-29,0,1,1,FUT,MCX-FUT,MCX\n"                  # unsupported
    "256265,0,NIFTY 50,NIFTY 50,0,,0,0.05,0,EQ,INDICES,NSE\n")
SNAP2 = HEADER + (                                                     # after the weekly expiry
    "500001,1953,NIFTY27J0525500PE,NIFTY,0,2027-01-05,25500,0.05,75,PE,NFO-OPT,NFO\n"   # token reused
    "500004,1956,NIFTY26DEC26000CE,NIFTY,0,2026-12-29,26000,0.05,75,CE,NFO-OPT,NFO\n"   # lot size changed
    "500005,1957,NIFTY26DEC26000PE,NIFTY,0,2026-12-29,26000,0.05,75,PE,NFO-OPT,NFO\n"
    "500010,1962,NIFTY27JAN26000CE,NIFTY,0,2027-01-26,26000,0.05,75,CE,NFO-OPT,NFO\n"
    "500006,1958,NIFTY26DECFUT,NIFTY,0,2026-12-29,0,0.1,75,FUT,NFO-FUT,NFO\n")


def master():
    return NSEContractMaster.from_dumps({"2026-12-01": SNAP1, "2026-12-23": SNAP2})


def test_contract_identity_from_dump_rows():
    t = master().table("2026-12-10")
    keys = set(t["contract_key"])
    assert "NSE:NFO:NIFTY:OPT:2026-12-22:26000:CE" in keys
    assert "NSE:NFO:NIFTY:OPT:2026-12-22:26000:PE" in keys
    assert "NSE:NFO:BANKNIFTY:FUT:2026-12-29" in keys
    assert "NSE:IDX:NIFTY 50:IDX" in keys
    assert master().table("2026-12-10") is not None and len(t) == 9          # MCX row skipped
    m = master()
    m.table("2026-12-10")
    assert m.skipped[date(2026, 12, 1)] == 1
    ce = t[t["contract_key"] == "NSE:NFO:NIFTY:OPT:2026-12-22:26000:CE"].iloc[0]
    assert (ce["strike"], ce["option_type"], ce["expiry"], ce["lot_size"]) == (26000.0, "CE", "2026-12-22", 65)
    assert contract_from_kite({"instrument_type": "FUT", "segment": "NFO-FUT", "name": "X", "exchange": "NFO",
                               "expiry": None, "strike": 0}) is None        # future without expiry: not guessed


def test_dated_specs_never_look_ahead():
    m = master()
    dec_ce = ContractId.from_key("NSE:NFO:NIFTY:OPT:2026-12-29:26000:CE")
    s1, s2 = m.spec(dec_ce, "2026-12-22"), m.spec(dec_ce, "2026-12-24")
    assert (s1.lot_size, s1.snapshot_date) == (65, date(2026, 12, 1))
    assert (s2.lot_size, s2.snapshot_date) == (75, date(2026, 12, 23))
    with pytest.raises(KeyError):
        m.spec("NSE:NFO:NIFTY:OPT:2027-01-26:26000:CE", "2026-12-20")       # listed only later
    with pytest.raises(KeyError):
        m.spec(dec_ce, "2026-11-30")                                         # before any snapshot


def test_token_reuse_resolves_by_date():
    reg = master().registry()
    weekly = ContractId.from_key("NSE:NFO:NIFTY:OPT:2026-12-22:26000:CE")
    jan = ContractId.from_key("NSE:NFO:NIFTY:OPT:2027-01-05:25500:PE")
    assert reg.resolve("kite_instrument_token", 500001, "2026-12-22") == weekly
    assert reg.resolve("kite_instrument_token", 500001, "2026-12-23") == jan
    assert reg.resolve("nse_exchange_token", 1953, "2026-12-05") == weekly
    with pytest.raises(KeyError):
        reg.resolve("kite_instrument_token", 500003, "2026-12-23")          # expired, not re-listed
    # a contract listed in both snapshots keeps one continuous window
    assert reg.resolve("kite_instrument_token", 500004, "2026-12-02").key.endswith("2026-12-29:26000:CE")


def test_expiries_classification_and_chain():
    m = master()
    assert m.expiries("NIFTY", "2026-12-10") == [date(2026, 12, 22), date(2026, 12, 29)]
    assert m.expiries("BANKNIFTY", "2026-12-10") == [date(2026, 12, 29)]
    assert m.expiries("NIFTY", "2026-12-10", kind="FUT") == [date(2026, 12, 29)]
    cls = m.classify_expiries("NIFTY", "2026-12-10")
    assert list(cls["monthly_inferred"]) == [False, True] and list(cls["days_to_expiry"]) == [12, 19]
    assert set(cls["basis"]) == {"inferred"} and not cls["verified"].any()
    auth = m.classify_expiries("NIFTY", "2026-12-10", authoritative={"2026-12-29": "monthly",
                                                                      "2026-12-22": "monthly"})
    assert list(auth["basis"]) == ["authoritative"] * 2 and auth["verified"].all()
    assert list(auth["expiry_type"]) == ["monthly", "monthly"]
    assert list(auth["inference_agrees"]) == [False, True]                  # inference was wrong for 12-22
    with pytest.raises(ValueError):
        m.classify_expiries("NIFTY", "2026-12-10", authoritative={"2026-12-29": "quarterly"})
    ch = m.chain("NIFTY", "2026-12-22", "2026-12-10")
    assert list(ch["strike"]) == [26000.0, 26050.0]
    assert ch.loc[0, "ce_contract_key"].endswith(":CE") and ch.loc[0, "pe_contract_key"].endswith(":PE")
    assert pd.isna(ch.loc[1, "pe_contract_key"])                             # missing leg stays missing
    with pytest.raises(KeyError):
        m.chain("NIFTY", "2026-12-22", "2026-12-24")                         # expired, not in later snapshot


def test_explicit_underlying_aliases_keep_native_names(tmp_path):
    t = master().table("2026-12-10")
    assert "NSE:IDX:NIFTY 50:IDX" in set(t["contract_key"])                  # no implicit mapping
    aliases = UnderlyingAliases([{"exchange": "NSE", "native": "Nifty 50", "canonical": "NIFTY"}],
                                source="fixture")
    m = NSEContractMaster.from_dumps({"2026-12-01": SNAP1}, aliases=aliases)
    t2 = m.table("2026-12-10")
    idx = t2[t2["contract_kind"] == "IDX"].iloc[0]
    assert idx["contract_key"] == "NSE:IDX:NIFTY:IDX" and idx["native_underlying"] == "NIFTY 50"
    assert set(t2.loc[t2["underlying"] == "NIFTY", "native_underlying"]) == {"NIFTY", "NIFTY 50"}
    assert aliases.canonical("NSE", "BANKNIFTY") == "BANKNIFTY" and not aliases.is_aliased("NSE", "BANKNIFTY")
    assert NO_ALIASES.canonical("nse", " nifty 50 ") == "NIFTY 50"
    with pytest.raises(ValueError, match="aliased to both"):
        UnderlyingAliases([{"exchange": "NSE", "native": "NIFTY 50", "canonical": "NIFTY"},
                           {"exchange": "NSE", "native": "NIFTY 50", "canonical": "NIFTY50"}])
    f = tmp_path / "aliases.csv"
    f.write_text("exchange,native,canonical\nNSE,NIFTY BANK,BANKNIFTY\n")
    loaded = UnderlyingAliases.from_csv(f)
    assert loaded.canonical("NSE", "Nifty Bank") == "BANKNIFTY" and len(loaded) == 1
    (tmp_path / "bad.csv").write_text("exchange,native\nNSE,X\n")
    with pytest.raises(ValueError, match="canonical"):
        UnderlyingAliases.from_csv(tmp_path / "bad.csv")
