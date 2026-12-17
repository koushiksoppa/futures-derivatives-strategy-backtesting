"""NSE adapter: instrument master, contract selection / roll, sessions, Kite candles, contract series.

The instrument dumps below are HAND-BUILT test fixtures in the documented Kite
column layout (values chosen for the test, not downloaded from Zerodha).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fdsb.india.data import build_contract_series, kite_candles, load_yahoo_proxy
from fdsb.india.instruments import InstrumentMaster, parse_kite_instruments, roll_schedule, select_contract
from fdsb.india.sessions import in_session, trade_date

HEADER = "instrument_token,exchange_token,tradingsymbol,name,last_price,expiry,strike,tick_size,lot_size,instrument_type,segment,exchange\n"
DEC_DUMP = HEADER + (
    "100001,391,NIFTY25DECFUT,NIFTY,0,2025-12-30,0,0.1,75,FUT,NFO-FUT,NFO\n"
    "100002,392,NIFTY26JANFUT,NIFTY,0,2026-01-27,0,0.1,65,FUT,NFO-FUT,NFO\n"
    "100003,393,NIFTY26FEBFUT,NIFTY,0,2026-02-24,0,0.1,65,FUT,NFO-FUT,NFO\n"
    "100004,394,BANKNIFTY25DECFUT,BANKNIFTY,0,2025-12-30,0,0.2,35,FUT,NFO-FUT,NFO\n"
    "100005,395,NIFTY25DEC26000CE,NIFTY,0,2025-12-30,26000,0.05,75,CE,NFO-OPT,NFO\n")
JAN_DUMP = HEADER + (
    "100002,392,NIFTY26JANFUT,NIFTY,0,2026-01-27,0,0.1,65,FUT,NFO-FUT,NFO\n"
    "100003,393,NIFTY26FEBFUT,NIFTY,0,2026-02-24,0,0.1,65,FUT,NFO-FUT,NFO\n"
    "100006,396,NIFTY26MARFUT,NIFTY,0,2026-03-30,0,0.1,65,FUT,NFO-FUT,NFO\n")


def master():
    m = InstrumentMaster.from_dump(DEC_DUMP, "2025-12-01")
    m.add_snapshot(JAN_DUMP, "2026-01-02")
    return m


def test_parse_dump_columns_and_types():
    df = parse_kite_instruments(DEC_DUMP)
    assert df["lot_size"].dtype == np.int64 and df["expiry"].iloc[0] == pd.Timestamp("2025-12-30").date()
    with pytest.raises(ValueError):
        parse_kite_instruments("tradingsymbol,name\nX,Y\n")


def test_dated_snapshots_lot_size_and_no_lookahead():
    m = master()
    assert m.contract("NIFTY25DECFUT", "2025-12-15").lot_size == 75
    jan = m.contract("NIFTY26JANFUT", "2026-01-05")
    assert (jan.lot_size, jan.tick_size, jan.multiplier, jan.currency) == (65, 0.1, 1.0, "INR")
    assert jan.instrument_id == 100002 and "2026-01-02" in jan.source
    with pytest.raises(KeyError):
        m.contract("NIFTY26MARFUT", "2025-12-20")          # listed only in a later snapshot
    with pytest.raises(KeyError):
        m.as_of("2025-11-01")
    futs = m.futures("NIFTY", "2025-12-15")
    assert list(futs["tradingsymbol"]) == ["NIFTY25DECFUT", "NIFTY26JANFUT", "NIFTY26FEBFUT"]   # options excluded


def test_expiry_aware_selection_and_roll_schedule():
    m = master()
    assert select_contract(m, "NIFTY", "2025-12-15", 3)[0] == "NIFTY25DECFUT"
    sym, why = select_contract(m, "NIFTY", "2025-12-29", 3)            # Dec expires in 1 day
    assert sym == "NIFTY26JANFUT" and why.startswith("rolled")
    days = pd.bdate_range("2025-12-24", "2026-01-06")
    sched = roll_schedule(m, "NIFTY", days, 3)
    switch = sched[sched["contract"] != sched["contract"].shift()]
    assert list(switch["contract"]) == ["NIFTY25DECFUT", "NIFTY26JANFUT"]
    assert switch["trade_date"].iloc[1] == pd.Timestamp("2025-12-29").date()


def test_nse_session_and_trade_date():
    ist = lambda s: pd.Timestamp(s, tz="Asia/Kolkata").value   # noqa: E731
    ts = [ist("2026-01-05 09:14:59"), ist("2026-01-05 09:15"), ist("2026-01-05 15:29"),
          ist("2026-01-05 15:30"), ist("2026-01-04 10:00"), ist("2026-01-26 10:00")]
    assert list(in_session(ts, holidays=[pd.Timestamp("2026-01-26").date()])) == [False, True, True, False, False, False]
    assert str(trade_date([ist("2026-01-05 00:30")])[0]) == "2026-01-05"     # IST date, not UTC (= Jan 4)


def test_kite_candles_normalisation():
    rows = [["2026-01-05T09:15:00+0530", 26000, 26010, 25990, 26005, 1200, 11_000_000],
            ["2026-01-05T09:20:00+0530", 26005, 26020, 26000, 26015, 900, 11_050_000]]
    c = kite_candles(rows, "NIFTY26JANFUT", "5minute", expiry="2026-01-27", instrument_token=100002)
    assert c["ts_event"].iloc[0] == pd.Timestamp("2026-01-05 03:45", tz="UTC").value
    assert list(c["oi"]) == [11_000_000, 11_050_000] and c["expiry"].iloc[0] == "2026-01-27"
    assert not c["synthetic"].any() and c["bid_px"].isna().all()               # Kite candles carry no quotes
    no_oi = kite_candles([r[:6] for r in rows], "X", "5minute")
    assert no_oi["oi"].isna().all()                                            # missing OI is not invented


def _daily(sym, start, closes):
    idx = pd.bdate_range(start, periods=len(closes))
    ts = (idx + pd.Timedelta(hours=3, minutes=45)).tz_localize("UTC").as_unit("ns").asi8
    return kite_candles([[pd.Timestamp(t, tz="UTC").isoformat(), c, c, c, c, 100, 1] for t, c in zip(ts, closes)],
                        sym, "day")


def test_contract_series_backadjust_and_next_close():
    near = _daily("NEAR", "2026-01-05", [100, 101, 102, 103])
    far = _daily("FAR", "2026-01-05", [110, 111, 112, 114])
    days = pd.bdate_range("2026-01-05", periods=4).date
    sched = pd.DataFrame({"trade_date": days, "contract": ["NEAR", "NEAR", "FAR", "FAR"]})
    s = build_contract_series({"NEAR": near, "FAR": far}, sched)
    assert list(s["instrument"]) == ["NEAR", "NEAR", "FAR", "FAR"]
    assert list(s["close"]) == [100, 101, 112, 114]                  # traded prices stay raw
    assert s["next_close"].iloc[1] == 111 and s["next_close"].isna().sum() == 3
    assert list(s["signal_close"]) == [110, 111, 112, 114]           # +10 roll gap added to history
    r = build_contract_series({"NEAR": near, "FAR": far}, sched, method="ratio")
    assert r["signal_close"].iloc[0] == pytest.approx(100 * 111 / 101)
    with pytest.raises(ValueError):
        build_contract_series({"NEAR": near, "FAR": far.iloc[2:]}, sched)   # no FAR bar at the roll time


@pytest.mark.skipif(not Path("data/raw/yahoo/IDX_NSEI_1d.csv").exists(), reason="Yahoo snapshot not downloaded")
def test_real_proxy_snapshot_loads_with_correct_timestamps():
    c = load_yahoo_proxy("data/raw/yahoo/IDX_NSEI_1d.csv", "^NSEI", "day")
    t = pd.to_datetime(c["ts_event"], utc=True)
    assert t.min().year == 2010 and t.is_monotonic_increasing
    assert "not a futures contract" in c["source"].iloc[0] and not c["synthetic"].any()
