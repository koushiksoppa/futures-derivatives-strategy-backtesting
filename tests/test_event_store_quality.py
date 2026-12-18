"""Exchange-aware event store and data-quality report.

All events are hand-built FIXTURES with known defects planted on purpose; no
market data is used and nothing is written outside pytest's temp folders.
"""

import json

import numpy as np
import pandas as pd
import pytest

from fdsb.events import ContractId, DataClass, LabelError, Provenance, annotate
from fdsb.events.quality import DataQualityError, QualityThresholds, quality_report
from fdsb.events.store import EventStore
from fdsb.india.calendar import NSECalendar

IST = "Asia/Kolkata"
CE = ContractId.option("NSE", "NFO", "NIFTY", "2026-12-29", 26000, "CE")
PE = ContractId.option("NSE", "NFO", "NIFTY", "2026-12-29", 26000, "PE")
BNF = ContractId.future("NSE", "NFO", "BANKNIFTY", "2026-12-29")
ES = ContractId.future("CME", "GLBX", "ES", "2027-03-19")


def ist(s):
    return pd.Timestamp(s, tz=IST).value


def prov(data_class="fixture", granularity="l1_tick", provider="testvendor", dataset="unit", **kw):
    return Provenance(provider=provider, dataset=dataset, data_class=data_class, granularity=granularity,
                      adapter="tests", **kw)


def session_quotes(symbol, day, step_s=30, start="09:15", end="15:30", px=100.0):
    t = pd.date_range(f"{day} {start}", f"{day} {end}", freq=f"{step_s}s", tz=IST, inclusive="left")
    n = len(t)
    return pd.DataFrame({
        "ts_event": t.as_unit("ns").asi8, "ts_recv": t.as_unit("ns").asi8 + 2_000_000,
        "sequence": np.arange(n), "instrument": symbol, "event_type": "QUOTE",
        "bid_px_00": px, "bid_sz_00": 650.0, "ask_px_00": px + 0.05, "ask_sz_00": 650.0,
        "trade_px": np.nan, "trade_sz": np.nan, "aggressor": 0})


def chain_frame(days=("2026-12-28", "2026-12-29")):
    ev = pd.concat([session_quotes(s, d, step_s=60, px=p) for d in days
                    for s, p in (("CE1", 120.0), ("PE1", 95.0), ("BNF", 59000.0))], ignore_index=True)
    ev = ev.sort_values(["ts_event", "instrument"], kind="stable").reset_index(drop=True)
    return annotate(ev, prov(), {"CE1": CE, "PE1": PE, "BNF": BNF})


# ------------------------------------------------------------------ store
def test_store_partitions_by_exchange_date_and_underlying(tmp_path):
    store = EventStore(tmp_path / "events")
    ev = chain_frame()
    files = store.write(ev, prov())
    rel = sorted(f.relative_to(tmp_path / "events").as_posix() for f in files)
    assert len(rel) == 4 and all(r.startswith("fixture/exchange=NSE/dataset=unit/trade_date=2026-12-2") for r in rel)
    assert {r.split("/")[4] for r in rel} == {"underlying=NIFTY", "underlying=BANKNIFTY"}
    nifty = pd.read_parquet([f for f in files if "NIFTY" in f.as_posix() and "BANK" not in f.as_posix()][0])
    assert nifty["contract_key"].is_monotonic_increasing                     # chain sorted by contract, then time
    meta = store.provenance(files[0])
    assert meta["provenance"]["data_class"] == "fixture" and meta["rows"] > 0
    assert store.trade_dates("fixture", "NSE") == ["2026-12-28", "2026-12-29"]

    back = store.read("fixture", "NSE", "unit")
    assert len(back) == len(ev) and back["ts_event"].is_monotonic_increasing   # merged chronologically
    one = store.read("fixture", "NSE", "unit", start="2026-12-29", contracts=[CE])
    assert set(one["contract_key"]) == {CE.key} and set(one["trade_date"]) == {"2026-12-29"}


def test_store_trade_date_uses_each_exchange_calendar(tmp_path):
    store = EventStore(tmp_path / "events")
    ts = pd.Timestamp("2026-03-02 23:30", tz="UTC").value                   # 17:30 CT -> CME trade date 03-03
    es = pd.DataFrame({"ts_event": [ts], "ts_recv": [ts], "sequence": [0], "instrument": ["ESH7"],
                       "event_type": ["TRADE"], "trade_px": [5000.0], "trade_sz": [1.0], "aggressor": [1]})
    p = prov(granularity="trade_tick", dataset="glbx")
    f = store.write(annotate(es, p, ES), p)[0]
    assert "exchange=CME" in f.as_posix() and "trade_date=2026-03-03" in f.as_posix()
    nse = pd.DataFrame({"ts_event": [ist("2026-12-28 00:30")], "ts_recv": [ist("2026-12-28 00:30")],
                        "sequence": [0], "instrument": ["X"], "event_type": ["TRADE"], "trade_px": [1.0],
                        "trade_sz": [1.0], "aggressor": [0]})
    f2 = store.write(annotate(nse, p, CE), p)[0]
    assert "exchange=NSE" in f2.as_posix() and "trade_date=2026-12-28" in f2.as_posix()   # IST, not UTC


def test_store_write_modes_and_class_separation(tmp_path):
    store = EventStore(tmp_path / "events")
    ev = chain_frame(days=("2026-12-28",))
    store.write(ev, prov())
    with pytest.raises(FileExistsError):
        store.write(ev, prov())
    assert len(store.write(ev, prov(), mode="skip")) == 2
    store.write(ev, prov(), mode="overwrite")
    with pytest.raises(FileNotFoundError):
        store.read("actual", "NSE")                                          # nothing filed as actual
    with pytest.raises(LabelError, match="provenance"):
        store.write(ev, prov(dataset="other"))
    with pytest.raises(LabelError):
        store.write(ev, Provenance("fdsb", "unit", "synthetic", "l1_tick", "tests", timestamp_source="generated"))

    # a fixture file planted in the 'actual' tree is caught on read
    src = store.files("fixture", "NSE")[0]
    dst = tmp_path / "events" / "actual" / src.relative_to(tmp_path / "events" / "fixture")
    dst.parent.mkdir(parents=True)
    dst.write_bytes(src.read_bytes())
    with pytest.raises(LabelError):
        store.read("actual", "NSE")


def test_store_duckdb_query(tmp_path):
    pytest.importorskip("duckdb")
    store = EventStore(tmp_path / "events")
    store.write(chain_frame(), prov())
    q = store.query("SELECT contract_key, trade_date, count(*) AS n FROM events "
                    "GROUP BY 1, 2 ORDER BY 1, 2", "fixture", "NSE")
    assert len(q) == 6 and set(q["n"]) == {375}


# ------------------------------------------------------------------ quality
def defective_frame():
    """One option contract over 3 trading days with planted defects."""
    d1 = session_quotes("CE1", "2026-12-28")
    d3 = session_quotes("CE1", "2026-12-30")
    d3 = d3[(d3["ts_event"] < ist("2026-12-30 11:00")) | (d3["ts_event"] >= ist("2026-12-30 11:20"))]  # 20-min hole
    ev = pd.concat([d1, d3], ignore_index=True)                              # 2026-12-29 entirely missing
    dup = ev.iloc[[10]]
    crossed = ev.iloc[[20]].assign(bid_px_00=101.0, ask_px_00=100.0, ts_event=ev["ts_event"].iloc[20] + 1)
    early = ev.iloc[[30]].assign(ts_event=ist("2026-12-28 08:00"), ts_recv=ist("2026-12-28 08:00"))
    neg_lat = ev.iloc[[40]].assign(ts_recv=ev["ts_event"].iloc[40] - 5, ts_event=ev["ts_event"].iloc[40] + 2)
    stale_trade = pd.DataFrame({"ts_event": [ist("2026-12-30 11:10")], "ts_recv": [ist("2026-12-30 11:10")],
                                "sequence": [0], "instrument": ["CE1"], "event_type": ["TRADE"],
                                "trade_px": [100.0], "trade_sz": [65.0], "aggressor": [0]})
    ev = pd.concat([ev, dup, crossed, early, neg_lat, stale_trade], ignore_index=True)
    ev = ev.sort_values("ts_event", kind="stable").reset_index(drop=True)
    swap = ev.index[100]
    ev.iloc[[swap, swap + 1]] = ev.iloc[[swap + 1, swap]].to_numpy()          # one out-of-order pair
    return annotate(ev, prov(), CE)


def test_quality_report_finds_planted_defects():
    rep = quality_report(defective_frame(), gap_threshold_s=300, max_quote_age_s=60,
                         calendars={"NSE": NSECalendar(holidays=[])})
    r = rep.per_contract.loc[CE.key]
    assert r["duplicates"] == 1
    assert r["out_of_order"] >= 1
    assert r["crossed_quotes"] == 1 and r["invalid_book_rows"] == 1
    assert r["negative_latency"] == 1
    assert r["out_of_session"] == 1
    assert (r["trading_days"], r["missing_days"]) == (3, 1)                 # 28, 29 (missing), 30
    assert r["max_session_gap_s"] >= 600 and r["gaps_over_threshold"] >= 2       # hole split by the trade
    assert r["stale_rows"] == 1                                              # trade inside the quote hole
    assert r["worst_session_coverage"] == 0.0

    fails = rep.failures()
    for needle in ("duplicate", "out of order", "ts_recv < ts_event", "invalid book", "out-of-session",
                   "without events"):
        assert any(needle in f for f in fails), needle
    with pytest.raises(DataQualityError):
        rep.gate()
    md = rep.to_markdown(prov())
    assert "fixture" in md.splitlines()[2] and "FAILED" in md
    assert json.loads(rep.to_json())["per_contract"][CE.key]["missing_days"] == 1


def test_holidays_are_not_missing_days_and_clean_data_passes():
    ev = annotate(pd.concat([session_quotes("CE1", d) for d in ("2026-12-28", "2026-12-30")],
                            ignore_index=True), prov(), CE)
    without = quality_report(ev, calendars={"NSE": NSECalendar()})
    assert without.per_contract.loc[CE.key, "missing_days"] == 1
    assert any("holiday list not loaded" in n for n in without.notes)
    with_hol = quality_report(ev, calendars={"NSE": NSECalendar(holidays=["2026-12-29"])})
    assert with_hol.per_contract.loc[CE.key, "missing_days"] == 0
    assert with_hol.per_contract.loc[CE.key, "worst_session_coverage"] > 0.99
    with_hol.gate(QualityThresholds(min_session_coverage=0.99, max_session_gap_s=60, require_holidays=True))
    with pytest.raises(DataQualityError, match="holiday list not loaded"):
        without.gate(QualityThresholds(max_missing_days=5))                 # required by default
    without.gate(QualityThresholds(max_missing_days=5, require_holidays=False))   # explicit override


def test_sequence_gaps_and_snapshot_note():
    ev = session_quotes("CE1", "2026-12-28", step_s=600)
    ev["exch_seq"] = [1, 2, 3, 5, 6, 7, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
                      25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38][: len(ev)]
    p = prov(provider="kite", granularity="depth_snapshot")
    rep = quality_report(annotate(ev, p, CE), sequence_col="exch_seq", calendars={"NSE": NSECalendar(holidays=[])})
    r = rep.per_contract.loc[CE.key]
    assert (r["sequence_regressions"], r["sequence_jumps"]) == (1, 2)
    assert any("not exchange-level" in n for n in rep.notes)
    stream = quality_report(annotate(ev, p, CE), sequence_col="exch_seq", sequence_scope="stream",
                            calendars={"NSE": NSECalendar(holidays=[])})
    assert any("1 regressions, 2 jumps" in n for n in stream.notes)


def test_quality_on_cme_labelled_events():
    from fdsb.microstructure.ticks import generate_ticks
    from fdsb.tick import synthetic_events, validate_events

    ev = validate_events(synthetic_events(generate_ticks(n_days=1, session_hours=0.2, seed=3), seed=3),
                         gap_threshold_s=60)[0]
    p = Provenance("fdsb", "generate_ticks", "synthetic", "l1_tick", "fdsb.tick.io", timestamp_source="generated")
    rep = quality_report(annotate(ev, p, ES))
    r = rep.per_contract.loc[ES.key]
    assert r["rows"] == len(ev) and r["duplicates"] == 0 and r["invalid_book_rows"] == 0
    assert rep.exchange_calendars["CME"]["calendar"] == "CMEGlobexCalendar"
    assert DataClass(rep.labels["data_class"]) is DataClass.SYNTHETIC
