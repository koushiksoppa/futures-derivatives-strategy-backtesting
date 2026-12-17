"""Databento / CME integration tests.

* Hand-built tests construct frames shaped exactly like
  ``DBNStore.to_df(price_type="fixed")`` output, so the mapping logic is
  tested deterministically without any market data or client library.
* Fixture tests decode Databento's public GLBX.MDP3 sample files (ESH1,
  2020-12-28; Apache-2.0, fetched by scripts/fetch_databento_samples.py into
  a git-ignored folder). They are skipped when the files or the optional
  ``databento`` client are absent.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fdsb.tick import ExecutionConfig, TickBacktester, TickStrategy, validate_events
from fdsb.tick import databento as dbn
from fdsb.tick.instruments import InstrumentRegistry, SymbologyMap, select_front_month
from fdsb.tick.schema import QUOTE, TRADE, CLEAR, STATUS, F_LAST, F_SNAPSHOT, F_MAYBE_BAD_BOOK, F_BAD_TS_RECV
from fdsb.tick.sessions import trade_date, session_phase
from fdsb.tick.storage import TickDataStore, assert_single_class, REAL, SYNTHETIC
from fdsb.tick.validation import flag_stale_quotes

FIX = Path(__file__).parent / "fixtures" / "databento" / "GLBX.MDP3"
UNDEF = np.iinfo(np.int64).max
E9 = 1_000_000_000
T0 = 1_772_461_800_000_000_000          # 2026-03-02 14:30 UTC = 08:30 CT (Monday)


def _have_fixtures():
    try:
        import databento  # noqa: F401
    except ImportError:
        return False
    return (FIX / "test_data.mbp-10.dbn.zst").exists()


fixtures = pytest.mark.skipif(not _have_fixtures(),
                              reason="run scripts/fetch_databento_samples.py and pip install databento")

SYM = SymbologyMap(pd.DataFrame([{"raw_symbol": "ESH6", "instrument_id": 42,
                                  "start_date": np.datetime64("2026-03-01"),
                                  "end_date": np.datetime64("2026-03-04")}]))


def raw_mbp(rows, depth=2):
    """rows: dict(ts, action, side, price, size, flags, seq, bids=[(px,sz,ct)], asks=[...])."""
    out = []
    for r in rows:
        d = {"ts_recv": np.uint64(r["ts"] + 200), "ts_event": np.uint64(r["ts"]), "rtype": 10,
             "publisher_id": 1, "instrument_id": 42, "action": r["action"], "side": r.get("side", "N"),
             "depth": 0, "price": int(round(r.get("price", 0) * E9)) if r.get("price") is not None else UNDEF,
             "size": r.get("size", 0), "flags": r.get("flags", F_LAST), "ts_in_delta": 150,
             "sequence": r.get("seq", 0)}
        for k in range(depth):
            for s in ("bid", "ask"):
                lv = r.get(s + "s", [])
                px, sz, ct = lv[k] if k < len(lv) else (None, 0, 0)
                d[f"{s}_px_{k:02d}"] = UNDEF if px is None else int(round(px * E9))
                d[f"{s}_sz_{k:02d}"] = sz
                d[f"{s}_ct_{k:02d}"] = ct
        out.append(d)
    return pd.DataFrame(out)


BOOK = dict(bids=[(100.00, 10, 3), (99.75, 20, 5)], asks=[(100.25, 8, 2), (100.50, 15, 4)])


# ===================================================================== hand-built mapping
def test_mbp_mapping_scaling_sentinels_actions_and_flags():
    raw = raw_mbp([
        dict(ts=T0, action="A", side="B", price=100.0, size=1, seq=7, **BOOK),
        dict(ts=T0 + 10, action="C", side="A", price=100.5, size=15, seq=9,
             bids=BOOK["bids"], asks=[(100.25, 8, 2)], flags=F_LAST | F_BAD_TS_RECV),
        dict(ts=T0 + 20, action="T", side="A", price=100.0, size=3, seq=12, flags=0, **BOOK),
        dict(ts=T0 + 30, action="R", side="N", price=None, flags=F_LAST | F_SNAPSHOT | F_MAYBE_BAD_BOOK),
    ])
    ev = dbn.normalize_mbp(raw, SYM, "unit.dbn.zst", depth=2)
    assert list(ev["event_type"]) == [QUOTE, QUOTE, TRADE, CLEAR]
    assert ev.loc[0, "bid_px_00"] == 100.0 and ev.loc[0, "ask_px_01"] == 100.5
    assert ev.loc[0, "bid_ct_01"] == 5
    assert np.isnan(ev.loc[1, "ask_px_01"]) and np.isnan(ev.loc[1, "ask_sz_01"])   # UNDEF level
    t = ev.loc[2]
    assert (t["trade_px"], t["trade_sz"], t["aggressor"]) == (100.0, 3, -1)
    assert np.isnan(t["bid_px_00"])                                                 # trades carry no book
    assert list(ev["is_last"]) == [True, True, False, True]
    assert ev.loc[1, "bad_ts_recv"] and not ev.loc[0, "bad_ts_recv"]
    assert ev.loc[3, "is_snapshot"] and ev.loc[3, "maybe_bad_book"]
    assert (ev["ts_exch_send"] == ev["ts_recv"] - 150).all()
    assert list(ev["venue_sequence"]) == [7, 9, 12, 0]
    assert (ev["instrument"] == "ESH6").all() and not ev["synthetic"].any()
    assert ev["source"].iloc[0] == "databento:unit.dbn.zst"


def test_symbology_is_dated():
    sym = SymbologyMap(pd.DataFrame([
        {"raw_symbol": "ESH6", "instrument_id": 7, "start_date": np.datetime64("2026-03-01"),
         "end_date": np.datetime64("2026-03-02")},
        {"raw_symbol": "ESM6", "instrument_id": 7, "start_date": np.datetime64("2026-03-02"),
         "end_date": np.datetime64("2026-03-03")}]))
    day1, day2, day3 = T0 - 86_400 * E9, T0, T0 + 86_400 * E9
    assert list(sym.resolve([7, 7, 7], [day1, day2, day3])) == ["ESH6", "ESM6", None]


def test_price_and_timestamp_sentinels():
    assert np.isnan(dbn.price([UNDEF])[0]) and dbn.price([3_702_750_000_000])[0] == 3702.75
    ts = dbn.timestamp(np.array([np.iinfo(np.uint64).max, 5], dtype=np.uint64))
    assert ts.isna().tolist() == [True, False]


def test_identical_timestamps_keep_file_order_and_report_sequences():
    raw = raw_mbp([dict(ts=T0, action="A", side="B", seq=10, **BOOK),
                   dict(ts=T0, action="A", side="B", seq=11, bids=[(100.0, 11, 4)], asks=BOOK["asks"]),
                   dict(ts=T0, action="A", side="B", seq=11, bids=[(100.0, 11, 4)], asks=BOOK["asks"]),
                   dict(ts=T0 + 5, action="C", side="B", seq=9, **BOOK),
                   dict(ts=T0 + 9, action="A", side="B", seq=30, **BOOK)])
    ev = dbn.normalize_mbp(raw, SYM, "u", depth=2)
    clean, rep = validate_events(ev, order_by="ts_recv", allow_one_sided=True)
    assert rep.duplicates == 1
    assert list(clean["venue_sequence"]) == [10, 11, 9, 30]          # file order kept on ties
    assert rep.venue_sequence_regressions == 1 and rep.venue_sequence_jumps == 1


def test_one_sided_book_kept_when_allowed_and_empty_quote_rejected():
    raw = raw_mbp([dict(ts=T0, action="A", side="B", bids=[(100.0, 5, 1)], asks=[]),
                   dict(ts=T0 + 1, action="C", side="B", bids=[], asks=[])])
    ev = dbn.normalize_mbp(raw, SYM, "u", depth=2)
    clean, rep = validate_events(ev, order_by="ts_recv", allow_one_sided=True)
    assert rep.one_sided_quotes == 1 and len(clean) == 1           # both-sides-empty QUOTE dropped
    _, strict = validate_events(ev, order_by="ts_recv")
    assert strict.missing_top_of_book == 2


# ===================================================================== engine on real-format data
class Once(TickStrategy):
    def __init__(self, at=0, side=1, qty=1):
        self.at, self.side, self.qty, self.calls = at, side, qty, []

    def on_event(self, ctx):
        self.calls.append(ctx.index)
        if ctx.index == self.at:
            ctx.submit_market(self.side, self.qty)


def _engine(ev, strat, latency_ns, **kw):
    return TickBacktester(ev, strat, "ES=F", ExecutionConfig(order_latency_ns=latency_ns),
                          initial_capital=100_000, clock="ts_recv", **kw).run()


def test_packet_gating_never_uses_half_applied_book():
    raw = raw_mbp([
        dict(ts=T0, action="A", side="B", **BOOK),
        # one exchange event split over two records: ask level removed, then re-added higher
        dict(ts=T0 + 1_000, action="C", side="A", flags=0, bids=BOOK["bids"], asks=[(100.75, 1, 1)]),
        dict(ts=T0 + 2_000, action="A", side="A", flags=F_LAST, bids=BOOK["bids"],
             asks=[(100.50, 9, 1), (100.75, 1, 1)]),
        dict(ts=T0 + 9_000, action="A", side="B", **BOOK),
    ])
    ev = dbn.normalize_mbp(raw, SYM, "u", depth=2)
    strat = Once(at=0)
    res = _engine(ev, strat, latency_ns=1_500)          # arrives while the packet is open
    assert res.fills.iloc[0]["price"] == 100.50          # not the intermediate 100.75
    assert res.fills.iloc[0]["event_index"] == 3
    assert 1 not in strat.calls                          # strategy never saw the half-applied book
    ungated = TickBacktester(ev, Once(at=0), "ES=F", ExecutionConfig(order_latency_ns=1_500),
                             initial_capital=100_000, clock="ts_recv", gate_packets=False).run()
    assert ungated.fills.iloc[0]["price"] == 100.75      # what a naive replay would do


def test_clear_empties_book_and_orders_are_rejected():
    raw = raw_mbp([dict(ts=T0, action="A", side="B", **BOOK),
                   dict(ts=T0 + 10, action="R", side="N", price=None),
                   dict(ts=T0 + 50, action="A", side="B", **BOOK)])
    ev = dbn.normalize_mbp(raw, SYM, "u", depth=2)
    res = _engine(ev, Once(at=0), latency_ns=20)
    assert res.orders.iloc[0]["status"] == "REJECTED" and res.orders.iloc[0]["reject_reason"] == "NO_BOOK"


def _status_rows(rows):
    df = pd.DataFrame([{"ts_recv": np.uint64(t), "ts_event": np.uint64(t), "rtype": 18, "publisher_id": 1,
                        "instrument_id": 42, "action": a, "reason": 1, "trading_event": 0,
                        "is_trading": tr, "is_quoting": "Y", "is_short_sell_restricted": "~"}
                       for t, a, tr in rows])
    return dbn.normalize_status(df, SYM, "status.u")


def test_status_halts_trading_and_flags_stale():
    book = dbn.normalize_mbp(raw_mbp([dict(ts=T0, action="A", side="B", **BOOK),
                                      dict(ts=T0 + 100, action="A", side="B", **BOOK),
                                      dict(ts=T0 + 300, action="A", side="B", **BOOK)]), SYM, "u", depth=2)
    # book rows are captured (ts_recv) at T0+200, +300, +500
    status = _status_rows([(T0 + 250, 8, "N"), (T0 + 450, 7, "Y")])    # HALT ... TRADING
    ev = dbn.merge_status(book, status)
    assert list(ev["event_type"]) == [QUOTE, STATUS, QUOTE, STATUS, QUOTE]
    flagged, counts = flag_stale_quotes(ev)
    assert list(flagged["stale_reason"]) == ["", "not_trading", "not_trading", "", ""]
    res = _engine(ev, Once(at=0), latency_ns=120)                      # arrives during the halt
    assert res.orders.iloc[0]["reject_reason"] == "NOT_TRADING"
    res2 = _engine(ev, Once(at=0), latency_ns=10)                      # arrives before the halt
    assert len(res2.fills) == 1


def test_stale_reasons_snapshot_bad_book_and_quote_age():
    raw = raw_mbp([
        dict(ts=T0, action="A", side="B", flags=F_LAST | F_SNAPSHOT, **BOOK),
        dict(ts=T0 + 1 * E9, action="T", side="B", price=100.25, size=1, flags=F_LAST),
        dict(ts=T0 + 2 * E9, action="A", side="B", flags=F_LAST, **BOOK),            # live update
        dict(ts=T0 + 9 * E9, action="T", side="B", price=100.25, size=1, flags=F_LAST),  # 7 s old book
        dict(ts=T0 + 10 * E9, action="A", side="B", flags=F_LAST | F_MAYBE_BAD_BOOK, **BOOK),
        dict(ts=T0 + 11 * E9, action="A", side="B", flags=F_LAST, **BOOK),
        dict(ts=T0 + 12 * E9, action="R", side="N", price=None),
        dict(ts=T0 + 13 * E9, action="T", side="A", price=101.0, size=1, flags=F_LAST),   # outside empty book? no
    ])
    ev = dbn.normalize_mbp(raw, SYM, "u", depth=2)
    out, counts = flag_stale_quotes(ev, max_quote_age_s=5)
    assert list(out["stale_reason"]) == ["snapshot_book", "snapshot_book", "", "quote_age",
                                         "after_bad_book", "after_bad_book", "", ""]
    assert counts["snapshot_book"] == 2 and counts["after_bad_book"] == 2 and counts["quote_age"] == 1
    res = _engine(out, Once(at=4), latency_ns=10)
    assert res.orders.empty                       # strategy is not called on a stale book


def test_mixed_data_classes_are_refused(tmp_path):
    ev = dbn.normalize_mbp(raw_mbp([dict(ts=T0, action="A", side="B", **BOOK)]), SYM, "u", depth=2)
    mixed = pd.concat([ev, ev.assign(synthetic=True)], ignore_index=True)
    with pytest.raises(ValueError):
        TickBacktester(mixed, Once(), "ES=F")
    store = TickDataStore(tmp_path)
    with pytest.raises(ValueError):
        store.write(ev, SYNTHETIC, "glbx_mdp3", "mbp-10")
    with pytest.raises(ValueError):
        assert_single_class(ev.assign(synthetic=True), REAL)
    store.write(ev, REAL, "glbx_mdp3", "mbp-10")
    assert (tmp_path / "normalized" / "real" / "glbx_mdp3" / "mbp-10" / "trade_date=2026-03-02").exists()
    back = store.read(REAL, "glbx_mdp3", "mbp-10", trade_dates=["2026-03-02"])
    assert len(back) == 1 and back["instrument"].iloc[0] == "ESH6"
    with pytest.raises(FileNotFoundError):
        store.read(SYNTHETIC, "glbx_mdp3", "mbp-10")


# ===================================================================== sessions & instruments
def test_chicago_trade_date_and_phases_across_dst():
    ct = lambda s: pd.Timestamp(s, tz="America/Chicago").value   # noqa: E731
    cases = {
        "2026-03-01 17:30": ("2026-03-02", "eth"),       # Sunday evening open -> Monday, CST
        "2026-03-02 09:00": ("2026-03-02", "rth"),
        "2026-03-02 15:30": ("2026-03-02", "eth"),
        "2026-03-02 16:30": ("2026-03-02", "maintenance"),
        "2026-03-02 17:00": ("2026-03-03", "eth"),
        "2026-07-06 08:29": ("2026-07-06", "eth"),       # CDT (UTC-5)
        "2026-07-06 08:30": ("2026-07-06", "rth"),
    }
    ts = [ct(k) for k in cases]
    assert [str(d) for d in trade_date(ts)] == [v[0] for v in cases.values()]
    assert list(session_phase(ts)) == [v[1] for v in cases.values()]


def _defs():
    rows = []
    for sym, iid, exp, act in (("ESH6", 1, "2026-03-20 13:30", "2025-03-21"),
                               ("ESM6", 2, "2026-06-18 13:30", "2025-06-20"),
                               ("ESH6-ESM6", 3, "2026-03-20 13:30", "2025-03-21")):
        rows.append({"valid_from_ns": T0 - 10 * 86_400 * E9, "instrument_id": iid, "raw_symbol": sym,
                     "security_update_action": "A", "instrument_class": "S" if "-" in sym else "F",
                     "security_type": "FUT", "asset": "ES", "exchange": "XCME", "currency": "USD",
                     "tick_size": 0.25, "multiplier": 50.0,
                     "expiration_ns": pd.Timestamp(exp, tz="UTC").value,
                     "activation_ns": pd.Timestamp(act, tz="UTC").value,
                     "maturity_year": 2026, "maturity_month": 3})
    return pd.DataFrame(rows)


def test_registry_and_front_month_rule():
    reg = InstrumentRegistry(_defs())
    assert [i.raw_symbol for i in reg.outrights("ES")] == ["ESH6", "ESM6"]      # spread excluded
    es = reg.get(raw_symbol="ESH6", at_ns=T0)
    assert es.contract_spec().tick_value == 12.5 and es.is_outright
    assert select_front_month(reg, "2026-03-02") == ("ESH6", "nearest expiry (no volume information)")
    sym, why = select_front_month(reg, "2026-03-13", cleared_volume=pd.Series({"ESH6": 4e5, "ESM6": 1.2e6}))
    assert sym == "ESM6" and why.startswith("max cleared volume")
    assert select_front_month(reg, "2026-03-21")[0] == "ESM6"                  # ESH6 expired
    with pytest.raises(KeyError):
        reg.get(raw_symbol="ESZ9")


# ===================================================================== public Databento fixtures
@fixtures
def test_fixture_mbp10_decodes_and_runs_through_engine():
    ev, prov = dbn.load(FIX / "test_data.mbp-10.dbn.zst")
    assert prov["dataset"] == "GLBX.MDP3" and prov["schema"] == "mbp-10" and len(prov["sha256"]) == 64
    assert (ev["instrument"] == "ESH1").all() and ev["is_last"].all()
    assert ev.loc[0, "bid_px_00"] == 3702.25 and ev.loc[0, "ask_px_00"] == 3702.75
    assert ev.loc[0, "bid_ct_00"] == 11
    clean, rep = validate_events(ev, order_by="ts_recv", allow_one_sided=True)
    assert rep.rows_out == 4 and rep.crossed_quotes == 0
    res = _engine(clean, Once(at=0), latency_ns=50_000)
    assert res.fills.iloc[0]["price"] == 3702.75


@fixtures
def test_fixture_symbology_matches_official_client():
    import databento as db

    with open(FIX / "test_data.trades.dbn.zst", "rb") as f:
        store = db.DBNStore.from_bytes(f.read())
    official = store.to_df(map_symbols=True, pretty_ts=False).reset_index()["symbol"].tolist()
    ours = dbn.load(FIX / "test_data.trades.dbn.zst")[0]["instrument"].tolist()
    assert ours == official


@fixtures
def test_fixture_definition_statistics_status_mbo():
    defs, _ = dbn.load(FIX / "test_data.definition.dbn.zst")
    info = InstrumentRegistry(defs).get(raw_symbol="ESH1")
    assert (info.tick_size, info.multiplier, info.asset, info.instrument_class) == (0.25, 50.0, "ES", "F")
    assert info.expiration == pd.Timestamp("2021-03-19 13:30", tz="UTC")
    assert defs["contract_multiplier_raw"].isna().all()                 # sentinel, not a multiplier

    stats, _ = dbn.load(FIX / "test_data.statistics.dbn.zst")
    assert set(stats["stat_name"]) == {"highest_bid", "session_high"}
    assert stats["quantity"].isna().all() and stats["ts_ref"].isna().all()

    status, _ = dbn.load(FIX / "test_data.status.dbn.zst")
    assert status["is_trading"].tolist() == [True, False, False, True]
    assert status["status_action_name"].tolist()[:2] == ["TRADING", "PRE_OPEN"]

    mbo, _ = dbn.load(FIX / "test_data.mbo.dbn.zst")
    assert mbo["is_snapshot"].all() and mbo["bad_ts_recv"].all()
    from fdsb.tick.book import mbo_to_mbp
    book = mbo_to_mbp(mbo, depth=4, emit="all")
    last = book.iloc[-1]
    assert last["bid_px_00"] == 3675.75 and last["bid_px_03"] == 3675.0


@fixtures
def test_fixture_trade_reconciliation_and_ingest(tmp_path):
    mbp, _ = dbn.load(FIX / "test_data.mbp-10.dbn.zst")
    trades, _ = dbn.load(FIX / "test_data.trades.dbn.zst")
    rec = dbn.reconcile_trades(mbp, trades)
    assert rec["trades_schema"] == 4 and rec["mbp_trades"] == 0 and rec["only_in_trades"] == 4
    store = TickDataStore(tmp_path)
    dbn.ingest_file(FIX / "test_data.mbp-10.dbn.zst", store)
    manifest = tmp_path / "manifests" / "real" / "glbx_mdp3" / "mbp-10" / "test_data.mbp-10.dbn.zst.json"
    assert manifest.exists() and "Licensed market data" in manifest.read_text()
    from fdsb.tick.io import query
    n = query("SELECT count(*) AS n, min(trade_date) AS d FROM read_parquet($g, hive_partitioning=true)",
              g=store.glob(REAL, "glbx_mdp3", "mbp-10"))
    assert int(n["n"].iloc[0]) == 4
    assert pd.Timestamp(n["d"].iloc[0]).date() == pd.Timestamp("2020-12-28").date()   # duckdb types the partition as DATE


def test_mbo_snapshot_sequence_then_live_book_and_no_fills_on_snapshot_book():
    """Databento snapshot: R (clear) + F_SNAPSHOT adds ending with F_LAST, then live updates.
    The snapshot book is reconstructed but flagged; orders arriving before the first live
    update are rejected as STALE_BOOK."""
    from fdsb.tick.book import mbo_to_mbp

    S = F_SNAPSHOT
    rows = [dict(ts_event=T0, ts_recv=T0, instrument="ESH6", action="R", order_id=0, side="N", price=np.nan, size=0, flags=S),
            dict(ts_event=T0, ts_recv=T0, instrument="ESH6", action="A", order_id=1, side="B", price=100.0, size=5, flags=S),
            dict(ts_event=T0, ts_recv=T0, instrument="ESH6", action="A", order_id=2, side="A", price=100.25, size=4, flags=S | F_LAST),
            dict(ts_event=T0 + 10, ts_recv=T0 + 10, instrument="ESH6", action="A", order_id=3, side="B", price=100.0, size=2, flags=F_LAST),
            dict(ts_event=T0 + 20, ts_recv=T0 + 20, instrument="ESH6", action="C", order_id=2, side="A", price=100.25, size=4, flags=F_LAST),
            dict(ts_event=T0 + 30, ts_recv=T0 + 30, instrument="ESH6", action="A", order_id=4, side="A", price=100.5, size=3, flags=F_LAST)]
    mbo = pd.DataFrame(rows)
    mbo["is_snapshot"] = (mbo["flags"] & F_SNAPSHOT) > 0
    mbp = mbo_to_mbp(mbo, depth=2)
    assert list(mbp["event_type"]) == [CLEAR, QUOTE, QUOTE, QUOTE, QUOTE]
    snap = mbp.iloc[1]
    assert snap["is_snapshot"] and (snap["bid_px_00"], snap["bid_sz_00"], snap["ask_px_00"]) == (100.0, 5, 100.25)
    live = mbp.iloc[2]
    assert not live["is_snapshot"] and live["bid_sz_00"] == 7 and live["bid_ct_00"] == 2
    flagged, counts = flag_stale_quotes(mbp)
    assert list(flagged["stale_reason"]) == ["snapshot_book", "snapshot_book", "", "", ""]
    res = TickBacktester(flagged, Once(at=0), "ES=F", ExecutionConfig(order_latency_ns=1),
                         initial_capital=100_000, clock="ts_recv").run()
    assert res.orders.empty                       # no decisions on the snapshot book
    res2 = TickBacktester(flagged, Once(at=2), "ES=F", ExecutionConfig(order_latency_ns=1),
                          initial_capital=100_000, clock="ts_recv").run()
    assert res2.fills.iloc[0]["price"] == 100.25  # arrives (T0+11) before the cancel at T0+20
    res3 = TickBacktester(flagged, Once(at=2), "ES=F", ExecutionConfig(order_latency_ns=15),
                          initial_capital=100_000, clock="ts_recv").run()
    assert res3.fills.empty                       # arrives after the only ask was cancelled:
    assert res3.orders.iloc[0]["status"] == "CANCELLED"   # no ask liquidity -> no invented fill
