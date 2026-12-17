"""Tick data, validation, order book, execution and microstructure tests.

All fixtures are tiny hand-built event streams with known expected outputs.
"""

import numpy as np
import pandas as pd
import pytest

from fdsb.contracts import get_contract
from fdsb.tick import ExecutionConfig, TickBacktester, TickStrategy, validate_events, normalize_timestamps
from fdsb.tick.book import L3Book, mbo_to_mbp
from fdsb.tick.features import microstructure_features
from fdsb.tick.io import write_parquet, read_parquet, query, synthetic_events
from fdsb.tick.schema import QUOTE, TRADE, level_columns

ES = get_contract("ES=F")          # tick 0.25, multiplier 50, commission 2.0


def ev(rows, depth=1):
    """rows: (ts, 'Q', [bids], [bid_sizes], [asks], [ask_sizes]) or (ts, 'T', px, sz, aggressor)."""
    out = []
    for r in rows:
        d = {"ts_event": r[0], "instrument": "TEST", "source": "unit-test", "synthetic": True}
        for c in level_columns(depth) + ["trade_px", "trade_sz"]:
            d[c] = np.nan
        d["aggressor"] = 0
        if r[1] == "Q":
            d["event_type"] = QUOTE
            for k in range(depth):
                d[f"bid_px_{k:02d}"] = r[2][k] if k < len(r[2]) else np.nan
                d[f"bid_sz_{k:02d}"] = r[3][k] if k < len(r[3]) else np.nan
                d[f"ask_px_{k:02d}"] = r[4][k] if k < len(r[4]) else np.nan
                d[f"ask_sz_{k:02d}"] = r[5][k] if k < len(r[5]) else np.nan
        else:
            d["event_type"] = TRADE
            d["trade_px"], d["trade_sz"], d["aggressor"] = r[2], r[3], r[4]
        out.append(d)
    df = pd.DataFrame(out)
    df["ts_recv"] = df["ts_event"]
    df["sequence"] = np.arange(len(df))
    return df


class Script(TickStrategy):
    """Submit a fixed list of actions at given event indices."""

    def __init__(self, actions):
        self.actions = actions          # {event_index: [("mkt", side, qty) | ("lmt", side, qty, px) | ("cxl", n)]}
        self.ids = []

    def on_event(self, ctx):
        for a in self.actions.get(ctx.index, []):
            if a[0] == "mkt":
                self.ids.append(ctx.submit_market(a[1], a[2]))
            elif a[0] == "lmt":
                self.ids.append(ctx.submit_limit(a[1], a[2], a[3]))
            elif a[0] == "cxl":
                ctx.cancel(self.ids[a[1]])


def run(events, actions, **cfg):
    cfg.setdefault("order_latency_ns", 0)
    return TickBacktester(events, Script(actions), ES, ExecutionConfig(**cfg), initial_capital=100_000).run()


# ------------------------------------------------------------------ 1. timestamps / ordering
def test_normalize_timestamps_units_agree():
    ns = 1_772_443_800_123_456_789
    expected = normalize_timestamps([ns])[0]
    assert normalize_timestamps([ns // 1000])[0] == expected // 1000 * 1000                   # us
    assert normalize_timestamps([ns // 1_000_000])[0] == expected // 1_000_000 * 1_000_000   # ms
    assert normalize_timestamps(["2026-03-02T09:30:00.123456789Z"])[0] == normalize_timestamps(
        ["2026-03-02 04:30:00.123456789-05:00"])[0]


def test_out_of_order_events_are_sorted_and_counted():
    df = ev([(30, "Q", [100], [1], [101], [1]), (10, "Q", [100], [2], [101], [2]),
             (20, "Q", [100], [3], [101], [3])])
    clean, rep = validate_events(df)
    assert list(clean["ts_event"]) == [10, 20, 30]
    assert rep.out_of_order == 1


def test_engine_rejects_unsorted_events():
    df = ev([(30, "Q", [100], [1], [101], [1]), (10, "Q", [100], [2], [101], [2])])
    with pytest.raises(ValueError):
        TickBacktester(df, Script({}), ES)


# ------------------------------------------------------------------ 2-3. duplicates / invalid quotes
def test_duplicates_removed():
    row = (10, "Q", [100], [1], [101], [1])
    clean, rep = validate_events(ev([row, row, (20, "T", 100.5, 2, 1), (20, "T", 100.5, 2, 1)]))
    assert rep.duplicates == 2 and len(clean) == 2


def test_invalid_quotes_detected_and_dropped():
    df = ev([
        (1, "Q", [100.0, 99.75], [5, 5], [100.25, 100.5], [5, 5]),     # valid
        (2, "Q", [100.5, 100.25], [5, 5], [100.25, 100.5], [5, 5]),    # crossed
        (3, "Q", [100.25, 100.0], [5, 5], [100.25, 100.5], [5, 5]),    # locked
        (4, "Q", [-1.0, -1.25], [5, 5], [100.25, 100.5], [5, 5]),      # non-positive
        (5, "Q", [100.0, 99.75], [-5, 5], [100.25, 100.5], [5, 5]),    # negative size
        (6, "Q", [100.0, 100.25], [5, 5], [100.5, 100.75], [5, 5]),    # bid levels not decreasing
        (7, "T", 0.0, 1, 1),                                           # invalid trade
        (8, "Q", [np.nan], [5], [100.5], [5]),                         # missing top of book
    ], depth=2)
    clean, rep = validate_events(df)
    assert (rep.crossed_quotes, rep.locked_quotes, rep.nonpositive_prices, rep.negative_sizes,
            rep.non_monotone_levels, rep.invalid_trades, rep.missing_top_of_book) == (1, 1, 1, 1, 1, 1, 1)
    assert list(clean["ts_event"]) == [1]
    clean_locked, _ = validate_events(df, allow_locked=True)
    assert 3 in set(clean_locked["ts_event"])


# ------------------------------------------------------------------ 4. no look-ahead
def test_order_fills_on_book_at_arrival_not_decision():
    df = ev([(0, "Q", [99.75], [10], [100.0], [10]),
             (1_000, "Q", [100.25], [10], [100.5], [10]),
             (10_000, "Q", [100.75], [10], [101.0], [10])])
    res = run(df, {0: [("mkt", 1, 1)]}, order_latency_ns=5_000)
    f = res.fills.iloc[0]
    assert f["price"] == 100.5                     # book live at t=5000, not the decision quote
    assert (f["ts_event"], f["ts_arrival"], f["ts_exec"]) == (0, 5_000, 5_000)
    assert f["event_index"] == 2                   # executed just before event 2 was applied


def test_no_fill_against_stale_snapshot_at_same_timestamp():
    df = ev([(0, "Q", [99.75], [10], [100.0], [10]),
             (0, "Q", [100.75], [10], [101.0], [10]),       # same exchange timestamp
             (50, "Q", [100.75], [10], [101.0], [10])])
    res = run(df, {0: [("mkt", 1, 1)]}, order_latency_ns=0)
    assert res.fills.iloc[0]["price"] == 101.0


def test_timestamps_are_causal_on_synthetic_run():
    from fdsb.microstructure.ticks import generate_ticks
    from fdsb.tick.strategies import ImbalanceStrategy

    raw = generate_ticks(n_days=1, events_per_sec=2, seed=11, session_hours=0.5)
    events, _ = validate_events(synthetic_events(raw))
    res = TickBacktester(events, ImbalanceStrategy(mode="maker"), ES,
                         ExecutionConfig(md_latency_ns=100_000, order_latency_ns=2_000_000)).run()
    f = res.fills
    assert len(f) > 0
    assert (f["ts_observe"] == f["ts_event"] + 100_000).all()
    assert (f["ts_arrival"] == f["ts_submit"] + 2_000_000).all()
    assert (f["ts_exec"] >= f["ts_arrival"]).all() and (f["ts_exec"] > f["ts_event"]).all()
    decided = np.searchsorted(events["ts_event"].to_numpy(), f["ts_event"].to_numpy(), side="right") - 1
    assert (f["event_index"].to_numpy() > decided).all()


# ------------------------------------------------------------------ 5-8. fills, partials, costs
BOOK_L3 = ([99.75, 99.5, 99.25], [4, 6, 8], [100.0, 100.25, 100.5], [2, 3, 5])


def test_market_order_walks_depth():
    df = ev([(0, "Q", *BOOK_L3), (10, "Q", *BOOK_L3)], depth=3)
    res = run(df, {0: [("mkt", 1, 4)]})
    assert list(zip(res.fills["price"], res.fills["qty"])) == [(100.0, 2), (100.25, 2)]
    assert res.fills["liquidity"].eq("TAKER").all()


def test_market_order_partial_fill_on_thin_book():
    df = ev([(0, "Q", [99.75], [3], [100.0], [2]), (10, "Q", [99.75], [3], [100.0], [2])])
    res = run(df, {0: [("mkt", 1, 5)]})
    assert res.fills["qty"].sum() == 2
    assert res.orders.iloc[0]["status"] == "PARTIAL_CANCELLED"
    assert res.stats["partial_fills"] == 1


def test_marketable_limit_takes_then_rests():
    moved_away = ([99.75, 99.5, 99.25], [4, 6, 8], [100.5, 100.75, 101.0], [5, 5, 5])
    df = ev([(0, "Q", *BOOK_L3), (10, "Q", *moved_away)], depth=3)
    res = run(df, {0: [("lmt", 1, 10, 100.25)]})
    assert res.fills["qty"].sum() == 5                 # 2 @ 100.00 + 3 @ 100.25, never 100.50
    assert res.fills["price"].max() == 100.25
    assert res.orders.iloc[0]["status"] == "EXPIRED"   # remainder was resting at end of data


def test_replayed_snapshot_crossing_resting_limit_fills_it():
    """Documented replay limitation: historical snapshots do not know about our
    earlier trades, so asks <= our resting bid on a later snapshot fill us."""
    df = ev([(0, "Q", *BOOK_L3), (10, "Q", *BOOK_L3)], depth=3)
    res = run(df, {0: [("lmt", 1, 10, 100.25)]})
    assert list(res.fills["liquidity"]) == ["TAKER", "TAKER", "MAKER"]
    assert res.fills["qty"].sum() == 10


def test_resting_limit_fill_rules():
    q = (0, "Q", [99.75], [5], [100.0], [5])
    df = ev([q,
             (10, "T", 99.75, 4, -1),                  # print AT our price: no fill (back of queue)
             (20, "T", 99.5, 3, -1),                   # trade-through: fill 3 @ 99.75
             (30, "T", 99.5, 3, 1),                    # buyer-initiated: cannot hit our bid
             (40, "Q", [99.25], [5], [99.5], [1]),     # asks cross through our bid: fill 1 more
             (50, "Q", [99.25], [5], [99.5], [9])])
    res = run(df, {0: [("lmt", 1, 4, 99.75)]})
    assert list(res.fills["qty"]) == [3, 1]
    assert (res.fills["price"] == 99.75).all() and res.fills["liquidity"].eq("MAKER").all()
    assert list(res.fills["ts_exec"]) == [20, 40]
    assert res.orders.iloc[0]["status"] == "FILLED"


def test_touch_fill_probability_one_fills_at_touch():
    df = ev([(0, "Q", [99.75], [5], [100.0], [5]), (10, "T", 99.75, 4, -1), (20, "Q", [99.75], [5], [100.0], [5])])
    res = run(df, {0: [("lmt", 1, 2, 99.75)]}, touch_fill_prob=1.0)
    assert res.fills["qty"].sum() == 2


def test_cancel_with_latency():
    df = ev([(0, "Q", [99.75], [5], [100.0], [5]), (100, "Q", [99.75], [5], [100.0], [5]),
             (150, "T", 99.5, 5, -1), (300, "T", 99.5, 5, -1), (400, "Q", [99.75], [5], [100.0], [5])])
    # limit at t=0 arrives t=50; cancel sent at t=100 arrives t=150 -> processed before event at 300,
    # but the print at t=150 happens before the cancel is processed (arrival 150 is not < 150)
    res = run(df, {0: [("lmt", 1, 10, 99.75)], 1: [("cxl", 0)]}, order_latency_ns=50)
    assert res.fills["qty"].sum() == 5
    assert res.orders.iloc[0]["status"] == "PARTIAL_CANCELLED"


def test_slippage_and_fees_exact_cash():
    df = ev([(0, "Q", [99.75], [10], [100.0], [10]), (10, "Q", [99.75], [10], [100.0], [10])])
    res = run(df, {0: [("mkt", 1, 2)]}, slippage_ticks=2, exchange_fee_per_contract=1.0)
    f = res.fills.iloc[0]
    assert f["price"] == 100.5                         # 100 + 2 ticks * 0.25
    assert f["fee"] == pytest.approx(2 * (2.0 + 1.0))
    # equity = cash + pos * mid * mult; mid = 99.875
    expected = 100_000 - 2 * 100.5 * 50 - 6.0 + 2 * 99.875 * 50
    assert res.equity.iloc[-1] == pytest.approx(expected)


def test_limit_order_never_slips_past_limit():
    df = ev([(0, "Q", [99.75], [10], [100.0], [10]), (10, "Q", [99.75], [10], [100.0], [10])])
    res = run(df, {0: [("lmt", 1, 1, 100.0)]}, slippage_ticks=3)
    assert res.fills.iloc[0]["price"] == 100.0


# ------------------------------------------------------------------ 9. contract tick values / PnL
@pytest.mark.parametrize("sym,tick_value", [("ES=F", 12.5), ("NQ=F", 5.0), ("CL=F", 10.0), ("ZN=F", 15.625)])
def test_contract_tick_values(sym, tick_value):
    assert get_contract(sym).tick_value == pytest.approx(tick_value)


def test_round_trip_pnl_one_tick_es():
    df = ev([(0, "Q", [99.75], [10], [100.0], [10]),
             (10, "Q", [100.25], [10], [100.5], [10]),
             (20, "Q", [100.25], [10], [100.5], [10])])
    res = run(df, {0: [("mkt", 1, 1)], 1: [("mkt", -1, 1)]})
    # buy @ 100.00, sell @ 100.25 -> +1 tick = $12.50, minus 2 x $2 commission
    assert res.round_trips["pnl"].iloc[0] == pytest.approx(12.5 - 4.0)
    assert res.stats["net_pnl"] == pytest.approx(8.5)


# ------------------------------------------------------------------ L3 book / IO / features
def test_l3_book_reconstruction():
    """CME/Databento semantics: a fill (F) and trade (T) do not touch the book;
    the venue follows them with the book change itself (here an M size-down)."""
    mbo = pd.DataFrame([
        dict(ts_event=1, instrument="T", action="A", order_id=1, side="B", price=99.75, size=5),
        dict(ts_event=2, instrument="T", action="A", order_id=2, side="B", price=99.75, size=3),
        dict(ts_event=3, instrument="T", action="A", order_id=3, side="A", price=100.0, size=4),
        dict(ts_event=4, instrument="T", action="A", order_id=4, side="B", price=99.5, size=7),
        dict(ts_event=5, instrument="T", action="C", order_id=1, side="B", price=99.75, size=5),
        dict(ts_event=6, instrument="T", action="T", order_id=0, side="B", price=100.0, size=1),
        dict(ts_event=6, instrument="T", action="F", order_id=3, side="A", price=100.0, size=1),
        dict(ts_event=6, instrument="T", action="M", order_id=3, side="A", price=100.0, size=3),
        dict(ts_event=7, instrument="T", action="M", order_id=2, side="B", price=99.5, size=2),
    ])
    mbp = mbo_to_mbp(mbo, depth=2)
    quotes = mbp[mbp["event_type"] == QUOTE]
    last = quotes.iloc[-1]
    assert (last["bid_px_00"], last["bid_sz_00"], last["bid_ct_00"]) == (99.5, 9, 2)   # 7 + moved 2
    assert np.isnan(last["bid_px_01"])
    assert (last["ask_px_00"], last["ask_sz_00"]) == (100.0, 3)                       # not 2: no double count
    trade = mbp[mbp["event_type"] == TRADE].iloc[0]
    assert (trade["trade_px"], trade["aggressor"]) == (100.0, 1)
    with pytest.raises(ValueError):
        L3Book().apply("X")


def test_l3_fill_does_not_modify_book_by_default():
    book = L3Book()
    book.apply("A", 1, "A", 100.0, 4)
    book.apply("F", 1, "A", 100.0, 1)
    book.apply("T", 0, "B", 100.0, 1)
    assert book.top(1)[1][0] == (100.0, 4)
    venue_without_book_updates = L3Book(fills_modify_book=True)
    venue_without_book_updates.apply("A", 1, "A", 100.0, 4)
    venue_without_book_updates.apply("F", 1, "A", 100.0, 1)
    assert venue_without_book_updates.top(1)[1][0] == (100.0, 3)


def test_l3_modify_priority_rules():
    book = L3Book()
    for oid, sz in ((1, 5), (2, 3), (3, 2)):
        book.apply("A", oid, "B", 99.75, sz)
    assert book.queue_ahead(2) == 5
    book.apply("M", 1, "B", 99.75, 4)           # size down at same price: keeps priority
    assert book.queue_ahead(1) == 0 and book.queue_ahead(2) == 4
    book.apply("M", 1, "B", 99.75, 6)           # size up: back of the queue
    assert book.queue_ahead(1) == 3 + 2 and book.queue_ahead(2) == 0
    book.apply("M", 2, "B", 99.5, 3)            # price change: new level, loses priority
    assert book.top(2)[0] == [(99.75, 8), (99.5, 3)]


def test_l3_anomalies_counted_not_raised():
    book = L3Book()
    book.apply("C", 42, "B", 99.0, 1)
    book.apply("M", 43, "A", 101.0, 2)          # unknown modify -> treated as add
    book.apply("A", 43, "A", 101.0, 2)          # duplicate add
    assert dict(book.anomalies) == {"cancel_unknown_order": 1, "modify_unknown_order": 1, "duplicate_add": 1}
    assert book.top(1)[1][0] == (101.0, 2)


def test_mbo_emits_quotes_only_on_f_last_and_clear_rows():
    rows = [dict(ts_event=1, instrument="T", action="A", order_id=1, side="B", price=99.75, size=5, flags=0),
            dict(ts_event=1, instrument="T", action="A", order_id=2, side="A", price=100.0, size=5, flags=128),
            dict(ts_event=2, instrument="T", action="R", order_id=0, side="N", price=np.nan, size=0, flags=128),
            dict(ts_event=3, instrument="T", action="A", order_id=3, side="B", price=99.5, size=1, flags=128)]
    out = mbo_to_mbp(pd.DataFrame(rows), depth=1)
    assert list(out["event_type"]) == [QUOTE, "CLEAR", QUOTE]
    first = out.iloc[0]
    assert (first["bid_px_00"], first["ask_px_00"]) == (99.75, 100.0)   # consistent book only
    assert np.isnan(out.iloc[2]["ask_px_00"]) and out.iloc[2]["bid_px_00"] == 99.5
    assert len(mbo_to_mbp(pd.DataFrame(rows), depth=1, emit="all")) == 4


def test_parquet_roundtrip_and_duckdb(tmp_path):
    df = ev([(i * 10, "Q", [99.75], [5], [100.0], [5]) for i in range(20)])
    path = write_parquet(df, tmp_path / "ticks.parquet")
    back = read_parquet(path, start_ns=50, end_ns=100)
    assert list(back["ts_event"]) == [50, 60, 70, 80, 90]
    pytest.importorskip("duckdb")
    n = query("SELECT count(*) AS n FROM read_parquet($p) WHERE ts_event >= 100", p=str(path))
    assert int(n["n"].iloc[0]) == 10


def test_microstructure_feature_definitions():
    df = ev([(0, "Q", [100.0], [30], [100.25], [10]),
             (1, "Q", [100.0], [40], [100.25], [10]),       # bid size up 10 -> OFI +10
             (2, "Q", [100.25], [5], [100.5], [10]),        # bid up: +5; ask up: +10 (old ask qty)
             (3, "T", 100.5, 4, 1),
             (4, "T", 100.25, 1, -1)])
    f = microstructure_features(df, window_s=10)
    assert f["spread"].iloc[0] == 0.25
    assert f["imbalance_l1"].iloc[0] == pytest.approx((30 - 10) / 40)
    assert f["microprice"].iloc[0] == pytest.approx((100.0 * 10 + 100.25 * 30) / 40)
    assert f["ofi"].iloc[1] == pytest.approx(10)
    assert f["ofi"].iloc[2] == pytest.approx(10 + 5 + 10)
    assert f["trade_flow_imb"].iloc[4] == pytest.approx((4 - 1) / 5)
    # buyer pays 100.5 vs mid 100.375 -> effective spread = 2 * 0.125 / 100.375 * 1e4 bps
    assert f["effective_spread_bps"].iloc[3] == pytest.approx(2 * 0.125 / 100.375 * 1e4)
    assert np.isnan(f["effective_spread_bps"].iloc[0])


def test_synthetic_events_are_labelled():
    from fdsb.microstructure.ticks import generate_ticks

    e = synthetic_events(generate_ticks(n_days=1, events_per_sec=1, session_hours=0.05, seed=2), depth=3)
    assert e["synthetic"].all() and e["source"].str.startswith("synthetic:").all()
    clean, rep = validate_events(e)
    assert rep.crossed_quotes == 0 and rep.non_monotone_levels == 0 and len(clean) == len(e)
