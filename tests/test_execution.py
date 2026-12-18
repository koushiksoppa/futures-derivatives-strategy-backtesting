"""Multi-instrument execution engine (fdsb.execution).

Inputs are SYNTHETIC: generator events for the TickBacktester-equivalence
checks, and hand-built books for the rules. The last test uses NSE's official
F&O sample (genuine records, skipped unless fetched) through book
reconstruction into execution.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fdsb.contracts import get_contract
from fdsb.events import ContractId, LabelError, Provenance, annotate
from fdsb.events.quality import DataQualityError, QualityThresholds
from fdsb.events.replay import frame_source
from fdsb.execution import (
    ExecutionInputError, InstrumentSpec, MultiExecutionConfig, MultiInstrumentBacktester, MultiStrategy,
    SingleInstrumentStrategy,
)
from fdsb.india.calendar import NSECalendar
from fdsb.tick import ExecutionConfig, TickBacktester
from fdsb.tick.strategies import ImbalanceStrategy
from fdsb.tick.validation import flag_stale_quotes
from fdsb.trading.costs import ZerodhaFuturesCharges

ES = ContractId.future("CME", "GLBX", "ES", "2026-03-20")
NQ = ContractId.future("CME", "GLBX", "NQ", "2026-03-20")
NFUT = ContractId.future("NSE", "NFO", "NIFTY", "2026-12-29")
NCE = ContractId.option("NSE", "NFO", "NIFTY", "2026-12-29", 26000, "CE")
NPE = ContractId.option("NSE", "NFO", "NIFTY", "2026-12-29", 26000, "PE")
SYN = Provenance("fdsb", "unit", "synthetic", "l1_tick", "tests", timestamp_source="generated")
T0 = pd.Timestamp("2026-12-28 09:20", tz="Asia/Kolkata").value
MS = 1_000_000
NSE_CAL = {"NSE": NSECalendar(holidays=[])}


# ===================================================================== equivalence with TickBacktester
def golden_events():
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    import test_golden_tick_engine as g
    return g


@pytest.mark.parametrize("name, mode, kw", [
    ("taker", "taker", {}),
    ("maker", "maker", {}),
    ("latency_slippage_thin", "taker", dict(md_latency_ns=50_000, decision_latency_ns=20_000,
                                            slippage_ticks=1.0, liquidity_scale=0.2)),
    ("halt_and_clear", "maker", {}),
    ("stale", "taker", {}),
])
def test_single_contract_matches_tickbacktester_exactly(name, mode, kw):
    g = golden_events()
    ev = g._events()
    if name == "halt_and_clear":
        ev = g._with_halt_and_clear(ev)
    if name == "stale":
        ts = ev["ts_event"].to_numpy(np.int64)
        gap = (ts >= np.quantile(ts, 0.2)) & (ts < np.quantile(ts, 0.3)) & (ev["event_type"] == "QUOTE").to_numpy()
        ev = flag_stale_quotes(ev[~gap].reset_index(drop=True), max_quote_age_s=0.5, clock="ts_event")[0]
    a = TickBacktester(ev, ImbalanceStrategy(mode=mode), "ES=F", ExecutionConfig(**kw), initial_capital=50_000).run()
    spec = InstrumentSpec.from_contract_spec(ES.key, get_contract("ES=F"))
    b = MultiInstrumentBacktester(annotate(ev, SYN, ES), SingleInstrumentStrategy(ImbalanceStrategy(mode=mode), ES.key),
                                  [spec], MultiExecutionConfig(unknown_aggressor="both_sides", quality="off", **kw),
                                  50_000).run()
    cols = ["order_id", "side", "qty", "price", "fee", "liquidity", "ts_event", "ts_arrival", "ts_exec"]
    assert len(a.fills) > 0
    pd.testing.assert_frame_equal(a.fills[cols].reset_index(drop=True), b.fills[cols].reset_index(drop=True))
    assert a.stats["net_pnl"] == b.stats["net_pnl"] and a.stats["fees"] == b.stats["fees"]
    assert list(a.orders["status"]) == list(b.orders["status"])


# ===================================================================== hand-built books
def quote(t, c, bid, ask, bsz=10, asz=10, depth=2, tick=0.05, **extra):
    r = {"ts_event": T0 + t * MS, "ts_recv": T0 + t * MS, "sequence": t, "instrument": c.key, "event_type": "QUOTE",
         "trade_px": np.nan, "trade_sz": np.nan, "aggressor": 0, **extra}
    for k in range(depth):
        r[f"bid_px_{k:02d}"] = np.nan if bid is None else round(bid - k * tick, 10)
        r[f"ask_px_{k:02d}"] = np.nan if ask is None else round(ask + k * tick, 10)
        r[f"bid_sz_{k:02d}"] = np.nan if bid is None else float(bsz)
        r[f"ask_sz_{k:02d}"] = np.nan if ask is None else float(asz)
    return r


def trade(t, c, px, sz, aggr=0):
    return {"ts_event": T0 + t * MS, "ts_recv": T0 + t * MS, "sequence": t, "instrument": c.key, "event_type": "TRADE",
            "trade_px": float(px), "trade_sz": float(sz), "aggressor": aggr}


def frame(rows, prov=SYN):
    df = pd.DataFrame(rows).sort_values("ts_event", kind="stable").reset_index(drop=True)
    cs = {k: ContractId.from_key(k) for k in df["instrument"].unique()}
    return annotate(df, prov, cs)


class Script(MultiStrategy):
    """Submits scripted orders on the n-th event of a given contract (0-based per contract)."""

    def __init__(self, plan):
        self.plan, self.seen, self.ids, self.fills = plan, {}, {}, []

    def on_event(self, ctx, instrument):
        n = self.seen[instrument] = self.seen.get(instrument, -1) + 1
        for name, (key, k, action) in self.plan.items():
            if key == instrument and k == n:
                self.ids[name] = action(ctx, self.ids)

    def on_fill(self, ctx, fill):
        self.fills.append(fill)


def specs(*cs, **kw):
    out = []
    for c in cs:
        lot = {"NIFTY": 65}.get(c.underlying, 1)
        out.append(InstrumentSpec(c.key, 0.05, lot, 1.0, "INR", fee_per_lot=kw.get("fee", 0.0),
                                  max_position_lots=kw.get("max_pos")))
    return out


def run(rows, plan, cs=(NFUT, NCE, NPE), cfg=None, **kw):
    s = Script(plan)
    cfg = cfg or MultiExecutionConfig(order_latency_ns=MS, calendars=NSE_CAL)
    res = MultiInstrumentBacktester(frame(rows), s, specs(*cs, **kw), cfg, 1_000_000.0).run()
    return res, s


BOOKS = [quote(0, NFUT, 26010.0, 26010.5), quote(1, NCE, 120.0, 120.5), quote(2, NPE, 95.0, 95.5),
         quote(10, NFUT, 26011.0, 26011.5), quote(11, NCE, 121.0, 121.5), quote(12, NPE, 94.0, 94.5),
         quote(20, NFUT, 26012.0, 26012.5), quote(21, NCE, 122.0, 122.5), quote(22, NPE, 93.0, 93.5)]


def test_futures_and_options_trade_on_their_own_books_with_their_own_lot_sizes():
    plan = {"f": (NFUT.key, 0, lambda c, ids: c.submit_market(NFUT.key, +1, 2)),
            "ce": (NCE.key, 0, lambda c, ids: c.submit_market(NCE.key, +1, 3)),
            "pe": (NPE.key, 0, lambda c, ids: c.submit_market(NPE.key, -1, 1))}
    res, _ = run(BOOKS, plan)
    f = res.fills.set_index("instrument")
    # 1 ms latency: each order meets the book it was decided on, before that contract's next quote
    assert f.loc[NFUT.key, "price"] == 26010.5 and f.loc[NCE.key, "price"] == 120.5 and f.loc[NPE.key, "price"] == 95.0
    pos = res.positions.set_index("instrument")["position_lots"]
    assert (pos[NFUT.key], pos[NCE.key], pos[NPE.key]) == (2, 3, -1)
    cash_flow = -(2 * 26010.5 * 65 + 3 * 120.5 * 65 - 1 * 95.0 * 65)
    eq_marks = 2 * 26012.25 * 65 + 3 * 122.25 * 65 - 93.25 * 65
    assert res.equity.iloc[-1] == pytest.approx(1_000_000 + cash_flow + eq_marks)
    assert res.fills["ts_exec"].is_monotonic_increasing


def test_orders_never_execute_against_another_instruments_book():
    # NFUT ask 26010.5; NCE ask 120.5 - a buy limit at 121 on NFUT must not touch the option's book
    plan = {"x": (NFUT.key, 0, lambda c, ids: c.submit_limit(NFUT.key, +1, 1, 121.0)),
            "y": (NCE.key, 0, lambda c, ids: c.submit_limit(NCE.key, -1, 1, 26000.0))}
    res, _ = run(BOOKS, plan)
    assert res.fills.empty
    o = res.orders.set_index("instrument")
    assert set(o["status"]) == {"EXPIRED"}                                     # rested on their own books
    plan = {"z": (NFUT.key, 0, lambda c, ids: c.submit_market("NSE:NFO:NIFTY:OPT:2026-12-29:99999:CE", +1, 1))}
    res, _ = run(BOOKS, plan)
    assert res.orders["reject_reason"].tolist() == ["UNKNOWN_INSTRUMENT"]


def test_chronological_replay_from_separate_sources_equals_merged_frame():
    plan = {"a": (NCE.key, 0, lambda c, ids: c.submit_limit(NCE.key, +1, 2, 121.0)),
            "b": (NPE.key, 1, lambda c, ids: c.submit_market(NPE.key, +1, 1))}
    merged, _ = run(BOOKS, plan)
    lab = frame(BOOKS)
    srcs = {k: frame_source(g, 2) for k, g in lab.groupby("contract_key")}
    s = Script(plan)
    streamed = MultiInstrumentBacktester(srcs, s, specs(NFUT, NCE, NPE),
                                         MultiExecutionConfig(order_latency_ns=MS, quality="off"), 1_000_000.0).run()
    cols = ["instrument", "side", "qty", "price", "ts_exec"]
    pd.testing.assert_frame_equal(merged.fills[cols], streamed.fills[cols])
    with pytest.raises(ExecutionInputError, match="quality"):
        MultiInstrumentBacktester(srcs, s, specs(NFUT, NCE, NPE))           # streaming needs quality='off'


def test_partial_fills_liquidity_and_slippage_use_the_contract_tick():
    rows = [quote(0, NCE, 120.0, 120.5, asz=2, depth=2), quote(5, NCE, 120.0, 120.5, asz=2)]
    plan = {"m": (NCE.key, 0, lambda c, ids: c.submit_market(NCE.key, +1, 10))}
    res, _ = run(rows, plan, cs=(NCE,))
    assert list(res.fills["price"]) == [120.5, 120.55] and res.orders["status"].iloc[0] == "PARTIAL_CANCELLED"
    cfg = MultiExecutionConfig(order_latency_ns=MS, slippage_ticks=2, calendars=NSE_CAL)
    res, _ = run(rows, {"m": (NCE.key, 0, lambda c, ids: c.submit_market(NCE.key, +1, 1))}, cs=(NCE,), cfg=cfg)
    assert res.fills["price"].iloc[0] == pytest.approx(120.6)                  # 2 ticks of 0.05
    one_sided = [quote(0, NCE, 120.0, 120.5), {**quote(5, NCE, 120.0, None), "sequence": 5}]
    plan = {"m": (NCE.key, 0, lambda c, ids: c.submit_market(NCE.key, +1, 1))}
    cfg = MultiExecutionConfig(order_latency_ns=6 * MS, quality="off")
    res, _ = run(one_sided + [quote(20, NCE, 120.0, None)], plan, cs=(NCE,), cfg=cfg)
    assert res.orders["status"].iloc[0] == "CANCELLED" and res.orders["reject_reason"].iloc[0] == "NO_LIQUIDITY"


def test_latency_limit_resting_cancel_and_ioc():
    rows = [quote(0, NCE, 120.0, 120.5), quote(10, NCE, 120.6, 121.0), quote(20, NCE, 119.5, 120.0),
            quote(30, NCE, 119.0, 119.5)]
    # limit 120.0 rests (ask 120.5 at arrival), fills when the book crosses at t=20
    plan = {"l": (NCE.key, 0, lambda c, ids: c.submit_limit(NCE.key, +1, 1, 120.0))}
    res, _ = run(rows, plan, cs=(NCE,))
    assert res.fills["liquidity"].tolist() == ["MAKER"] and res.fills["ts_exec"].iloc[0] == T0 + 20 * MS
    # latency: an order decided at t=0 with 15 ms latency meets the t=10 book (ask 121.0)
    cfg = MultiExecutionConfig(order_latency_ns=15 * MS, calendars=NSE_CAL)
    res, _ = run(rows, {"m": (NCE.key, 0, lambda c, ids: c.submit_market(NCE.key, +1, 1))}, cs=(NCE,), cfg=cfg)
    assert res.fills["price"].iloc[0] == 121.0 and res.fills["ts_exec"].iloc[0] == T0 + 15 * MS
    # cancel before the cross; a late cancel after the fill is reported
    plan = {"l": (NCE.key, 0, lambda c, ids: c.submit_limit(NCE.key, +1, 1, 120.0)),
            "c": (NCE.key, 1, lambda c, ids: c.cancel(ids["l"]))}
    res, _ = run(rows, plan, cs=(NCE,))
    assert res.fills.empty and res.orders["status"].tolist() == ["CANCELLED"]
    plan = {"m": (NCE.key, 0, lambda c, ids: c.submit_market(NCE.key, +1, 1)),
            "c": (NCE.key, 1, lambda c, ids: c.cancel(ids["m"])),
            "u": (NCE.key, 1, lambda c, ids: c.cancel(987654))}
    res, s = run(rows, plan, cs=(NCE,))
    assert res.orders["status"].tolist() == ["FILLED"]
    # IOC: the unfilled remainder never rests
    plan = {"i": (NCE.key, 0, lambda c, ids: c.submit_limit(NCE.key, +1, 15, 120.5, tif="IOC"))}
    res, _ = run(rows, plan, cs=(NCE,))
    o = res.orders.iloc[0]
    assert (o["status"], o["filled"], o["tif"]) == ("PARTIAL_CANCELLED", 10.0, "IOC") and len(res.fills) == 1


def test_stale_halted_and_invalid_orders_are_rejected():
    rows = [quote(0, NCE, 120.0, 120.5), quote(5, NCE, 120.0, 120.5, stale=True), quote(30, NCE, 120.0, 120.5)]
    cfg = MultiExecutionConfig(order_latency_ns=6 * MS, quality="off")          # arrives after the stale update
    res, _ = run(rows, {"m": (NCE.key, 0, lambda c, ids: c.submit_market(NCE.key, +1, 1))}, cs=(NCE,), cfg=cfg)
    assert res.orders["reject_reason"].tolist() == ["STALE_BOOK"]
    cfg = MultiExecutionConfig(order_latency_ns=MS, quality="off")
    halt = [quote(0, NCE, 120.0, 120.5), {**trade(1, NCE, 120.5, 1), "event_type": "STATUS", "is_trading": 0.0},
            quote(30, NCE, 120.0, 120.5)]
    res, _ = run(halt, {"m": (NCE.key, 0, lambda c, ids: c.submit_market(NCE.key, +1, 1))}, cs=(NCE,), cfg=cfg)
    assert res.orders["reject_reason"].tolist() == ["NOT_TRADING"]
    plan = {"tick": (NCE.key, 0, lambda c, ids: c.submit_limit(NCE.key, +1, 1, 120.03)),
            "lots": (NCE.key, 0, lambda c, ids: c.submit_market(NCE.key, +1, 1.5)),
            "tif": (NCE.key, 0, lambda c, ids: c.submit_limit(NCE.key, +1, 1, 120.0, tif="FOK")),
            "lim": (NCE.key, 0, lambda c, ids: c.submit_market(NCE.key, +1, 5))}
    res, _ = run(BOOKS, plan, max_pos=3)
    assert sorted(res.orders["reject_reason"].dropna()) == sorted(
        ["OFF_TICK_OR_INVALID_PRICE", "NON_INTEGER_LOTS", "INVALID_TIF", "POSITION_LIMIT"])
    assert res.stats["rejections"]["POSITION_LIMIT"] == 1


def test_unknown_aggressor_and_experimental_stops():
    rows = [quote(0, NCE, 120.0, 120.5), trade(10, NCE, 119.5, 5, aggr=0), quote(20, NCE, 120.0, 120.5)]
    plan = {"l": (NCE.key, 0, lambda c, ids: c.submit_limit(NCE.key, +1, 1, 120.0))}
    res, _ = run(rows, plan, cs=(NCE,))                                        # default: ignore unknown aggressor
    assert res.fills.empty
    cfg = MultiExecutionConfig(order_latency_ns=MS, unknown_aggressor="both_sides", calendars=NSE_CAL)
    res, _ = run(rows, plan, cs=(NCE,), cfg=cfg)
    assert len(res.fills) == 1 and res.assumptions["unknown_aggressor"] == "both_sides"
    stop_plan = {"s": (NCE.key, 0, lambda c, ids: c.submit_stop(NCE.key, -1, 1, 119.5))}
    res, _ = run(rows, stop_plan, cs=(NCE,))
    assert res.orders["reject_reason"].tolist() == ["STOP_ORDERS_DISABLED"]
    cfg = MultiExecutionConfig(order_latency_ns=MS, experimental_stop_orders=True, calendars=NSE_CAL)
    res, _ = run(rows, stop_plan, cs=(NCE,), cfg=cfg)
    o = res.orders.iloc[0]
    assert o["experimental"] and o["status"] == "FILLED" and res.fills["price"].iloc[0] == 120.0
    assert "EXPERIMENTAL" in res.assumptions["stop_orders"]


def test_costs_lot_sizes_and_custom_fee_models():
    plan = {"f": (NFUT.key, 0, lambda c, ids: c.submit_market(NFUT.key, +1, 1)),
            "x": (NFUT.key, 1, lambda c, ids: c.submit_market(NFUT.key, -1, 1))}
    z = ZerodhaFuturesCharges()
    spec = InstrumentSpec(NFUT.key, 0.05, 65, 1.0, "INR", fee=z, source="fixture lot size")
    res = MultiInstrumentBacktester(frame(BOOKS), Script(plan), [spec],
                                    MultiExecutionConfig(order_latency_ns=MS, calendars=NSE_CAL), 1e6).run()
    buy, sell = res.fills["price"].tolist()
    assert (buy, sell) == (26010.5, 26011.0)                                # ask at t=0, bid at t=10
    expected = [z.order_cost(+1, buy * 65)["total"], z.order_cost(-1, sell * 65)["total"]]
    assert res.fills["fee"].tolist() == pytest.approx(expected, rel=1e-12)
    rt = res.round_trips.iloc[0]
    assert rt["instrument"] == NFUT.key and rt["pnl"] == pytest.approx((sell - buy) * 65 - sum(expected))
    assert "custom fee model" in res.assumptions["costs"][NFUT.key]


def test_input_refusals():
    with pytest.raises(ValueError, match="one portfolio currency"):
        MultiInstrumentBacktester(frame(BOOKS), Script({}), [InstrumentSpec(NFUT.key, 0.05, currency="INR"),
                                                             InstrumentSpec(ES.key, 0.25, currency="USD")])
    with pytest.raises(ExecutionInputError, match="order"):
        MultiInstrumentBacktester(frame(BOOKS).iloc[::-1], Script({}), specs(NFUT, NCE, NPE))
    snap = Provenance("kite", "ws", "fixture", "depth_snapshot", "tests")
    with pytest.raises(ExecutionInputError, match="depth_snapshot"):
        MultiInstrumentBacktester(frame(BOOKS, snap), Script({}), specs(NFUT, NCE, NPE))
    res = MultiInstrumentBacktester(frame(BOOKS, snap), Script({}), specs(NFUT, NCE, NPE),
                                    MultiExecutionConfig(allow_depth_snapshot=True, calendars=NSE_CAL)).run()
    assert res.data["snapshot_based"] and res.data["granularity"] == ["depth_snapshot"]
    order_level = Provenance("nse", "x", "fixture", "order_level", "tests")
    with pytest.raises(ExecutionInputError, match="rebuild books"):
        MultiInstrumentBacktester(frame(BOOKS, order_level), Script({}), specs(NFUT, NCE, NPE))
    mixed = pd.concat([frame(BOOKS[:3]), frame(BOOKS[3:], Provenance("t", "u", "fixture", "l1_tick", "t"))],
                      ignore_index=True)
    with pytest.raises(LabelError, match="mix data classes"):
        MultiInstrumentBacktester(mixed, Script({}), specs(NFUT, NCE, NPE))
    candles = pd.DataFrame({"ts_event": [1], "instrument": [NFUT.key], "open": [1.0], "high": [1.0],
                            "low": [1.0], "close": [1.0]})
    with pytest.raises(LabelError):
        MultiInstrumentBacktester(candles, Script({}), specs(NFUT))


def test_quality_gate_runs_by_default_and_is_attached():
    crossed = BOOKS + [quote(30, NCE, 125.0, 124.0)]
    with pytest.raises(DataQualityError, match="invalid book"):
        MultiInstrumentBacktester(frame(crossed), Script({}), specs(NFUT, NCE, NPE),
                                  MultiExecutionConfig(calendars=NSE_CAL))
    with pytest.raises(DataQualityError, match="holiday"):                   # default NSE calendar: no holidays
        MultiInstrumentBacktester(frame(BOOKS), Script({}), specs(NFUT, NCE, NPE))
    res = MultiInstrumentBacktester(frame(crossed), Script({}), specs(NFUT, NCE, NPE),
                                    MultiExecutionConfig(quality="report", calendars=NSE_CAL)).run()
    assert res.quality.failures(QualityThresholds()) and res.quality.per_contract.loc[NCE.key, "crossed_quotes"] == 1


def test_nse_reconstructed_books_need_an_explicit_modify_reading():
    from fdsb.india.nse_book import reconstruct_book
    o = pd.DataFrame([{"ts_event": T0, "instrument": NCE.key, "event_type": "MBO", "order_id": 1, "side": "S",
                       "action": "A", "price": 120.5, "size": 5.0, "spread_type": "*", "is_market": False,
                       "is_stop": False},
                      {"ts_event": T0 + MS, "instrument": NCE.key, "event_type": "MBO", "order_id": 2, "side": "B",
                       "action": "A", "price": 120.0, "size": 5.0, "spread_type": "*", "is_market": False,
                       "is_stop": False}]).assign(ts_recv=lambda d: d["ts_event"], sequence=[0, 1])
    o = annotate(o, Provenance("nse", "fao_hist_order_trade", "fixture", "order_level", "tests"), NCE)
    t = o.iloc[0:0]
    book, _, prov = reconstruct_book(o, t, "remaining")
    assert prov.extra["modify_quantity"] == "remaining"
    cfg = MultiExecutionConfig(quality="off")
    with pytest.raises(ExecutionInputError, match="modify_quantity"):
        MultiInstrumentBacktester(book, Script({}), specs(NCE), cfg)
    bad = Provenance(**{**prov.to_dict(), "extra": {}})
    with pytest.raises(ExecutionInputError, match="modify_quantity"):
        MultiInstrumentBacktester(book, Script({}), specs(NCE), cfg, provenance=bad)
    res = MultiInstrumentBacktester(book, Script({}), specs(NCE), cfg, provenance=prov).run()
    assert res.data["provenance"] and "fao_book_reconstructed" in res.data["provenance"][0]


def test_results_are_deterministic_and_random_streams_are_isolated():
    g = golden_events()
    ev = g._events()
    # the same synthetic book on two contracts, staggered by 1 ns
    a = annotate(ev, SYN, ES)
    b = annotate(ev.assign(ts_event=ev["ts_event"] + 1, ts_recv=ev["ts_recv"] + 1), SYN, NQ)
    both = pd.concat([a, b]).sort_values(["ts_event"], kind="stable").reset_index(drop=True)
    cfg = MultiExecutionConfig(touch_fill_prob=0.5, passive_fill_prob=0.7, seed=3, quality="off",
                               unknown_aggressor="both_sides")
    es_spec = InstrumentSpec.from_contract_spec(ES.key, get_contract("ES=F"))
    nq_spec = InstrumentSpec.from_contract_spec(NQ.key, get_contract("ES=F"))

    def go(events, sp):
        strat = SingleInstrumentStrategy(ImbalanceStrategy(mode="maker"), ES.key)
        return MultiInstrumentBacktester(events, strat, sp, cfg, 50_000).run()

    r1, r2 = go(both, [es_spec, nq_spec]), go(both, [es_spec, nq_spec])
    pd.testing.assert_frame_equal(r1.fills, r2.fills)
    only_es = go(a, [es_spec])
    cols = ["order_id", "price", "qty", "ts_exec"]
    pd.testing.assert_frame_equal(r1.fills[cols], only_es.fills[cols])      # another contract changes nothing
    assert len(r1.fills) > 0 and set(r1.fills["instrument"]) == {ES.key}


SAMPLE = Path(__file__).parent / "fixtures" / "nse" / "FAO"


@pytest.mark.skipif(not (SAMPLE / "FAO_Orders_DDMMYYYY_XX.txt").exists(), reason="NSE sample not fetched")
def test_genuine_nse_sample_through_reconstruction_into_execution(tmp_path):
    from fdsb.events.raw import RawStore
    from fdsb.india.nse_book import reconstruct_book
    from fdsb.india.nse_hist import ingest_nse_file
    kw = dict(data_class="fixture", trade_date="2024-04-10", variant="full", raw_store=RawStore(tmp_path))
    o = ingest_nse_file(SAMPLE / "FAO_Orders_DDMMYYYY_XX.txt", file_kind="orders", **kw)[0]
    t = ingest_nse_file(SAMPLE / "FAO_Trades_DDMMYYYY_XX.txt", file_kind="trades", **kw)[0]
    book, _, prov = reconstruct_book(o.events, t.events, "remaining", window="common",
                                     orders_provenance=o.provenance, trades_provenance=t.provenance)
    busiest = book[book["event_type"] == "QUOTE"]["contract_key"].value_counts().index[:3]
    # lot sizes are not in the sample (no contract master): 1 lot = 1 unit, recorded as such
    sp = [InstrumentSpec(k, 0.05, 1.0, 1.0, "INR", source="placeholder: sample has no contract master")
          for k in busiest]
    plan = {f"b{i}": (k, 5, (lambda kk: lambda c, ids: c.submit_market(kk, +1, 1))(k)) for i, k in enumerate(busiest)}
    # the sample is time-shifted (out of session), so the gate is explicitly reduced to a report
    res = MultiInstrumentBacktester(book, Script(plan), sp, MultiExecutionConfig(quality="report"),
                                    provenance=prov).run()
    assert res.quality.failures() and set(res.data["data_class"]) == {"fixture"}
    assert set(res.fills["instrument"]) <= set(busiest)
    for f in res.fills.itertuples():                                     # every fill is at a reconstructed ask
        q = book[(book["contract_key"] == f.instrument) & (book["event_type"] == "QUOTE")
                 & (book["ts_event"] < f.ts_exec)].iloc[-1]
        assert f.price in {q[f"ask_px_{k:02d}"] for k in range(5)}
