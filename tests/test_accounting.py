"""Independent ledger and reconciliation with the multi-instrument engine (T4) and T5 strategies.

Books are hand-built or SYNTHETIC; expected ledger values are computed by hand."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fdsb.contracts import get_contract
from fdsb.events import ContractId, Provenance, annotate
from fdsb.execution import InstrumentSpec, MultiExecutionConfig, MultiInstrumentBacktester, MultiStrategy
from fdsb.execution import SingleInstrumentStrategy
from fdsb.india.calendar import NSECalendar
from fdsb.options import strategy as st
from fdsb.options.execution import MultiLegExecutor, ScheduledStrategyRunner
from fdsb.risk.accounting import Ledger, reconcile
from fdsb.tick.strategies import ImbalanceStrategy

PV = 65.0
T0 = pd.Timestamp("2026-12-28 09:20", tz="Asia/Kolkata").value
MS = 1_000_000
SYN = Provenance("fdsb", "acct", "synthetic", "l1_tick", "tests", timestamp_source="generated")
CAL = {"NSE": NSECalendar(holidays=[])}
FUT = ContractId.future("NSE", "NFO", "NIFTY", "2026-12-29")
CE = ContractId.option("NSE", "NFO", "NIFTY", "2026-12-29", 26000, "CE")


def test_average_cost_ledger_by_hand():
    led = Ledger(0.0, {"K": PV}, cash=1000.0)
    led.initial_capital = 1000.0
    led.apply("K", +1, 2, 100.0, 1.0)
    led.apply("K", +1, 1, 103.0, 1.0)            # avg = (2*100 + 103) / 3 = 101
    p = led.positions["K"]
    assert (p.lots, p.avg) == (3, 101.0)
    led.apply("K", -1, 2, 105.0, 1.0)            # realize 2 * (105 - 101) * 65 = 520
    assert p.realized == 520.0 and p.lots == 1 and p.avg == 101.0
    led.apply("K", -1, 3, 99.0, 1.0)             # close 1 at -2*65 = -130, flip to -2 @ 99
    assert p.realized == 390.0 and (p.lots, p.avg) == (-2, 99.0)
    led.apply("K", +1, 2, 97.0, 1.0)             # realize 2 * (99 - 97) * 65 = 260 -> flat
    assert p.realized == 650.0 and p.lots == 0 and p.fees == 5.0
    cash = 1000 - (2 * 100 + 103 - 2 * 105 - 3 * 99 + 2 * 97) * PV - 5
    assert led.cash == pytest.approx(cash)
    t = led.totals()
    assert t["flat"] and t["equity"] == pytest.approx(1000 + 650 - 5)


def quotes(key, bid, ask, times, size=10.0, offset=0, depth=2, tick=0.05):
    rows = []
    for t in times:
        r = {"ts_event": T0 + t * MS + offset, "ts_recv": T0 + t * MS + offset, "sequence": t, "instrument": key,
             "event_type": "QUOTE", "trade_px": np.nan, "trade_sz": np.nan, "aggressor": 0}
        for k in range(depth):
            b, a = (bid(t) if callable(bid) else bid), (ask(t) if callable(ask) else ask)
            r[f"bid_px_{k:02d}"], r[f"ask_px_{k:02d}"] = round(b - k * tick, 2), round(a + k * tick, 2)
            r[f"bid_sz_{k:02d}"] = r[f"ask_sz_{k:02d}"] = size
        rows.append(r)
    return rows


class Script(MultiStrategy):
    def __init__(self, plan):
        self.plan, self.n = plan, {}

    def on_event(self, ctx, instrument):
        n = self.n[instrument] = self.n.get(instrument, -1) + 1
        for key, k, fn in self.plan:
            if key == instrument and k == n:
                fn(ctx)


def run(rows, plan, specs, capital=1_000_000.0):
    ev = annotate(pd.DataFrame(rows).sort_values("ts_event", kind="stable").reset_index(drop=True), SYN,
                  {r["instrument"]: ContractId.from_key(r["instrument"]) for r in rows})
    return MultiInstrumentBacktester(ev, Script(plan), specs, MultiExecutionConfig(order_latency_ns=MS, calendars=CAL),
                                     capital).run()


def test_reconciles_futures_and_options_with_partial_fills_and_flips():
    rows = (quotes(FUT.key, lambda t: 26000 + t, lambda t: 26000.5 + t, range(0, 60, 5), size=3.0)
            + quotes(CE.key, lambda t: 120 + t / 10, lambda t: 121 + t / 10, range(0, 60, 5), offset=1))
    specs = [InstrumentSpec(FUT.key, 0.05, 65, 1.0, "INR", fee_per_lot=20.0),
             InstrumentSpec(CE.key, 0.05, 75, 1.0, "INR", fee_per_lot=7.5)]
    plan = [(FUT.key, 0, lambda c: c.submit_market(FUT.key, +1, 5)),        # 3 + 2 lots over two levels
            (FUT.key, 3, lambda c: c.submit_market(FUT.key, -1, 8)),        # flip to short
            (CE.key, 1, lambda c: c.submit_market(CE.key, +1, 2)),
            (CE.key, 4, lambda c: c.submit_market(CE.key, -1, 1))]
    res = run(rows, plan, specs)
    rec = reconcile(res, specs, 1_000_000.0)
    assert rec.passed, rec.checks[~rec.checks["passed"]]
    t = rec.ledger.table(dict(zip(res.positions["instrument"], res.positions["last_mid"]))).set_index("instrument")
    assert t.loc[FUT.key, "lots"] == -1 and t.loc[CE.key, "lots"] == 1          # sell 8 met only 6 lots of depth
    assert t.loc[CE.key, "point_value"] == 75 and t.loc[FUT.key, "realized"] != 0
    assert "final equity" in set(rec.checks["check"])


def test_reconciles_flat_portfolio_round_trips_and_flags_missing_marks():
    rows = quotes(FUT.key, lambda t: 26000 + t, lambda t: 26000.5 + t, range(0, 40, 5))
    specs = [InstrumentSpec(FUT.key, 0.05, 65, 1.0, "INR", fee_per_lot=20.0)]
    plan = [(FUT.key, 0, lambda c: c.submit_market(FUT.key, +1, 2)),
            (FUT.key, 2, lambda c: c.submit_market(FUT.key, -1, 2)),
            (FUT.key, 4, lambda c: c.submit_market(FUT.key, -1, 1)),
            (FUT.key, 6, lambda c: c.submit_market(FUT.key, +1, 1))]
    res = run(rows, plan, specs)
    rec = reconcile(res, specs, 1_000_000.0)
    assert rec.passed and "round-trip P&L (flat) = realized - fees" in set(rec.checks["check"])
    open_res = run(rows, plan[:1], specs)
    broken = open_res.positions.assign(last_mid=np.nan)
    open_res.positions = broken
    rec = reconcile(open_res, specs, 1_000_000.0)
    bad = rec.checks.set_index("check").loc["final equity"]
    assert not rec.passed and "no mark" in bad["note"]


def test_reconciles_a_long_multi_trade_synthetic_run():
    sys.path.insert(0, str(Path(__file__).parent))
    import test_golden_tick_engine as g
    ev = g._events()
    key = ContractId.future("CME", "GLBX", "ES", "2026-03-20").key
    spec = InstrumentSpec.from_contract_spec(key, get_contract("ES=F"))
    res = MultiInstrumentBacktester(annotate(ev, SYN, ContractId.from_key(key)),
                                    SingleInstrumentStrategy(ImbalanceStrategy(mode="taker"), key), [spec],
                                    MultiExecutionConfig(quality="off", unknown_aggressor="both_sides"), 50_000).run()
    assert len(res.fills) > 100
    rec = reconcile(res, [spec], 50_000)
    assert rec.passed, rec.checks[~rec.checks["passed"]]


def test_t5_strategy_cash_flow_equals_the_ledger():
    s = st.bull_call_spread("NIFTY", "2026-12-29", 26000, 26100, lots=2, lot_size=65)
    rows = []
    for i, (lg, bid, ask) in enumerate(zip(s.legs, (120.0, 70.0), (121.0, 71.0))):
        rows += quotes(lg.key, bid, ask, range(0, 40, 10), offset=i)
    specs = [InstrumentSpec(lg.key, 0.05, 65, 1.0, "INR", fee_per_lot=20.0) for lg in s.legs]
    ex = MultiLegExecutor(specs, "simultaneous")
    ev = annotate(pd.DataFrame(rows).sort_values("ts_event", kind="stable").reset_index(drop=True), SYN,
                  {lg.key: lg.contract for lg in s.legs})
    res = MultiInstrumentBacktester(ev, ScheduledStrategyRunner(ex, [(T0, "open", s)]), specs,
                                    MultiExecutionConfig(order_latency_ns=MS, calendars=CAL), 1e6).run()
    ex.finalize()
    led = Ledger.from_fills(res.fills, specs, 1e6)
    assert ex.orders[0].cash_flow() == pytest.approx(led.cash - 1e6, rel=1e-12)
    assert reconcile(res, specs, 1e6).passed
