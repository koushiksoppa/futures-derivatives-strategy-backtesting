"""Multi-leg options strategies: construction, payoff, Greeks, risk, settlement, costs, execution.

All market inputs are hand-built FIXTURES or SYNTHETIC books; expected values
are computed by hand (payoffs, breakevens) or independently (finite
differences for Greeks).
"""

import math

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from fdsb.events import ContractId, Provenance, annotate                       # noqa: E402
from fdsb.execution import InstrumentSpec, MultiExecutionConfig, MultiInstrumentBacktester   # noqa: E402
from fdsb.india.calendar import NSECalendar                                    # noqa: E402
from fdsb.options import black76                                               # noqa: E402
from fdsb.options import strategy as st                                        # noqa: E402
from fdsb.options.costs import OptionChargeSchedule                            # noqa: E402
from fdsb.options.execution import MultiLegExecutor, ScheduledStrategyRunner   # noqa: E402
from fdsb.options.payoff import (                                              # noqa: E402
    MultiExpiryError, leg_payoffs, payoff_at_expiry, plot_payoff, summarize, theoretical_pnl,
)
from fdsb.options.risk import approximate_margin, exposure, scenario_pnl, strategy_greeks   # noqa: E402
from fdsb.options.settlement import SettlementTerms, settle_at_expiry         # noqa: E402

EXP = "2026-12-29"
INF = math.inf


# ===================================================================== construction
def test_builders_produce_the_documented_legs():
    s = st.iron_condor("NIFTY", EXP, 25800, 25900, 26100, 26200, lots=2, lot_size=65)
    assert [(lg.label, lg.strike, lg.contract.option_type.value, lg.side, lg.lots) for lg in s.legs] == [
        ("long put", 25800, "PE", 1, 2), ("short put", 25900, "PE", -1, 2),
        ("short call", 26100, "CE", -1, 2), ("long call", 26200, "CE", 1, 2)]
    b = st.butterfly("NIFTY", EXP, 25900, 26000, 26100, option_type="PE", side=-1, lots=3)
    assert b.name == "short put butterfly" and [lg.lots for lg in b.legs] == [3, 6, 3]
    assert [lg.side for lg in b.legs] == [-1, 1, -1]
    assert st.butterfly("NIFTY", EXP, 25900, 26000, 26150).notes == "broken-wing (unequal wings)"
    c = st.long_call("BANKNIFTY", EXP, 59000, lots=1, lot_size=30, exchange="NSE", segment="NFO")
    assert c.legs[0].key == "NSE:NFO:BANKNIFTY:OPT:2026-12-29:59000:CE" and c.legs[0].units == 30
    assert len(st.BUILDERS) == 14
    r = st.bull_call_spread("NIFTY", EXP, 26000, 26100).reversed()
    assert [lg.side for lg in r.legs] == [-1, 1] and r.name.startswith("close")
    assert [lg.lots for lg in st.short_strangle("NIFTY", EXP, 25900, 26100).scaled(4).legs] == [4, 4]


@pytest.mark.parametrize("bad", [
    lambda: st.bull_call_spread("NIFTY", EXP, 26100, 26000),
    lambda: st.iron_condor("NIFTY", EXP, 25900, 25800, 26100, 26200),
    lambda: st.long_strangle("NIFTY", EXP, 26100, 26000),
    lambda: st.butterfly("NIFTY", EXP, 26000, 26000, 26100),
    lambda: st.long_call("NIFTY", EXP, 26000, lots=0),
    lambda: st.custom("mixed", st.long_call("NIFTY", EXP, 26000).legs + st.long_call("BANKNIFTY", EXP, 59000).legs),
    lambda: st.custom("dup", st.long_call("NIFTY", EXP, 26000).legs * 2),
    lambda: st.OptionLeg(ContractId.from_key("NSE:NFO:NIFTY:OPT:2026-12-29:26000:CE"), 2, 1),
    lambda: st.long_call("NIFTY", EXP, 26000, colour="red"),
])
def test_invalid_strategies_are_rejected(bad):
    with pytest.raises((ValueError, TypeError)):
        bad()


# ===================================================================== payoff, max P&L, breakevens
def P(**kw):
    return kw


CASES = {
    # name: (builder, args, premiums by label, max_profit, max_loss, breakevens)
    "long call": (st.long_call, (100,), P(call=5), INF, -5, (105,)),
    "short call": (st.short_call, (100,), P(call=5), 5, -INF, (105,)),
    "long put": (st.long_put, (100,), P(put=4), 96, -4, (96,)),
    "short put": (st.short_put, (100,), P(put=4), 4, -96, (96,)),
    "bull call spread": (st.bull_call_spread, (100, 110), {"long call": 6, "short call": 2}, 6, -4, (104,)),
    "bear call spread": (st.bear_call_spread, (100, 110), {"short call": 6, "long call": 2}, 4, -6, (104,)),
    "bull put spread": (st.bull_put_spread, (100, 110), {"long put": 2, "short put": 6}, 4, -6, (106,)),
    "bear put spread": (st.bear_put_spread, (100, 110), {"short put": 2, "long put": 6}, 6, -4, (106,)),
    "long straddle": (st.long_straddle, (100,), P(call=5, put=4), INF, -9, (91, 109)),
    "short straddle": (st.short_straddle, (100,), P(call=5, put=4), 9, -INF, (91, 109)),
    "long strangle": (st.long_strangle, (95, 105), P(put=2, call=3), INF, -5, (90, 110)),
    "short strangle": (st.short_strangle, (95, 105), P(put=2, call=3), 5, -INF, (90, 110)),
    "iron condor": (st.iron_condor, (90, 95, 105, 110),
                    {"long put": 1, "short put": 3, "short call": 3, "long call": 1}, 4, -1, (91, 109)),
    "long call butterfly": (st.butterfly, (90, 100, 110), {"lower": 12, "middle": 5, "upper": 1}, 7, -3, (93, 107)),
}


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("lots, lot_size", [(1, 1), (2, 65)])
def test_payoff_summary_matches_hand_calculation(name, lots, lot_size):
    builder, args, prem, mp, ml, bes = CASES[name]
    s = builder("X", EXP, *args, lots=lots, lot_size=lot_size, premiums=prem)
    q = lots * lot_size
    out = summarize(s)
    assert out.max_profit == (mp * q if math.isfinite(mp) else mp)
    assert out.max_loss == (ml * q if math.isfinite(ml) else ml)
    assert out.breakevens == pytest.approx(bes)                   # breakevens do not scale with size
    assert np.allclose(payoff_at_expiry(s, np.array(out.breakevens)), 0.0, atol=1e-8)
    assert "theoretical" in out.basis


def test_payoff_values_leg_level_and_gross():
    s = st.iron_condor("X", EXP, 90, 95, 105, 110, premiums={"long put": 1, "short put": 3, "short call": 3,
                                                              "long call": 1})
    S = np.array([80, 93, 100, 107, 120])
    assert payoff_at_expiry(s, S).tolist() == [-1, 2, 4, 2, -1]
    legs = leg_payoffs(s, S)
    assert np.allclose(legs.drop(columns=["S", "total"]).sum(axis=1), legs["total"])
    assert legs.attrs["basis"].startswith("theoretical")
    assert payoff_at_expiry(s, S, include_premium=False).tolist() == [-5, -2, 0, -2, -5]
    assert s.net_premium() == -4                                  # credit
    with pytest.raises(ValueError, match="premium missing"):
        payoff_at_expiry(st.long_call("X", EXP, 100), [100])


def test_multiple_expiries_need_a_model_value():
    near = st.short_call("X", "2026-12-29", 100, premiums={"call": 3}).legs[0]
    far = st.long_call("X", "2027-01-26", 100, premiums={"call": 5}).legs[0]
    cal = st.custom("call calendar", (near, far))
    assert not cal.single_expiry
    with pytest.raises(MultiExpiryError):
        summarize(cal)
    T = {near.expiry: 0.0, far.expiry: 28 / 365}
    pnl = theoretical_pnl(cal, [90, 100, 110], T, {near.expiry: 0.2, far.expiry: 0.2})
    expected = [-np.maximum(S - 100, 0) + 3 + black76.price(S, 100, 28 / 365, 0.2) - 5 for S in (90, 100, 110)]
    assert np.allclose(pnl["total"], expected)
    assert pnl.attrs["basis"].startswith("theoretical: Black-76")


def test_theoretical_pnl_converges_to_expiry_payoff_and_plot():
    s = st.long_straddle("X", EXP, 100, premiums={"call": 5, "put": 4})
    S = np.linspace(80, 120, 9)
    assert np.allclose(theoretical_pnl(s, S, 0.0, 0.2)["total"], payoff_at_expiry(s, S))
    assert np.allclose(theoretical_pnl(s, S, 1e-9, 0.2)["total"], payoff_at_expiry(s, S), atol=1e-3)
    fig = plot_payoff(s, S, T=30 / 365, sigma=0.2)
    assert len(fig.axes[0].lines) >= 3


# ===================================================================== Greeks and risk
def _value(s, F, T, sig, r=0.0):
    return float(theoretical_pnl(s, [F], T, sig, r, include_premium=False)["total"].iloc[0])


@pytest.mark.parametrize("name", ["long call", "short put", "iron condor", "short straddle", "long call butterfly"])
def test_combined_greeks_match_finite_differences(name):
    builder, args, prem, *_ = CASES[name]
    s = builder("X", EXP, *[a * 260 for a in args], lots=2, lot_size=65, premiums=prem)
    F, T, sig, r, h = 26000.0, 20 / 365, 0.15, 0.06, 1e-3
    g = strategy_greeks(s, F, T, sig, r).loc["TOTAL"]
    d = (_value(s, F + 1, T, sig, r) - _value(s, F - 1, T, sig, r)) / 2
    gm = (_value(s, F + 1, T, sig, r) - 2 * _value(s, F, T, sig, r) + _value(s, F - 1, T, sig, r))
    vg = (_value(s, F, T, sig + h, r) - _value(s, F, T, sig - h, r)) / (2 * h)
    th = -(_value(s, F, T + h, sig, r) - _value(s, F, T - h, sig, r)) / (2 * h)
    rh = (_value(s, F, T, sig, r + h) - _value(s, F, T, sig, r - h)) / (2 * h)
    assert g["delta"] == pytest.approx(d, rel=1e-4, abs=1e-6)
    assert g["gamma"] == pytest.approx(gm, rel=1e-3, abs=1e-6)
    assert g["vega"] == pytest.approx(vg, rel=1e-4, abs=1e-4)
    assert g["theta_year"] == pytest.approx(th, rel=1e-3, abs=1e-3)
    assert g["rho"] == pytest.approx(rh, rel=1e-4, abs=1e-4)
    assert g["theta_day"] == pytest.approx(g["theta_year"] / 365) and g["vega_point"] == pytest.approx(g["vega"] / 100)


def test_greeks_signs_scaling_expiry_and_parity():
    lc = st.long_call("X", EXP, 26000, lot_size=65)
    sc = st.short_call("X", EXP, 26000, lot_size=65)
    gl, gs = strategy_greeks(lc, 26000, 0.05, 0.15).loc["TOTAL"], strategy_greeks(sc, 26000, 0.05, 0.15).loc["TOTAL"]
    assert np.allclose(gl.to_numpy(), -gs.to_numpy())
    big = strategy_greeks(st.long_call("X", EXP, 26000, lot_size=65, lots=3), 26000, 0.05, 0.15).loc["TOTAL"]
    assert big["delta"] == pytest.approx(3 * gl["delta"]) and big["delta_units"] == pytest.approx(3 * gl["delta_units"])
    expired = strategy_greeks(st.long_straddle("X", EXP, 26000), {pd.Timestamp(EXP).date(): 26100}, 0.0, 0.15)
    assert expired.loc["call", "delta"] == 1 and expired.loc["put", "delta"] == 0 and expired["gamma"].abs().sum() == 0
    # call - put at one strike = forward exposure: delta = exp(-rT) per unit (Black-76)
    syn = st.custom("synthetic long", st.long_call("X", EXP, 26000).legs + st.short_put("X", EXP, 26000).legs)
    g = strategy_greeks(syn, 26000, 0.1, 0.2, 0.05).loc["TOTAL"]
    assert g["delta"] == pytest.approx(math.exp(-0.05 * 0.1)) and abs(g["gamma"]) < 1e-12
    with pytest.raises(ValueError, match="volatility"):
        strategy_greeks(lc, 26000, 0.05, 0.0)


def test_multi_expiry_greeks_scenarios_exposure_and_margin():
    near, far = pd.Timestamp("2026-12-29").date(), pd.Timestamp("2027-01-26").date()
    cal = st.custom("calendar", st.short_call("X", "2026-12-29", 26000, lot_size=65).legs
                    + st.long_call("X", "2027-01-26", 26000, lot_size=65).legs)
    F, T, sig = {near: 26000, far: 26080}, {near: 7 / 365, far: 35 / 365}, {near: 0.14, far: 0.15}
    g = strategy_greeks(cal, F, T, sig)
    assert g.loc["TOTAL", "vega"] > 0 and g.loc["TOTAL", "theta_year"] > 0          # long vega, earns decay
    grid = scenario_pnl(cal, F, T, sig, relative_to="current")
    assert grid.loc[0.0, 0.0] == pytest.approx(0.0, abs=1e-6) and grid.shape == (5, 3)
    # every cell equals an independent Black-76 revaluation (moved prices / vols, 3 days later)
    fwd = scenario_pnl(cal, F, T, sig, price_moves=(-0.04, 0.03), vol_moves=(-0.02, 0.05), days_forward=3,
                       relative_to="current")
    for dp in (-0.04, 0.03):
        for dv in (-0.02, 0.05):
            new = sum(lg.units * black76.price(F[lg.expiry] * (1 + dp), lg.strike, T[lg.expiry] - 3 / 365,
                                               sig[lg.expiry] + dv) for lg in cal.legs)
            now = sum(lg.units * black76.price(F[lg.expiry], lg.strike, T[lg.expiry], sig[lg.expiry])
                      for lg in cal.legs)
            assert fwd.loc[dp, dv] == pytest.approx(new - now, rel=1e-12)
    ic = st.iron_condor("X", EXP, 25800, 25900, 26100, 26200, lot_size=65,
                        premiums={"long put": 20, "short put": 45, "short call": 45, "long call": 20})
    e = exposure(ic, 26000, 10 / 365, 0.15)
    assert e["short_option_notional"] == pytest.approx(2 * 65 * 26000) and e["basis"].startswith("theoretical")
    m1 = approximate_margin(ic, 26000, 10 / 365, 0.15, price_scan=0.03, vol_scan=0.03)
    m2 = approximate_margin(ic, 26000, 10 / 365, 0.15, price_scan=0.08, vol_scan=0.03, short_option_pct=0.02)
    assert m1["label"].startswith("APPROXIMATION") and 0 < m1["margin"] <= m2["margin"]
    assert m1["scan_risk"] <= 100 * 65 + 1e-6                                       # bounded by the wing width
    entry = scenario_pnl(ic, 26000, 10 / 365, 0.15, price_moves=(0.0,), vol_moves=(0.0,))
    assert entry.iloc[0, 0] == pytest.approx(float(theoretical_pnl(ic, [26000], 10 / 365, 0.15)["total"].iloc[0]))
    with pytest.raises(ValueError):
        approximate_margin(ic, 26000, 10 / 365, 0.15, price_scan=0, vol_scan=0.03)


# ===================================================================== settlement
def terms(key, settlement="cash", style="european"):
    return SettlementTerms(key, style, settlement, "exchange final settlement price (fixture)", "test fixture")


def test_cash_settlement_of_index_options():
    ce = "NSE:NFO:NIFTY:OPT:2026-12-29:26000:CE"
    pe = "NSE:NFO:NIFTY:OPT:2026-12-29:26000:PE"
    later = "NSE:NFO:NIFTY:OPT:2027-01-26:26000:CE"
    pos = {ce: 2, pe: -1, later: 1}
    sizes = {k: (65, 1.0) for k in pos}
    res = settle_at_expiry(pos, sizes, {k: terms(k) for k in pos}, {"NIFTY": 26150.0}, "2026-12-29",
                           exercise_tax_rate=0.001)
    s = res.settled.set_index("contract")
    assert s.loc[ce, "cash"] == 2 * 65 * 150 and s.loc[ce, "exercise_tax"] == pytest.approx(0.001 * 2 * 65 * 150)
    assert s.loc[pe, "cash"] == 0 and not s.loc[pe, "exercised"]                    # OTM put expires worthless
    assert later not in s.index and res.complete                                    # not expired yet
    assert res.cash_flow == pytest.approx(2 * 65 * 150 * 0.999)
    short = settle_at_expiry({ce: -1}, {ce: (65, 1.0)}, {ce: terms(ce)}, {ce: 26150.0}, "2026-12-30")
    assert short.cash_flow == -65 * 150 and short.settled["exercise_tax"].iloc[0] == 0


def test_physical_american_and_missing_inputs_are_not_settled():
    stk = "NSE:NFO:RELIANCE:OPT:2026-12-29:1500:CE"
    am = "NSE:NFO:XYZ:OPT:2026-12-29:100:PE"
    idx = "NSE:NFO:NIFTY:OPT:2026-12-29:26000:CE"
    pos = {stk: 1, am: 1, idx: 1, "NSE:NFO:NIFTY:OPT:2026-12-29:26100:CE": 1}
    res = settle_at_expiry(pos, {stk: (500, 1.0), am: (100, 1.0), idx: (65, 1.0)},
                           {stk: terms(stk, "physical"), am: terms(am, style="american"), idx: terms(idx)},
                           {stk: 1550.0, am: 90.0}, "2026-12-29")
    reasons = dict(zip(res.unsettled["contract"], res.unsettled["reason"]))
    assert reasons == {stk: "physical settlement not supported", am: "american exercise: early exercise not modelled",
                       idx: "no final settlement price", "NSE:NFO:NIFTY:OPT:2026-12-29:26100:CE": "no settlement terms"}
    assert not res.complete and res.settled.empty
    ok = settle_at_expiry({am: 1}, {am: (100, 1.0)}, {am: terms(am, style="american")}, {am: 90.0}, "2026-12-29",
                          allow_american_at_expiry=True)
    assert ok.cash_flow == 100 * 10 and ok.settled["flag"].iloc[0]
    with pytest.raises(ValueError, match="never assumed"):
        SettlementTerms(idx, "european", "cash", "", "")


# ===================================================================== costs
SCHED = OptionChargeSchedule(20.0, 0.001, 0.0005, 10.0, 0.00003, 0.18, as_of="fixture", source="test fixture")


def test_option_charge_schedule():
    b = SCHED.breakdown(-1, 100_000.0)
    assert b["sell_premium_tax"] == 100.0 and b["stamp"] == 0 and b["regulatory"] == pytest.approx(0.1)
    assert b["gst"] == pytest.approx(0.18 * (20 + 50 + 0.1)) and b["total"] == pytest.approx(sum(
        v for k, v in b.items() if k != "total"))
    assert SCHED.breakdown(+1, 100_000.0)["stamp"] == pytest.approx(3.0)
    with pytest.raises(ValueError, match="traceable"):
        OptionChargeSchedule(20, 0, 0, 0, 0, 0, as_of="", source="")


# ===================================================================== execution
T0 = pd.Timestamp("2026-12-28 09:20", tz="Asia/Kolkata").value
MS = 1_000_000
CAL = {"NSE": NSECalendar(holidays=[])}
PROV = Provenance("fdsb", "options-unit", "synthetic", "l1_tick", "tests", timestamp_source="generated")


def book_rows(key, bid, ask, times=(0, 10, 20, 30), bsz=10.0, asz=10.0, offset=0, **extra):
    rows = []
    for t in times:
        r = {"ts_event": T0 + t * MS + offset, "ts_recv": T0 + t * MS + offset, "sequence": t, "instrument": key,
             "event_type": "QUOTE", "bid_px_00": bid, "bid_sz_00": bsz, "ask_px_00": ask, "ask_sz_00": asz,
             "trade_px": np.nan, "trade_sz": np.nan, "aggressor": 0}
        r.update({k: (v(t) if callable(v) else v) for k, v in extra.items()})
        rows.append(r)
    return rows


def events(rows):
    df = pd.DataFrame(rows).sort_values(["ts_event"], kind="stable").reset_index(drop=True)
    return annotate(df, PROV, {k: ContractId.from_key(k) for k in df["instrument"].unique()})


def chain(underlying="NIFTY", expiry=EXP, quotes=None, **kw):
    """{strike + type: (bid, ask)} -> rows."""
    rows = []
    for i, ((k, t), (bid, ask)) in enumerate(sorted((quotes or {}).items())):
        key = ContractId.option("NSE", "NFO", underlying, expiry, k, t).key
        rows += book_rows(key, bid, ask, offset=i, **kw.get(f"{k}{t}", {}))
    return rows


QUOTES = {(26000, "CE"): (120.0, 121.0), (26100, "CE"): (70.0, 71.0), (25900, "PE"): (60.0, 61.0),
          (26000, "PE"): (95.0, 96.0), (25800, "PE"): (30.0, 31.0), (26200, "CE"): (35.0, 36.0)}


def specs_for(rows, lot=65, fee=None):
    return [InstrumentSpec(k, 0.05, lot, 1.0, "INR", fee_per_lot=0.0 if fee is None else 0.0, fee=fee)
            for k in sorted({r["instrument"] for r in rows})]


def run(strategy_schedule, rows, policy="simultaneous", lot=65, fee=None, **exkw):
    sp = specs_for(rows, lot, fee)
    ex = MultiLegExecutor(sp, policy, **exkw)
    runner = ScheduledStrategyRunner(ex, strategy_schedule)
    res = MultiInstrumentBacktester(events(rows), runner, sp, MultiExecutionConfig(order_latency_ns=MS,
                                                                                  calendars=CAL)).run()
    ex.finalize()
    return res, ex


def test_strategy_legs_execute_on_their_own_books_with_costs():
    s = st.iron_condor("NIFTY", EXP, 25800, 25900, 26100, 26200, lots=2, lot_size=65)
    rows = chain(quotes=QUOTES)
    res, ex = run([(T0, "open", s)], rows, fee=SCHED)
    so = ex.orders[0]
    assert so.status == "COMPLETE" and so.is_complete
    summ = so.summary().set_index("label")
    assert summ.loc["long put", "avg_price"] == 31.0 and summ.loc["short put", "avg_price"] == 60.0
    assert summ.loc["short call", "avg_price"] == 70.0 and summ.loc["long call", "avg_price"] == 36.0
    assert (summ["slippage_per_unit"] == 0.5).all() and (summ["fees"] > 0).all()
    assert so.net_position() == {lg.key: lg.side * 2 for lg in s.legs}
    executed = so.executed_strategy()
    assert summarize(executed).net_premium == pytest.approx(130 * (31 - 60 - 70 + 36))   # credit of 63 x 130
    assert so.cash_flow() == pytest.approx(-(130 * (31 - 60 - 70 + 36)) - summ["fees"].sum())
    assert set(res.fills["instrument"]) == {lg.key for lg in s.legs}                        # nothing else touched
    pos = res.positions.set_index("instrument")["position_lots"]
    assert pos[ContractId.option("NSE", "NFO", "NIFTY", EXP, 26000, "CE").key] == 0      # unrelated contract


def test_partial_and_rejected_legs_are_never_complete():
    s = st.bull_call_spread("NIFTY", EXP, 26000, 26100, lots=4, lot_size=65)
    thin = chain(quotes=QUOTES, **{"26100CE": {"bsz": 1.0}})            # only 1 lot bid on the short leg
    _, ex = run([(T0, "open", s)], thin)
    so = ex.orders[0]
    assert so.status == "PARTIAL" and not so.is_complete
    legs = so.summary().set_index("label")
    assert legs.loc["long call", "status"] == "FILLED" and legs.loc["short call", "status"] == "PARTIAL"
    assert legs.loc["short call", "filled_lots"] == 1
    # the short leg's book turns stale after the decision and before the orders arrive (latency 1 ms)
    rows = chain(quotes=QUOTES)
    key = ContractId.option("NSE", "NFO", "NIFTY", EXP, 26100, "CE").key
    rows += book_rows(key, 70.0, 71.0, times=(0,), offset=MS // 2, stale=True)
    for r in rows:
        r.setdefault("stale", False)
    _, ex = run([(T0, "open", s)], rows)
    so = ex.orders[0]
    assert so.status == "PARTIAL" and "STALE_BOOK" in so.summary().set_index("label").loc["short call", "reasons"]


def test_sequential_and_all_or_unwind_policies():
    s = st.bull_call_spread("NIFTY", EXP, 26000, 26100, lots=4, lot_size=65)
    thin_first = chain(quotes=QUOTES, **{"26000CE": {"asz": 1.0}})
    _, ex = run([(T0, "open", s)], thin_first, policy="sequential")
    so = ex.orders[0]
    legs = so.summary().set_index("label")
    assert so.status == "PARTIAL" and legs.loc["long call", "filled_lots"] == 1
    assert legs.loc["short call", "status"] == "UNFILLED" and "earlier leg" in legs.loc["short call", "reasons"]
    _, ex = run([(T0, "open", s)], chain(quotes=QUOTES), policy="sequential")
    assert ex.orders[0].status == "COMPLETE"
    res, ex = run([(T0, "open", s)], thin_first, policy="all_or_unwind")
    so = ex.orders[0]
    assert so.status == "UNWOUND" and so.net_position() == {}
    assert len(so.unwind) == 2 and all(u.complete for u in so.unwind)            # both partial fills reversed
    assert res.positions["position_lots"].abs().sum() == 0 and so.cash_flow() < 0  # spread + costs paid
    with pytest.raises(ValueError):
        MultiLegExecutor(specs_for(thin_first), "all_or_unwind", order_type="LIMIT", tif="GTC")


def test_limit_legs_with_offsets_and_timeout():
    s = st.long_straddle("NIFTY", EXP, 26000, lot_size=65)
    _, ex = run([(T0, "open", s)], chain(quotes=QUOTES), order_type="LIMIT", limit_offset_ticks=2, tif="IOC")
    legs = ex.orders[0].summary().set_index("label")
    assert ex.orders[0].status == "COMPLETE" and legs.loc["call", "avg_price"] == 121.0   # limit 121.10, fills at ask
    _, ex = run([(T0, "open", s)], chain(quotes=QUOTES), order_type="LIMIT", limit_offset_ticks=-4, tif="GTC",
                timeout_ns=15 * MS)
    so = ex.orders[0]
    assert so.status == "FAILED" and "timeout cancel" in so.summary()["reasons"].iloc[0]


def test_prechecks_refuse_the_whole_strategy():
    rows = chain(quotes=QUOTES)
    unknown = st.long_call("NIFTY", EXP, 30000, lot_size=65)
    _, ex = run([(T0, "open", unknown)], rows)
    assert ex.orders[0].status == "FAILED" and "not configured" in ex.orders[0].notes[0]
    wrong_lot = st.bull_call_spread("NIFTY", EXP, 26000, 26100, lot_size=75)
    _, ex = run([(T0, "open", wrong_lot)], rows)
    assert ex.orders[0].status == "FAILED" and "lot size" in ex.orders[0].notes[0]
    old = "2026-12-24"
    expired_rows = chain(expiry=old, quotes={(26000, "CE"): (1.0, 1.05)})
    _, ex = run([(T0, "open", st.long_call("NIFTY", old, 26000, lot_size=65))], expired_rows)
    assert ex.orders[0].status == "FAILED" and "expired on 2026-12-24" in ex.orders[0].notes[0]


def test_close_reverses_actual_fills_and_multiple_expiries():
    near = st.short_call("NIFTY", EXP, 26000, lot_size=65, lots=2).legs[0]
    far = st.long_call("NIFTY", "2027-01-26", 26000, lot_size=65, lots=2).legs[0]
    cal = st.custom("calendar", (near, far))
    rows = chain(quotes={(26000, "CE"): (120.0, 121.0)}) + chain(expiry="2027-01-26",
                                                                    quotes={(26000, "CE"): (180.0, 181.0)})
    res, ex = run([(T0, "open", cal), (T0 + 15 * MS, "close", cal)], rows)
    opened, closed = ex.orders
    assert opened.status == closed.status == "COMPLETE"
    assert res.positions["position_lots"].abs().sum() == 0
    assert [(le.leg.key, le.side) for le in closed.legs] == [(near.key, 1), (far.key, -1)]
    # orders still in flight when the data ends expire, and the reason is reported
    _, ex = run([(T0, "open", cal), (T0 + 25 * MS, "close", cal)], rows)
    late = ex.orders[1]
    assert late.status == "FAILED" and set(late.summary()["reasons"]) == {"EXPIRED"}


def test_execution_is_deterministic_and_settles_at_expiry():
    s = st.short_strangle("NIFTY", EXP, 25900, 26100, lots=3, lot_size=65)
    rows = chain(quotes=QUOTES)
    (r1, e1), (r2, e2) = run([(T0, "open", s)], rows, fee=SCHED), run([(T0, "open", s)], rows, fee=SCHED)
    pd.testing.assert_frame_equal(r1.fills, r2.fills)
    pd.testing.assert_frame_equal(e1.orders[0].summary(), e2.orders[0].summary())
    pos = dict(zip(r1.positions["instrument"], r1.positions["position_lots"]))
    t = {k: terms(k) for k in pos}
    res = settle_at_expiry(pos, {k: (65, 1.0) for k in pos}, t, {"NIFTY": 26250.0}, EXP)
    call = ContractId.option("NSE", "NFO", "NIFTY", EXP, 26100, "CE").key
    assert res.settled.set_index("contract").loc[call, "cash"] == -3 * 65 * 150     # short call assigned
    assert res.cash_flow == -3 * 65 * 150 and res.complete
