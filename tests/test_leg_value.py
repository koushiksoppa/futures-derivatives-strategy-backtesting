"""Public per-unit leg valuation: consistency with Black-76, T5 P&L, T5 Greeks and settlement."""

import math

import numpy as np
import pytest

from fdsb.options import black76
from fdsb.options import strategy as st
from fdsb.options.payoff import leg_value, theoretical_pnl
from fdsb.options.risk import leg_greeks
from fdsb.options.settlement import SettlementTerms, settle_at_expiry

EXP = "2026-12-29"


def legs():
    s = st.custom("mix", st.long_call("NIFTY", EXP, 26000, lots=2, lot_size=65, premiums={"call": 120}).legs
                  + st.short_put("NIFTY", EXP, 25800, lots=3, lot_size=65, premiums={"put": 80}).legs)
    return s


@pytest.mark.parametrize("kind", ["CE", "PE"])
@pytest.mark.parametrize("r", [0.0, 0.065])
def test_equals_black76_price_and_discounts(kind, r):
    lg = (st.long_call if kind == "CE" else st.long_put)("NIFTY", EXP, 26000).legs[0]
    F = np.array([25500.0, 26000.0, 26700.0])
    assert np.array_equal(leg_value(lg, F, 0.04, 0.15, r),
                          black76.price(F, 26000, 0.04, 0.15, r, "call" if kind == "CE" else "put"))
    deep = leg_value(lg, np.array([40000.0 if kind == "CE" else 10000.0]), 0.5, 0.01, r)[0]
    intrinsic = 14000.0 if kind == "CE" else 16000.0                            # 40000-26000 / 26000-10000
    assert deep == pytest.approx(math.exp(-r * 0.5) * intrinsic, rel=1e-9)      # discounted intrinsic


def test_matches_t5_theoretical_pnl_per_leg():
    s = legs()
    F = np.linspace(25000, 27000, 9)
    pnl = theoretical_pnl(s, F, 0.03, 0.16, 0.05)
    for name, lg in zip(s.leg_names(), s.legs):
        assert np.array_equal(lg.units * leg_value(lg, F, 0.03, 0.16, 0.05) - lg.units * lg.premium,
                              pnl[name].to_numpy())


@pytest.mark.parametrize("lots, lot_size, multiplier", [(1, 1, 1.0), (3, 65, 1.0), (2, 1, 50.0)])
def test_position_value_derivatives_equal_t5_greeks(lots, lot_size, multiplier):
    c = st.long_call("X", EXP, 100, lots=lots, lot_size=lot_size, multiplier=multiplier).legs[0]
    p = st.short_put("X", EXP, 100, lots=lots, lot_size=lot_size, multiplier=multiplier).legs[0]
    F, T, s, r, h = 101.0, 0.1, 0.2, 0.04, 1e-4
    for lg in (c, p):
        v = lambda F_=F, T_=T, s_=s, r_=r: lg.units * float(leg_value(lg, [F_], T_, s_, r_)[0])   # noqa: E731
        g = leg_greeks(lg, F, T, s, r)
        assert g["delta"] == pytest.approx((v(F + h) - v(F - h)) / (2 * h), rel=1e-6)
        assert g["gamma"] == pytest.approx((v(F + 1e-2) - 2 * v() + v(F - 1e-2)) / 1e-4, rel=1e-4)
        assert g["vega"] == pytest.approx((v(s_=s + h) - v(s_=s - h)) / (2 * h), rel=1e-6)
        assert g["theta_year"] == pytest.approx(-(v(T_=T + h) - v(T_=T - h)) / (2 * h), rel=1e-6)
        assert g["rho"] == pytest.approx((v(r_=r + h) - v(r_=r - h)) / (2 * h), rel=1e-6)


def test_expiry_value_equals_cash_settlement():
    s = legs()
    terms = {lg.key: SettlementTerms(lg.key, "european", "cash", "final settlement price (fixture)", "fixture")
             for lg in s.legs}
    for final in (25500.0, 26300.0):
        res = settle_at_expiry({lg.key: lg.side * lg.lots for lg in s.legs},
                               {lg.key: (lg.lot_size, lg.multiplier) for lg in s.legs}, terms, {"NIFTY": final}, EXP)
        cash = res.settled.set_index("contract")["cash"]
        for lg in s.legs:
            assert lg.units * float(leg_value(lg, [final], 0.0, 0.2)[0]) == pytest.approx(cash[lg.key])


def test_futures_legs_and_invalid_volatility():
    fut = st.OptionLeg(st.ContractId.future("NSE", "NFO", "NIFTY", EXP), +1, 2, 65)
    assert leg_value(fut, [26000.0], 0.1, 0.0).tolist() == [26000.0]
    with pytest.raises(ValueError, match="volatility"):
        leg_value(legs().legs[0], [26000.0], 0.1, 0.0)
    assert leg_value(legs().legs[0], [26000.0], 0.0, 0.0).tolist() == [0.0]        # at expiry no vol needed
