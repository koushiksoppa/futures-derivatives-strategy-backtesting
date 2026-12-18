"""Risk-neutral Monte Carlo valuation against Black-76 (closed form) - T6."""

import numpy as np
import pytest

from fdsb.options import black76
from fdsb.options import strategy as st
from fdsb.options.payoff import theoretical_pnl
from fdsb.simulation.paths import MeasureError, PathSpec, risk_neutral_spec, simulate_gbm
from fdsb.simulation.pricing import mc_option_value, mc_strategy_value

F, T, SIG, R = 26000.0, 30 / 365, 0.16, 0.065


def q_paths(n=200_000, antithetic=False, seed=21):
    return simulate_gbm(risk_neutral_spec(("NIFTY",), (F,), (SIG,), R, T, 1, n, seed=seed, antithetic=antithetic))


@pytest.mark.parametrize("K", [24500.0, 26000.0, 27500.0])
@pytest.mark.parametrize("kind", ["call", "put"])
def test_mc_price_agrees_with_black76(K, kind):
    mc = mc_option_value(q_paths(), K, kind, R)
    exact = float(black76.price(F, K, T, SIG, R, kind))
    assert abs(mc.value - exact) < 4 * mc.se                         # within 4 standard errors of the closed form


def test_put_call_parity_and_antithetic_variance_reduction():
    ps = q_paths()
    c, p = mc_option_value(ps, 26000, "call", R), mc_option_value(ps, 26000, "put", R)
    # same paths: C - P = exp(-rT)(mean(S_T) - K); with futures drift 0 this is close to exp(-rT)(F - K)
    st_mean = ps.terminal[:, 0].mean()
    assert c.value - p.value == pytest.approx(np.exp(-R * T) * (st_mean - 26000), rel=1e-9, abs=1e-6)
    plain = mc_option_value(q_paths(100_000), 26000, "put", R)
    anti = mc_option_value(q_paths(100_000, antithetic=True), 26000, "put", R)
    assert anti.se < plain.se
    assert abs(anti.value - float(black76.price(F, 26000, T, SIG, R, "put"))) < 4 * anti.se


def test_strategy_value_matches_t5_black76_value():
    condor = st.iron_condor("NIFTY", "2026-12-29", 25200, 25600, 26400, 26800, lots=2, lot_size=65)
    mc = mc_strategy_value(q_paths(), condor, R)
    exact = float(theoretical_pnl(condor, [F], T, SIG, R, include_premium=False)["total"].iloc[0])
    assert abs(mc.value - exact) < 4 * mc.se


def test_real_world_paths_are_refused_and_convergence():
    p = simulate_gbm(PathSpec(("NIFTY",), (F,), (SIG,), (0.12,), T, 1, 1000, "P", drift_source="fixture"))
    with pytest.raises(MeasureError):
        mc_option_value(p, 26000, "call", R)
    with pytest.raises(MeasureError):
        mc_strategy_value(p, st.long_call("NIFTY", "2026-12-29", 26000), R)
    se = [mc_option_value(q_paths(n, seed=3), 26000, "call", R).se for n in (10_000, 40_000, 160_000)]
    assert 1.6 < se[0] / se[1] < 2.4 and 1.6 < se[1] / se[2] < 2.4            # ~1/sqrt(n)
