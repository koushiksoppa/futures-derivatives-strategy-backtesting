"""Stress testing and tail analysis (T6)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fdsb.analytics.metrics import STRESS_PERIODS
from fdsb.options import strategy as st
from fdsb.options.risk import scenario_pnl
from fdsb.risk.portfolio import Holding, PortfolioSnapshot, year_fraction
from fdsb.risk.stress import Scenario, combined_grid, historical_scenarios, price_grid, run_stress, stress_matrix, vol_grid
from fdsb.risk.tail import drawdown_distribution, hill_tail_index, portfolio_drawdown_reducer, tail_report
from fdsb.simulation.monte_carlo import equity_drawdowns
from fdsb.simulation.paths import PathSpec, simulate_gbm

AS_OF = pd.Timestamp("2026-12-01")
EXP = "2026-12-29"


def mixed():
    s = st.short_strangle("NIFTY", EXP, 25600, 26400, lots=2, lot_size=65)
    snap = PortfolioSnapshot.from_strategies([s], AS_OF, cash=0.0)
    fut = Holding("NSE:NFO:BANKNIFTY:FUT:2026-12-29", -3, 30, 1.0, "BANKNIFTY", "FUT", pd.Timestamp(EXP).date())
    snap.holdings = snap.holdings + (fut,)
    return s, snap


BASE_P = {"NIFTY": 26000.0, "BANKNIFTY": 59000.0}
BASE_V = {"NIFTY": 0.15}


def test_zero_shock_linear_shock_and_unshocked_reporting():
    _, snap = mixed()
    res = run_stress(snap, BASE_P, BASE_V, [Scenario("none"), Scenario("bank -5%", {"BANKNIFTY": -0.05})])
    assert res["pnl"].iloc[0] == pytest.approx(0.0, abs=1e-9)
    assert res["pnl"].iloc[1] == pytest.approx(-3 * 30 * 59000 * -0.05)          # short futures gain
    assert res["unshocked_underlyings"].iloc[1] == "NIFTY"
    with pytest.raises(ValueError):
        Scenario("bad", {"NIFTY": -1.0})


def test_stress_grid_equals_t5_scenario_pnl():
    s, _ = mixed()
    snap = PortfolioSnapshot.from_strategies([s], AS_OF)
    T = year_fraction(AS_OF, pd.Timestamp(EXP).date())
    moves, vmoves = (-0.08, -0.03, 0.0, 0.04), (-0.04, 0.0, 0.06)
    ours = stress_matrix(snap, {"NIFTY": 26000.0}, {"NIFTY": 0.15}, ["NIFTY"], moves, vmoves, days_forward=2, r=0.05)
    t5 = scenario_pnl(s, 26000.0, T, 0.15, moves, vmoves, days_forward=2, r=0.05, relative_to="current")
    assert np.allclose(ours.to_numpy(), t5.to_numpy(), rtol=1e-12, atol=1e-6)


def test_vol_and_time_shocks_behave_like_the_position():
    s, snap = mixed()
    v = run_stress(snap, BASE_P, BASE_V, vol_grid([0.05, -0.05]))
    assert v["pnl"].iloc[0] < 0 < v["pnl"].iloc[1]                                # short options: short vega
    theta = run_stress(snap, BASE_P, BASE_V, [Scenario("5 days later", days_forward=5)])
    assert theta["pnl"].iloc[0] > 0                                               # short options earn decay
    grid = run_stress(snap, BASE_P, BASE_V, combined_grid(["NIFTY"], [-0.1, 0.1], [0.1]))
    assert (grid["pnl"] < 0).all()                                                # strangle loses both ways
    both = run_stress(snap, BASE_P, BASE_V, combined_grid(["NIFTY", "BANKNIFTY"], [-0.1], [0.0]))
    expected = run_stress(snap, BASE_P, BASE_V, [Scenario("n", {"NIFTY": -0.1})])["pnl"].iloc[0] + 3 * 30 * 5900
    assert both["pnl"].iloc[0] == pytest.approx(expected)                         # short future offsets
    assert len(price_grid(["NIFTY"], [0.1, 0.2])) == 2


def test_historical_scenarios_compound_observed_returns():
    idx = pd.bdate_range("2020-02-19", periods=5)
    r = pd.DataFrame({"es": [-0.1, 0.05, -0.02, 0.0, 0.01]}, index=idx)
    sc = historical_scenarios(r, {"crash": ("2020-02-19", "2020-02-25")}, {"ES": "es"}, "fixture returns")
    assert sc[0].price_shocks["ES"] == pytest.approx(0.9 * 1.05 * 0.98 * 1.0 * 1.01 - 1)
    assert "fixture returns" in sc[0].source
    with pytest.raises(ValueError):
        historical_scenarios(r, {}, {}, "")


@pytest.mark.skipif(not Path("data/raw/futures_close.csv").exists(), reason="daily data snapshot missing")
def test_historical_stress_on_real_public_data():
    px = pd.read_csv("data/raw/futures_close.csv", index_col=0, parse_dates=True)
    rets = px[["ES=F"]].pct_change()
    sc = historical_scenarios(rets, STRESS_PERIODS, {"ES": "ES=F"}, "Yahoo daily closes (not roll-adjusted)")
    snap = PortfolioSnapshot((Holding("ES", 1, 1, 50.0, "ES", "LINEAR"),), 0.0, AS_OF, "USD", "fixture")
    out = run_stress(snap, {"ES": 6000.0}, None, sc).set_index("scenario")
    assert out.loc["historical: COVID crash (Feb-Mar 2020)", "pnl"] < -0.25 * 6000 * 50     # ES fell > 25 %


def test_tail_report_hill_and_drawdowns():
    rng = np.random.default_rng(0)
    pnl = rng.standard_normal(100_000)
    t = tail_report(pnl)
    assert t.loc[0.99, "var"] == pytest.approx(2.326, abs=0.03) and t.loc[0.99, "es"] > t.loc[0.99, "var"]
    assert t.attrs["loss_convention"] == "positive = loss"
    pareto = (rng.pareto(3.0, 200_000) + 1)                      # tail index 3
    assert hill_tail_index(pareto, 2_000) == pytest.approx(3.0, rel=0.08)
    with pytest.raises(ValueError):
        hill_tail_index(pareto, 0)
    paths = 100 + np.cumsum(rng.standard_normal((500, 50)), axis=1)
    d = drawdown_distribution(paths)
    assert d["mean_max_drawdown"] == pytest.approx(equity_drawdowns(paths)[0].mean())


def test_portfolio_drawdown_reducer_matches_full_paths():
    s = st.short_straddle("NIFTY", EXP, 26000, lot_size=65)
    snap = PortfolioSnapshot.from_strategies([s], AS_OF)
    spec = PathSpec(("NIFTY",), (26000.0,), (0.15,), (0.0,), 10 / 365, 10, 300, "P", seed=2, drift_source="fixture")
    red = portfolio_drawdown_reducer(snap, {"NIFTY": 0}, {"NIFTY": 0.15}, horizon_years=10 / 365)
    ps = simulate_gbm(spec, reducers={"dd": red}, keep_paths=True)
    direct = []
    for path in ps.paths[:, :, 0]:
        vals = [snap.value({"NIFTY": p}, {"NIFTY": 0.15}, days_forward=10 * t / 10) for t, p in enumerate(path)]
        direct.append(min(np.array(vals) - np.maximum.accumulate(vals)))
    assert np.allclose(ps.reduced["dd"], direct)
