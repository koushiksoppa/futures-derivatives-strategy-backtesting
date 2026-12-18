"""Portfolio snapshot, VaR / ES and VaR backtests (T6).

Independent references:
* Hull, *Options, Futures, and Other Derivatives* / *Risk Management and Financial
  Institutions*: a $10 m position with 2 % daily volatility has a 10-day 99 % VaR of
  10e6 * 0.02 * sqrt(10) * 2.326 = $1,471,300 (normal, zero mean); for a normal distribution
  ES = 2.665 sigma at 99 % and 2.063 sigma at 95 %.
* Kupiec (1995), as tabulated in Jorion, *Value at Risk*: 95 % non-rejection regions for the
  number of exceptions.
* The existing ``fdsb.analytics.metrics.value_at_risk`` / ``conditional_var``.
* The exact lognormal quantile for a single linear position under GBM.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from fdsb.analytics import metrics as M
from fdsb.options import strategy as st
from fdsb.options.payoff import theoretical_pnl
from fdsb.options.risk import strategy_greeks
from fdsb.risk.backtest import christoffersen, conditional_coverage, exceptions, kupiec_pof
from fdsb.risk.portfolio import Holding, PortfolioSnapshot, year_fraction
from fdsb.risk.var import (
    delta_normal_var, historical_var, monte_carlo_var, parametric_var, parametric_var_from_pnl, scale_horizon,
)
from fdsb.simulation.paths import MeasureError, PathSpec, risk_neutral_spec, simulate_gbm

AS_OF = pd.Timestamp("2026-12-01")
EXP = "2026-12-29"


# ------------------------------------------------------------------ parametric (published examples)
def test_hull_ten_day_var_and_normal_es_multiples():
    one_day = parametric_var(0.0, 10e6 * 0.02, 0.99)
    ten = scale_horizon(one_day, 10)
    assert ten.var == pytest.approx(10e6 * 0.02 * np.sqrt(10) * stats.norm.ppf(0.99))
    assert ten.var == pytest.approx(1_471_300, abs=200)                          # Hull: $1,471,300
    assert parametric_var(0, 1, 0.99).es == pytest.approx(2.665, abs=5e-4)
    assert parametric_var(0, 1, 0.95).es == pytest.approx(2.063, abs=5e-4)
    assert parametric_var(0, 1, 0.99).var == pytest.approx(2.326, abs=5e-4)
    assert "sqrt-of-time" in ten.assumptions[-1]
    with pytest.raises(ValueError):
        scale_horizon(historical_var([1.0, -1.0, 2.0]), 10)


def test_student_t_against_simulation_and_limits():
    t = parametric_var(0.0, 1.0, 0.99, dist="t", df=5)
    x = stats.t.rvs(5, size=2_000_000, random_state=1) * np.sqrt(3 / 5)       # unit variance
    assert t.var == pytest.approx(np.quantile(-x, 0.99), rel=0.01)
    assert t.es == pytest.approx((-x)[-x >= np.quantile(-x, 0.99)].mean(), rel=0.02)
    big = parametric_var(0.0, 1.0, 0.99, dist="t", df=10_000)
    assert big.var == pytest.approx(parametric_var(0, 1, 0.99).var, rel=1e-3)   # t -> normal
    assert t.es > t.var > 0
    with pytest.raises(ValueError):
        parametric_var(0, 1, 0.99, dist="t", df=2)


# ------------------------------------------------------------------ historical
def test_historical_matches_existing_metrics_and_order_statistics():
    r = np.random.default_rng(2).standard_t(4, 2000) * 0.01
    est = historical_var(r, 0.99, units="return")
    assert est.var == pytest.approx(M.value_at_risk(r, 0.99), rel=1e-12)
    assert est.es == pytest.approx(M.conditional_var(r, 0.99), rel=1e-12)
    losses = np.arange(1, 101, dtype=float)                                    # P&L -1 .. -100
    o = historical_var(-losses, 0.95, quantile_method="inverted_cdf")
    assert o.var == 95.0 and o.es == np.mean([95, 96, 97, 98, 99, 100])        # order statistic L_(95)
    lin = historical_var(-losses, 0.95)
    assert lin.var == pytest.approx(95.05) and lin.ci[0] <= lin.var <= lin.ci[1]
    assert historical_var(-losses, 0.99).var > historical_var(-losses, 0.95).var
    with pytest.raises(ValueError):
        historical_var([1.0], 0.99)
    with pytest.raises(ValueError):
        historical_var(losses, 1.0)


def test_parametric_from_pnl_is_unbiased_on_normal_data():
    p = np.random.default_rng(4).normal(100.0, 1000.0, 200_000)
    est = parametric_var_from_pnl(p, 0.99)
    assert est.var == pytest.approx(-100 + 2.3263 * 1000, rel=0.01)
    assert est.n == 200_000 and "estimated from the sample" in est.assumptions[-1]


# ------------------------------------------------------------------ snapshot and revaluation
def condor():
    return st.iron_condor("NIFTY", EXP, 25200, 25600, 26400, 26800, lots=2, lot_size=65)


def test_snapshot_valuation_equals_t5_and_greeks():
    s = condor()
    snap = PortfolioSnapshot.from_strategies([s], AS_OF, cash=1e6, currency="INR")
    T = year_fraction(AS_OF, pd.Timestamp(EXP).date())
    assert T == pytest.approx(28 / 365)
    v = snap.value({"NIFTY": 26000.0}, {"NIFTY": 0.15}, r=0.06)
    t5 = float(theoretical_pnl(s, [26000.0], T, 0.15, 0.06, include_premium=False)["total"].iloc[0])
    assert v == pytest.approx(1e6 + t5, rel=1e-12)
    ex = snap.exposures({"NIFTY": 26000.0}, {"NIFTY": 0.15}, r=0.06).loc["NIFTY"]
    g = strategy_greeks(s, 26000.0, T, 0.15, 0.06).loc["TOTAL"]
    assert ex["delta"] == pytest.approx(g["delta"]) and ex["gamma"] == pytest.approx(g["gamma"])
    assert ex["vega_point"] == pytest.approx(g["vega_point"])
    # same contract in two strategies is netted; inconsistent sizes are refused
    netted = PortfolioSnapshot.from_strategies([s, s.reversed()], AS_OF)
    assert netted.holdings == ()
    with pytest.raises(ValueError, match="inconsistent"):
        PortfolioSnapshot.from_strategies([s, st.iron_condor("NIFTY", EXP, 25200, 25600, 26400, 26800, lot_size=75)],
                                          AS_OF)


def test_snapshot_from_a_reconciled_engine_run():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    import test_accounting as ta
    from fdsb.execution import InstrumentSpec
    rows = ta.quotes(ta.FUT.key, lambda t: 26000 + t, lambda t: 26000.5 + t, range(0, 40, 5))
    specs = [InstrumentSpec(ta.FUT.key, 0.05, 65, 1.0, "INR", fee_per_lot=20.0)]
    res = ta.run(rows, [(ta.FUT.key, 0, lambda c: c.submit_market(ta.FUT.key, +1, 3))], specs)
    snap = PortfolioSnapshot.from_multi_result(res, specs, 1_000_000.0, AS_OF)
    mark = float(res.positions["last_mid"].iloc[0])
    assert snap.value({"NIFTY": mark}) == pytest.approx(float(res.equity.iloc[-1]), rel=1e-12)
    assert snap.holdings[0].kind == "FUT" and snap.holdings[0].units == 3 * 65
    broken = res
    broken.positions = res.positions.assign(position_lots=99.0)
    with pytest.raises(ValueError, match="reconcile"):
        PortfolioSnapshot.from_multi_result(broken, specs, 1_000_000.0, AS_OF)


# ------------------------------------------------------------------ Monte Carlo VaR
def test_monte_carlo_var_equals_the_exact_lognormal_quantile():
    snap = PortfolioSnapshot((Holding("ES", 2, 1, 50.0, "ES", "LINEAR"),), 0.0, AS_OF, "USD", "fixture")
    mu, sig, h = 0.05, 0.2, 10 / 365
    ps = simulate_gbm(PathSpec(("ES",), (5000.0,), (sig,), (mu,), h, 1, 200_000, "P", seed=3, drift_source="fixture"))
    est = monte_carlo_var(snap, ps, {"ES": 5000.0}, level=0.99)
    z = stats.norm.ppf(0.01)
    exact = -2 * 50 * 5000 * (np.exp((mu - 0.5 * sig ** 2) * h + sig * np.sqrt(h) * z) - 1)
    assert est.ci[0] <= exact <= est.ci[1] and est.var == pytest.approx(exact, rel=0.01)
    assert est.es > est.var and "P-measure" in est.assumptions[0]
    q = simulate_gbm(risk_neutral_spec(("ES",), (5000.0,), (sig,), 0.05, h, 1, 100))
    with pytest.raises(MeasureError):
        monte_carlo_var(snap, q, {"ES": 5000.0})


def test_monte_carlo_var_of_options_and_delta_normal_approximation():
    snap = PortfolioSnapshot.from_strategies([st.short_straddle("NIFTY", EXP, 26000, lots=1, lot_size=65)], AS_OF)
    ps = simulate_gbm(PathSpec(("NIFTY",), (26000.0,), (0.15,), (0.0,), 1 / 365, 1, 100_000, "P", seed=5,
                               drift_source="fixture"))
    mc = monte_carlo_var(snap, ps, {"NIFTY": 26000.0}, {"NIFTY": 0.15}, 0.99)
    sd = 26000 * 0.15 * np.sqrt(1 / 365)
    dn = delta_normal_var(snap, {"NIFTY": 26000.0}, {"NIFTY": 0.15}, [[(0.15 ** 2) / 365]], ["NIFTY"], 0.99)
    assert "APPROXIMATION" in dn.assumptions[-1]
    assert mc.var > dn.var                                    # short gamma: the linear model misses the tail
    assert mc.var > 0 and sd > 0


# ------------------------------------------------------------------ backtests
@pytest.mark.parametrize("T, level, lo, hi", [(510, 0.99, 2, 10), (1000, 0.99, 5, 16), (255, 0.95, 7, 20),
                                              (1000, 0.95, 38, 64)])
def test_kupiec_matches_the_published_non_rejection_regions(T, level, lo, hi):
    acc = [x for x in range(0, 150) if kupiec_pof(x, T, level)["lr"] < stats.chi2.ppf(0.95, 1)]
    assert (acc[0], acc[-1]) == (lo, hi)


def test_kupiec_edge_cases_and_christoffersen_by_hand():
    assert kupiec_pof(0, 255, 0.99)["lr"] == pytest.approx(-2 * 255 * np.log(0.99))   # 5.13: rejects x = 0
    assert kupiec_pof(10, 1000, 0.99)["lr"] == pytest.approx(0.0, abs=1e-12)
    hits = [0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0]
    c = christoffersen(hits)
    # transitions: 0->0 at (0,1)(4,5)(5,6); 0->1 at (1,2)(6,7)(8,9); 1->0 at (3,4)(7,8)(10,11); 1->1 at (2,3)(9,10)
    assert (c["n00"], c["n01"], c["n10"], c["n11"]) == (3, 3, 3, 2)
    pi01, pi11, pi = 3 / 6, 2 / 5, 5 / 11
    ll0 = 6 * np.log(1 - pi) + 5 * np.log(pi)
    ll1 = 3 * np.log(1 - pi01) + 3 * np.log(pi01) + 3 * np.log(1 - pi11) + 2 * np.log(pi11)
    assert c["lr"] == pytest.approx(-2 * (ll0 - ll1))
    cc = conditional_coverage(hits, 0.95)
    assert cc["lr_cc"] == pytest.approx(cc["pof"]["lr"] + cc["independence"]["lr"])
    assert exceptions([1, 5, 3], [2, 2, 2]).tolist() == [False, True, True]


def test_a_correct_var_passes_and_a_bad_one_fails_on_simulated_data():
    rng = np.random.default_rng(11)
    pnl = rng.standard_normal(2000)
    good = exceptions(-pnl, np.full(2000, parametric_var(0, 1, 0.99).var))
    bad = exceptions(-pnl, np.full(2000, parametric_var(0, 0.6, 0.99).var))      # underestimated risk
    assert kupiec_pof(int(good.sum()), 2000, 0.99)["p_value"] > 0.05
    assert kupiec_pof(int(bad.sum()), 2000, 0.99)["p_value"] < 1e-6
