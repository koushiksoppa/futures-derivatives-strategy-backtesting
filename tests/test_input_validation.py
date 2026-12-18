"""Non-finite and malformed inputs are rejected by the T6 simulation, volatility and risk APIs.

Every public numeric input that could silently propagate NaN or +/-inf into a price path,
a likelihood, a VaR or a stress P&L is tested with NaN, +inf and -inf."""

import numpy as np
import pandas as pd
import pytest

from fdsb.risk.stress import Scenario
from fdsb.risk.var import historical_var, parametric_var, parametric_var_from_pnl, scale_horizon
from fdsb.simulation.paths import PathSpec, correlation_root, simulate_bootstrap
from fdsb.volatility.garch import fit_garch, garch_forecast, garch_loglik, garch_variance, simulate_garch

BAD = [np.nan, np.inf, -np.inf]
IDS = ["nan", "+inf", "-inf"]


def spec(**kw):
    base = dict(names=("A", "B"), s0=(100.0, 50.0), vol=(0.2, 0.3), drift=(0.05, 0.0), horizon_years=1.0,
                steps=10, n_paths=100, measure="P", corr=((1.0, 0.3), (0.3, 1.0)), seed=1, drift_source="fixture")
    base.update(kw)
    return PathSpec(**base)


# ---------------------------------------------------------------- 1. paths
@pytest.mark.parametrize("bad", BAD, ids=IDS)
@pytest.mark.parametrize("field", ["s0", "vol", "drift"])
def test_pathspec_rejects_non_finite_vectors(field, bad):
    good = list(spec().__getattribute__(field))
    good[1] = bad
    with pytest.raises(ValueError, match="finite"):
        spec(**{field: tuple(good)})


@pytest.mark.parametrize("bad", BAD, ids=IDS)
def test_pathspec_rejects_non_finite_horizon(bad):
    with pytest.raises(ValueError):
        spec(horizon_years=bad)


@pytest.mark.parametrize("bad", BAD, ids=IDS)
def test_correlation_entries_must_be_finite(bad):
    with pytest.raises(ValueError, match="finite"):
        spec(corr=((1.0, bad), (bad, 1.0)))
    with pytest.raises(ValueError, match="finite"):
        correlation_root([[1.0, 0.2], [0.2, bad]])


@pytest.mark.parametrize("corr, msg", [
    (((1.0, 1.5), (1.5, 1.0)), r"\[-1, 1\]"),
    (((1.0, -1.2), (-1.2, 1.0)), r"\[-1, 1\]"),
    (((1.0, 0.3), (0.2, 1.0)), "symmetric"),
    (((1.0, 0.3, 0.1), (0.3, 1.0, 0.1), (0.1, 0.1, 1.0)), "2 x 2"),
    (((0.9, 0.3), (0.3, 1.0)), "diagonal"),
    ((("a", 0.3), (0.3, 1.0)), "numeric"),
])
def test_correlation_matrix_entries_are_validated(corr, msg):
    with pytest.raises(ValueError, match=msg):
        spec(corr=corr)


@pytest.mark.parametrize("field, value", [("steps", 2.5), ("steps", 0), ("steps", True), ("n_paths", 10.0),
                                          ("n_paths", -5), ("steps", np.nan)])
def test_pathspec_steps_and_paths_must_be_positive_integers(field, value):
    with pytest.raises(ValueError, match="positive integer"):
        spec(**{field: value})


def test_valid_specs_still_accepted():
    assert spec().steps == 10
    assert spec(steps=np.int64(5), n_paths=np.int64(10), corr=None).n_paths == 10
    assert spec(corr=((1.0, 1.0), (1.0, 1.0))).corr[0][1] == 1.0          # singular PSD still allowed


@pytest.mark.parametrize("bad", [np.inf, -np.inf], ids=["+inf", "-inf"])
def test_bootstrap_rejects_infinite_returns_and_bad_s0(bad):
    r = pd.DataFrame(np.random.default_rng(0).normal(0, 0.01, (50, 2)))
    r.iloc[7, 1] = bad
    with pytest.raises(ValueError, match="inf"):
        simulate_bootstrap(r, 5, 10, source="fixture")
    ok = r.replace([np.inf, -np.inf], 0.0)
    with pytest.raises(ValueError, match="finite"):
        simulate_bootstrap(ok, 5, 10, s0=(100.0, bad), source="fixture")
    with pytest.raises(ValueError, match="positive integer"):
        simulate_bootstrap(ok, 5.0, 10, source="fixture")


def test_bootstrap_still_drops_and_counts_nan_rows():
    r = pd.DataFrame(np.random.default_rng(0).normal(0, 0.01, (50, 2)))
    r.iloc[3, 0] = np.nan
    assert simulate_bootstrap(r, 5, 10, source="fixture").provenance["dropped_incomplete_rows"] == 1


# ---------------------------------------------------------------- 2. GARCH
@pytest.mark.parametrize("bad", BAD, ids=IDS)
def test_fit_garch_rejects_non_finite_returns(bad):
    r = simulate_garch(2e-6, 0.08, 0.9, 400, seed=1)
    r[123] = bad
    with pytest.raises(ValueError, match="finite"):
        fit_garch(r)
    with pytest.raises(ValueError, match="finite"):
        fit_garch(pd.Series(r))


@pytest.mark.parametrize("bad", BAD, ids=IDS)
def test_garch_starting_values_are_validated(bad):
    r = simulate_garch(2e-6, 0.08, 0.9, 300, seed=1)
    for starts in (((bad, 0.9),), ((0.05, bad),)):
        with pytest.raises(ValueError, match="invalid start"):
            fit_garch(r, starts=starts)


@pytest.mark.parametrize("starts, msg", [((), "at least one"), (((0.5, 0.6),), "invalid start"),
                                         (((-0.1, 0.5),), "invalid start"), ((0.1, 0.8), "pairs")])
def test_garch_starts_shape_and_constraints(starts, msg):
    with pytest.raises(ValueError, match=msg):
        fit_garch(simulate_garch(2e-6, 0.08, 0.9, 300, seed=1), starts=starts)


def test_garch_other_public_parameters():
    r = simulate_garch(2e-6, 0.08, 0.9, 300, seed=1)
    for kw in ({"min_obs": 0}, {"min_obs": 2.5}, {"demean": "yes"}):
        with pytest.raises(ValueError):
            fit_garch(r, **kw)
    fit = fit_garch(r, starts=((0.05, 0.9),))
    for h in (0, 2.5, np.nan, True):
        with pytest.raises(ValueError, match="positive integer"):
            garch_forecast(fit, h)
    assert len(garch_forecast(fit, np.int64(3))) == 3


@pytest.mark.parametrize("bad", BAD, ids=IDS)
@pytest.mark.parametrize("pos", range(5))
def test_garch_variance_and_loglik_reject_non_finite_inputs(pos, bad):
    args = [np.array([0.01, -0.02, 0.015]), 2e-6, 0.1, 0.85, 1e-4]
    if pos == 0:
        args[0] = np.array([0.01, bad, 0.015])
    else:
        args[pos] = bad
    with pytest.raises(ValueError, match="finite"):
        garch_variance(*args)
    with pytest.raises(ValueError, match="finite"):
        garch_loglik(*args)


def test_garch_loglik_keeps_minus_inf_for_finite_invalid_parameters():
    assert garch_loglik(np.array([0.01, -0.02]), -1e-6, 0.1, 0.85, -1.0) == -np.inf


@pytest.mark.parametrize("bad", BAD, ids=IDS)
@pytest.mark.parametrize("name", ["omega", "alpha", "beta", "mu"])
def test_simulate_garch_rejects_non_finite_parameters(name, bad):
    kw = {"omega": 2e-6, "alpha": 0.08, "beta": 0.9, "mu": 0.0}
    kw[name] = bad
    with pytest.raises(ValueError):
        simulate_garch(kw.pop("omega"), kw.pop("alpha"), kw.pop("beta"), 10, mu=kw.pop("mu"))


def test_simulate_garch_parameter_ranges():
    for args in ((0.0, 0.1, 0.8, 10), (1e-6, -0.1, 0.8, 10), (1e-6, 0.1, 0.8, 0), (1e-6, 0.1, 0.8, 2.5)):
        with pytest.raises(ValueError):
            simulate_garch(*args)
    with pytest.raises(ValueError):
        simulate_garch(1e-6, 0.1, 0.8, 10, burn=-1)


# ---------------------------------------------------------------- 3. VaR
@pytest.mark.parametrize("bad", BAD, ids=IDS)
def test_parametric_var_rejects_non_finite_mu_sigma_df_level(bad):
    with pytest.raises(ValueError, match="mu"):
        parametric_var(bad, 1.0)
    with pytest.raises(ValueError, match="sigma"):
        parametric_var(0.0, bad)
    with pytest.raises(ValueError, match="df"):
        parametric_var(0.0, 1.0, dist="t", df=bad)
    with pytest.raises(ValueError, match="level"):
        parametric_var(0.0, 1.0, level=bad)


@pytest.mark.parametrize("bad", BAD + [0.0, -10.0], ids=IDS + ["zero", "negative"])
def test_scale_horizon_rejects_invalid_periods(bad):
    with pytest.raises(ValueError, match="periods"):
        scale_horizon(parametric_var(0.0, 1.0), bad)


def test_scale_horizon_rejects_non_numeric_and_keeps_valid_scaling():
    for bad in ("10", None, [10]):
        with pytest.raises(ValueError):
            scale_horizon(parametric_var(0.0, 1.0), bad)
    assert scale_horizon(parametric_var(0.0, 1.0), 4).var == pytest.approx(2 * parametric_var(0.0, 1.0).var)


def test_pnl_based_estimates_still_ignore_non_finite_observations_but_need_two():
    pnl = np.array([1.0, -2.0, np.nan, 3.0, np.inf, -np.inf, -1.0])
    assert parametric_var_from_pnl(pnl).n == 4 and historical_var(pnl).n == 4
    with pytest.raises(ValueError, match="two finite"):
        parametric_var_from_pnl([np.nan, 1.0, np.inf])


# ---------------------------------------------------------------- 4. stress
@pytest.mark.parametrize("bad", BAD, ids=IDS)
def test_scenario_rejects_non_finite_shocks_and_days(bad):
    with pytest.raises(ValueError, match="price shock"):
        Scenario("s", {"NIFTY": bad})
    with pytest.raises(ValueError, match="vol shock"):
        Scenario("s", {}, {"*": bad})
    with pytest.raises(ValueError, match="days_forward"):
        Scenario("s", days_forward=bad)


def test_scenario_rejects_non_numeric_values_and_keeps_valid_ones():
    for kw in ({"price_shocks": {"X": "0.1"}}, {"vol_shocks": {"X": None}}, {"days_forward": "1"},
               {"price_shocks": {"X": True}}):
        with pytest.raises(ValueError):
            Scenario("s", **kw)
    sc = Scenario("ok", {"X": np.float64(-0.2)}, {"*": 0.05}, np.int64(2))
    assert sc.price_shocks["X"] == -0.2 and sc.days_forward == 2
