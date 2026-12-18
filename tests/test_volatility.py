"""Volatility models (T6): published worked examples, likelihood, recovery, forecasts, causality.

Worked examples are from J. Hull, *Options, Futures, and Other Derivatives* (chapter
"Estimating volatilities and correlations"): the EWMA update (lambda = 0.90, sigma = 1 %,
return 2 %) and the GARCH(1,1) update and long-run variance (omega = 0.000002, alpha = 0.13,
beta = 0.86)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fdsb.volatility import (
    ewma_variance, fit_garch, garch_forecast, garch_loglik, garch_variance, historical_vol, simulate_garch,
)
from fdsb.volatility.evaluation import evaluate_forecasts, rolling_forecasts


def test_hull_ewma_update():
    # sigma_{n-1} = 1 %, u_{n-1} = 2 %, lambda = 0.9 -> sigma_n^2 = 0.9 * 0.0001 + 0.1 * 0.0004 = 0.00013
    r = pd.Series([0.01, 0.02])                      # init on the first return (variance 0.0001)
    v = ewma_variance(r, lam=0.9, init_window=1)
    assert v.iloc[1] == pytest.approx(0.0001)
    nxt = 0.9 * v.iloc[1] + 0.1 * 0.02 ** 2
    assert nxt == pytest.approx(0.00013) and np.sqrt(nxt) == pytest.approx(0.0114, abs=5e-5)


def test_hull_garch_update_long_run_variance_and_forecast():
    omega, alpha, beta = 0.000002, 0.13, 0.86
    s2 = garch_variance([0.01, 0.0], omega, alpha, beta, 0.016 ** 2)        # sigma_{n-1} = 1.6 %, u_{n-1} = 1 %
    assert s2[1] == pytest.approx(0.00023516) and np.sqrt(s2[1]) == pytest.approx(0.0153, abs=5e-5)
    VL = omega / (1 - alpha - beta)
    assert VL == pytest.approx(0.0002) and np.sqrt(VL) == pytest.approx(0.01414, abs=1e-5)
    # forecast formula E[sigma^2_{n+t}] = V_L + (alpha + beta)^t (sigma^2_n - V_L) vs direct iteration
    from fdsb.volatility.garch import GarchFit
    fit = GarchFit(omega, alpha, beta, 0.0, 0.0, 2, True, alpha + beta, VL, {}, np.array([0.016 ** 2]), 0.01)
    f = garch_forecast(fit, 30)
    direct, e2 = [], 0.00023516
    for _ in range(30):
        direct.append(e2)
        e2 = omega + (alpha + beta) * e2                # E[eps^2] = sigma^2
    assert np.allclose(f, direct, rtol=1e-12)


def test_loglik_is_the_gaussian_sum():
    rng = np.random.default_rng(0)
    e = rng.standard_normal(50) * 0.01
    s2 = garch_variance(e, 1e-6, 0.1, 0.85, 1e-4)
    direct = sum(-0.5 * (np.log(2 * np.pi) + np.log(v) + x * x / v) for x, v in zip(e, s2))
    assert garch_loglik(e, 1e-6, 0.1, 0.85, 1e-4) == pytest.approx(direct, rel=1e-12)
    assert garch_loglik(e, -1e-6, 0.1, 0.85, -1.0) == -np.inf


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_garch_recovers_known_parameters(seed):
    r = simulate_garch(2e-6, 0.08, 0.90, 4000, seed=seed)
    f = fit_garch(r, demean=False)
    assert f.converged and not f.warnings
    for name, true in (("alpha", 0.08), ("beta", 0.90)):
        assert abs(getattr(f, name) - true) < 4 * f.se[name]
    assert f.omega == pytest.approx(2e-6, rel=0.5) and f.persistence < 1
    assert f.loglik == pytest.approx(garch_loglik(r, f.omega, f.alpha, f.beta, r.var()), rel=1e-12)


def test_garch_failure_cases_are_reported():
    short = simulate_garch(2e-6, 0.08, 0.90, 120, seed=4)
    assert any("only 120 returns" in w for w in fit_garch(short).warnings)
    rng = np.random.default_rng(5)
    iid = rng.standard_normal(3000) * 0.01                        # no volatility clustering: alpha -> 0 bound
    f = fit_garch(iid)
    assert f.alpha < 1e-3 and any("lower bound" in w for w in f.warnings)
    assert any("Hessian" in w for w in f.warnings) and np.isnan(f.se["alpha"])
    rng = np.random.default_rng(6)                                # a variance regime break -> spurious IGARCH
    brk = np.concatenate([rng.standard_normal(2000) * 0.005, rng.standard_normal(2000) * 0.015])
    g = fit_garch(brk)
    assert g.persistence >= 0.999 and any("near-integrated" in w for w in g.warnings)
    with pytest.raises(ValueError):
        fit_garch(np.zeros(100))
    with pytest.raises(ValueError):
        simulate_garch(1e-6, 0.2, 0.8, 10)


def test_historical_vol_and_ewma_causality():
    r = pd.Series(np.random.default_rng(7).standard_normal(300) * 0.01)
    assert historical_vol(r, None, 252) == pytest.approx(r.std(ddof=1) * np.sqrt(252))
    hv = historical_vol(r, 20, 252)
    assert hv.iloc[19] == pytest.approx(r.iloc[:20].std(ddof=1) * np.sqrt(252)) and np.isnan(hv.iloc[18])
    v = ewma_variance(r, 0.94, 30)
    changed = r.copy()
    changed.iloc[200:] = 0.5                                      # change the future only
    assert np.allclose(ewma_variance(changed, 0.94, 30).iloc[:201], v.iloc[:201], equal_nan=True)


def test_rolling_forecasts_are_causal_and_evaluated():
    r = pd.Series(simulate_garch(2e-6, 0.1, 0.85, 1500, seed=8))
    tab = rolling_forecasts(r, start=1000, refit_every=250)
    changed = r.copy()
    changed.iloc[1200:] *= 10                                      # future returns must not move earlier forecasts
    tab2 = rolling_forecasts(changed, start=1000, refit_every=250)
    pd.testing.assert_frame_equal(tab.iloc[:200].drop(columns="realised_sq"), tab2.iloc[:200].drop(columns="realised_sq"))
    ev = evaluate_forecasts(tab)
    assert set(ev.index) == {"historical", "ewma", "garch"} and (ev["n"] == 500).all()
    assert ev.loc["garch", "qlike"] < ev.loc["historical", "qlike"]   # true model on its own data (sanity, not a claim)


@pytest.mark.skipif(not Path("data/raw/futures_close.csv").exists(), reason="daily data snapshot missing")
def test_garch_on_real_public_daily_returns():
    px = pd.read_csv("data/raw/futures_close.csv", index_col=0, parse_dates=True)["ES=F"].dropna()
    f = fit_garch(np.log(px).diff().dropna())
    assert f.converged and 0.85 < f.persistence < 1 and f.alpha > 0.03
