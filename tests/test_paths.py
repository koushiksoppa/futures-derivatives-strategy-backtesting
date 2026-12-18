"""Price-path simulation, calibration, convergence and validation (T6).

Statistical tests use fixed seeds (deterministic) and loose, documented tolerances:
they check that estimates are statistically consistent with the model, not exact."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fdsb.simulation.bootstrap import stationary_indices, stationary_indices_vectorized
from fdsb.simulation.calibration import calibrate_gbm
from fdsb.simulation.convergence import batch_means_se, quantile_ci, running_estimate, seed_stability
from fdsb.simulation.paths import (
    BLOCK, MeasureError, PathSpec, correlation_root, require_measure, risk_neutral_spec, simulate_bootstrap,
    simulate_gbm,
)
from fdsb.simulation.validation import validate_bootstrap, validate_gbm

CORR = ((1.0, 0.6, -0.2), (0.6, 1.0, 0.1), (-0.2, 0.1, 1.0))


def spec(**kw):
    base = dict(names=("A", "B", "C"), s0=(100.0, 50.0, 2000.0), vol=(0.2, 0.35, 0.1), drift=(0.05, 0.1, -0.02),
                horizon_years=0.5, steps=10, n_paths=30_000, measure="P", corr=CORR, seed=11,
                drift_source="test fixture")
    base.update(kw)
    return PathSpec(**base)


# ------------------------------------------------------------------ GBM
def test_gbm_matches_its_model():
    rep = validate_gbm(simulate_gbm(spec()))
    assert rep["passed"].all(), rep[~rep["passed"]]
    assert set(rep["test"]) >= {"log-return mean", "log-return variance", "normality (KS)", "E[S_T]", "correlation"}


def test_gbm_reproducible_chunk_independent_and_seed_sensitive():
    a = simulate_gbm(spec(n_paths=2_500))
    b = simulate_gbm(spec(n_paths=2_500))
    assert np.array_equal(a.terminal, b.terminal)
    c = simulate_gbm(spec(n_paths=2_500, seed=12))
    assert not np.array_equal(a.terminal, c.terminal)
    full = simulate_gbm(spec(n_paths=2_500), keep_paths=True)
    assert np.allclose(full.paths[:, -1, :], a.terminal, rtol=1e-12)        # same draws with / without paths
    first = simulate_gbm(spec(n_paths=BLOCK))                               # blocks do not depend on the total
    assert np.array_equal(first.terminal, a.terminal[:BLOCK])


def test_antithetic_and_zero_vol():
    ps = simulate_gbm(spec(antithetic=True, n_paths=20_000))
    assert validate_gbm(ps)["passed"].all()
    det = simulate_gbm(spec(vol=(0.0, 0.0, 0.0), corr=None, n_paths=10))
    assert np.allclose(det.terminal, np.array([100.0, 50.0, 2000.0]) * np.exp(np.array([0.05, 0.1, -0.02]) * 0.5))
    with pytest.raises(ValueError, match="even"):
        spec(antithetic=True, n_paths=11)


def test_correlation_matrix_checks():
    with pytest.raises(ValueError, match="positive semi-definite"):
        correlation_root([[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1]])
    with pytest.raises(ValueError, match="symmetric"):
        correlation_root([[1, 0.5], [0.4, 1]])
    with pytest.raises(ValueError, match="ones on the diagonal"):
        correlation_root([[1, 0.5], [0.5, 2]])
    A = correlation_root([[1, 1], [1, 1]])                       # singular but valid: perfectly correlated
    assert np.allclose(A @ A.T, [[1, 1], [1, 1]])
    ps = simulate_gbm(PathSpec(("X", "Y"), (100.0, 100.0), (0.2, 0.2), (0.0, 0.0), 1.0, 5, 200, "P",
                               ((1.0, 1.0), (1.0, 1.0)), drift_source="fixture"))
    assert np.allclose(ps.terminal[:, 0], ps.terminal[:, 1])


def test_measures_are_kept_apart():
    q = risk_neutral_spec(("F",), (100.0,), (0.2,), 0.06, 0.25, 1, 100)
    assert q.measure == "Q" and q.drift == (0.0,) and "martingale" in q.drift_source
    qs = risk_neutral_spec(("S",), (100.0,), (0.2,), 0.06, 0.25, 1, 100, underlying="spot", carry=(0.01,))
    assert qs.drift == pytest.approx((0.05,))
    pq = simulate_gbm(q)
    require_measure(pq, "Q", "option valuation")
    with pytest.raises(MeasureError, match="risk-neutral"):
        require_measure(pq, "P", "VaR")
    with pytest.raises(ValueError, match="drift_source"):
        PathSpec(("A",), (1.0,), (0.1,), (0.0,), 1.0, 1, 10, "P")
    with pytest.raises(ValueError, match="measure"):
        spec(measure="R")


def test_reducers_and_memory_guard():
    ps = simulate_gbm(spec(n_paths=3_000), reducers={"min_A": lambda b: b[:, :, 0].min(axis=1)})
    full = simulate_gbm(spec(n_paths=3_000), keep_paths=True)
    assert np.allclose(ps.reduced["min_A"], full.paths[:, :, 0].min(axis=1))
    with pytest.raises(MemoryError, match="GiB"):
        simulate_gbm(spec(n_paths=100_000, steps=252), keep_paths=True, max_path_bytes=10_000_000)


# ------------------------------------------------------------------ bootstrap
def test_vectorized_stationary_indices_are_identical():
    for seed in range(30):
        for n, L in ((1, 1), (7, 3), (500, 8), (4000, 16), (60, 1.5)):
            assert np.array_equal(stationary_indices(n, L, np.random.default_rng(seed)),
                                  stationary_indices_vectorized(n, L, np.random.default_rng(seed)))


def returns_fixture(n=800, seed=3):
    rng = np.random.default_rng(seed)
    x = rng.multivariate_normal([0.0004, 0.0002], [[1e-4, 4e-5], [4e-5, 2.25e-4]], n)
    return pd.DataFrame(x, columns=["A", "B"], index=pd.bdate_range("2020-01-01", periods=n))


def test_bootstrap_paths_are_real_world_reproducible_and_unbiased():
    r = returns_fixture()
    ps = simulate_bootstrap(r, 20, 20_000, seed=5, source="fixture")
    assert ps.measure == "P" and ps.provenance["dropped_incomplete_rows"] == 0
    assert validate_bootstrap(ps, r)["passed"].all()
    again = simulate_bootstrap(r, 20, 20_000, seed=5, source="fixture")
    assert np.array_equal(ps.terminal, again.terminal)
    # rows are resampled together: the i.i.d. bootstrap reproduces the daily correlation. (Block
    # bootstraps reproduce the sample's lead-lag structure, so multi-day correlations differ.)
    iid = simulate_bootstrap(r, 20, 20_000, seed=5, block="iid", source="fixture")
    assert np.corrcoef(iid.log_returns().T)[0, 1] == pytest.approx(np.corrcoef(r.to_numpy().T)[0, 1], abs=0.03)
    gaps = r.copy()
    gaps.iloc[5, 1] = np.nan
    assert simulate_bootstrap(gaps, 5, 10, source="fixture").provenance["dropped_incomplete_rows"] == 1
    with pytest.raises(ValueError, match="source"):
        simulate_bootstrap(r, 5, 10)


def test_block_bootstrap_keeps_volatility_clustering():
    rng = np.random.default_rng(9)
    vol = np.repeat(rng.choice([0.005, 0.03], 40), 25)                 # long calm / turbulent regimes
    r = pd.DataFrame({"A": rng.standard_normal(1000) * vol})
    def abs_autocorr(b):
        x = np.abs(np.diff(np.log(b[:, :, 0]), axis=1))
        return np.array([np.corrcoef(row[:-1], row[1:])[0, 1] for row in x])
    blk = simulate_bootstrap(r, 200, 300, seed=1, block="stationary", block_len=50, source="fixture",
                             reducers={"ac": abs_autocorr})
    iid = simulate_bootstrap(r, 200, 300, seed=1, block="iid", source="fixture", reducers={"ac": abs_autocorr})
    assert blk.reduced["ac"].mean() > 0.2 and abs(iid.reduced["ac"].mean()) < 0.05


# ------------------------------------------------------------------ calibration
def test_calibration_recovers_parameters_and_records_provenance():
    truth = spec(n_paths=1, steps=5000, horizon_years=5000 / 252, seed=4)
    path = simulate_gbm(truth, keep_paths=True).paths[0]
    prices = pd.DataFrame(path, columns=["A", "B", "C"], index=pd.bdate_range("2000-01-03", periods=5001))
    cal = calibrate_gbm(prices, 252, "synthetic", "simulated GBM fixture")
    assert cal.sigma == pytest.approx((0.2, 0.35, 0.1), rel=0.04)
    assert np.asarray(cal.corr)[0, 1] == pytest.approx(0.6, abs=0.03)
    assert all(abs(m - t) < 4 * se for m, t, se in zip(cal.mu, (0.05, 0.1, -0.02), cal.mu_se))   # drift: wide SE
    assert "5000 synthetic observations" in cal.describe()
    sp = cal.to_spec(prices.iloc[-1], 0.25, 5, 100)
    assert sp.measure == "P" and "synthetic" in sp.drift_source
    with pytest.raises(ValueError):
        calibrate_gbm(prices * -1, 252, "synthetic", "x")


@pytest.mark.skipif(not Path("data/raw/futures_close.csv").exists(), reason="daily data snapshot missing")
def test_calibration_on_real_public_daily_data():
    px = pd.read_csv("data/raw/futures_close.csv", index_col=0, parse_dates=True)[["ES=F", "GC=F"]]
    cal = calibrate_gbm(px, 252, "actual", "Yahoo Finance daily closes (continuous, not roll-adjusted)")
    assert 0.05 < cal.sigma[0] < 0.6 and 0.05 < cal.sigma[1] < 0.6 and cal.n_obs > 3000
    assert cal.data_class == "actual"


# ------------------------------------------------------------------ convergence
def test_convergence_diagnostics():
    x = np.random.default_rng(1).standard_normal(100_000)
    run = running_estimate(x, [100, 400, 1_600, 6_400, 25_600, 100_000])
    ratio = run["se"].iloc[:-1].to_numpy() / run["se"].iloc[1:].to_numpy()
    assert np.all(np.abs(ratio[:4] - 2) < 0.3)                      # 4x paths -> ~half the error
    assert (run["ci_low"] <= 0).iloc[-1] and (run["ci_high"] >= 0).iloc[-1]
    est, lo, hi = quantile_ci(x, 0.01)
    assert lo < -2.326 < hi and lo < est < hi
    assert batch_means_se(x) == pytest.approx(1 / np.sqrt(len(x)), rel=0.4)
    st = seed_stability(lambda s, n: np.random.default_rng(s).standard_normal(n).mean(), range(20), [100, 10_000])
    assert st["std_across_seeds"].iloc[1] < st["std_across_seeds"].iloc[0] / 5
