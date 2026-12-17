"""Monte Carlo, bootstrap and metric tests with known answers."""

import numpy as np
import pandas as pd
import pytest

from fdsb.analytics import metrics as M
from fdsb.simulation.bootstrap import (
    moving_block_indices, stationary_indices, resample, bootstrap_metrics, compare_methods,
)
from fdsb.simulation.monte_carlo import trade_sequence_mc, equity_drawdowns, gamblers_ruin_probability


# ------------------------------------------------------------------ 10. reproducibility
def test_monte_carlo_is_reproducible():
    pnl = np.array([120.0, -80, 45, -30, 200, -150, 60])
    a = trade_sequence_mc(pnl, 10_000, n_sims=500, seed=42)
    b = trade_sequence_mc(pnl, 10_000, n_sims=500, seed=42)
    c = trade_sequence_mc(pnl, 10_000, n_sims=500, seed=43)
    assert np.array_equal(a.paths, b.paths)
    assert not np.array_equal(a.paths, c.paths)


def test_shuffle_preserves_terminal_value():
    pnl = np.array([120.0, -80, 45, -30, 200, -150, 60])
    res = trade_sequence_mc(pnl, 10_000, n_sims=300, method="shuffle", seed=1)
    assert np.allclose(res.terminal, 10_000 + pnl.sum())
    assert res.max_drawdown.min() < res.max_drawdown.max()          # order matters for drawdown


# ------------------------------------------------------------------ 11. bootstrap sampling
def test_block_indices_shape_range_and_contiguity():
    rng = np.random.default_rng(0)
    idx = moving_block_indices(100, 10, rng)
    assert len(idx) == 100 and idx.min() >= 0 and idx.max() < 100
    assert (np.diff(idx.reshape(10, 10), axis=1) == 1).all()        # each block is consecutive
    s = stationary_indices(100, 8, np.random.default_rng(1))
    assert len(s) == 100 and s.min() >= 0 and s.max() < 100


def test_bootstrap_reproducible():
    r = np.random.default_rng(3).normal(0, 0.01, 300)
    a = list(resample(r, "moving", 10, 5, seed=9))
    b = list(resample(r, "moving", 10, 5, seed=9))
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_block_bootstrap_preserves_autocorrelation():
    rng = np.random.default_rng(5)
    x = np.zeros(4000)
    for t in range(1, len(x)):
        x[t] = 0.6 * x[t - 1] + rng.normal()
    ac = lambda s: np.corrcoef(s[:-1], s[1:])[0, 1]  # noqa: E731
    iid = np.mean([ac(s) for s in resample(x, "iid", n_boot=30, seed=1)])
    blk = np.mean([ac(s) for s in resample(x, "stationary", 50, n_boot=30, seed=1)])
    assert abs(iid) < 0.05
    assert blk == pytest.approx(0.6, abs=0.06)


def test_bootstrap_ci_contains_estimate_and_block_widens_ci():
    rng = np.random.default_rng(8)
    x = np.zeros(1500)
    for t in range(1, len(x)):
        x[t] = 0.5 * x[t - 1] + rng.normal(0.0005, 0.01)
    tbl = bootstrap_metrics(x, {"mean": np.mean}, "moving", 30, n_boot=400, seed=2)
    lo, hi = tbl.filter(like="ci_").iloc[0]
    assert lo < tbl.loc["mean", "estimate"] < hi
    cmp = compare_methods(x, np.mean, block_lens=(30,), n_boot=400)
    # positive autocorrelation: i.i.d. resampling understates uncertainty of the mean
    assert cmp.loc["moving (L=30)", "ci_width"] > 1.3 * cmp.loc["iid", "ci_width"]


# ------------------------------------------------------------------ 12. drawdowns
def test_drawdown_calculations():
    assert M.max_drawdown([0.10, -0.50, 0.20]) == pytest.approx(-0.5)
    assert M.max_drawdown_from_equity([100, 120, 90, 130, 65]) == pytest.approx(-0.5)
    paths = np.array([[100, 110, 99, 120], [100, 90, 80, 85]], dtype=float)
    dd, dd_pct = equity_drawdowns(paths)
    assert list(dd) == [-11, -20]
    assert dd_pct == pytest.approx([-0.1, -0.2])


# ------------------------------------------------------------------ 13. risk of ruin
def test_risk_of_ruin_matches_gamblers_ruin():
    pnl = np.array([1.0] * 6 + [-1.0] * 4)          # p(win) = 0.6
    res = trade_sequence_mc(pnl, initial_capital=5, n_sims=6000, n_trades=1500, ruin_level=0, seed=7)
    theory = gamblers_ruin_probability(0.6, 5)       # (0.4/0.6)^5 = 0.1317
    assert theory == pytest.approx((2 / 3) ** 5)
    assert res.ruined.mean() == pytest.approx(theory, abs=0.015)


def test_risk_of_ruin_edge_cases():
    assert trade_sequence_mc([-1.0], 10, n_sims=50, n_trades=20, ruin_level=0).ruined.all()
    assert not trade_sequence_mc([1.0], 10, n_sims=50, n_trades=20, ruin_level=0).ruined.any()
    assert gamblers_ruin_probability(0.5, 3, 10) == pytest.approx(0.7)
    assert M.risk_of_ruin([-5.0, -5.0], 10, n_sims=100) == 1.0


# ------------------------------------------------------------------ 14. metrics
def test_metric_correctness():
    r = np.array([0.01, -0.02, 0.03, 0.0])
    assert M.cagr([0.001] * 252) == pytest.approx(1.001**252 - 1)
    assert M.sharpe_ratio(r, periods_per_year=252) == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(252))
    dd = np.sqrt(np.mean(np.minimum(r, 0) ** 2))
    assert M.sortino_ratio(r) == pytest.approx(r.mean() / dd * np.sqrt(252))
    assert M.annualized_volatility(r, 12) == pytest.approx(r.std(ddof=1) * np.sqrt(12))
    assert M.win_rate([10, -5, 5, -5]) == 0.5
    assert M.profit_factor([10, -5, 5, -5]) == pytest.approx(1.5)
    x = np.arange(1, 101) / -1000.0                  # losses -0.001 .. -0.1
    assert M.value_at_risk(x, 0.99) == pytest.approx(-np.quantile(x, 0.01))
    assert M.conditional_var(x, 0.95) == pytest.approx(np.mean([0.096, 0.097, 0.098, 0.099, 0.1]), abs=1e-3)
    assert M.calmar_ratio([0.1, -0.5, 0.2], 3) == pytest.approx(M.cagr([0.1, -0.5, 0.2], 3) / 0.5)


def test_summary_unchanged_for_existing_reports():
    idx = pd.bdate_range("2020-01-01", periods=300)
    r = pd.Series(np.random.default_rng(0).normal(0.0004, 0.01, 300), idx)
    s = M.summary(r)
    assert s["Sharpe"] == pytest.approx(M.sharpe_ratio(r.to_numpy()))
    assert s["Max Drawdown"] == pytest.approx(M.drawdown(r).min())
