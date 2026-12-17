import numpy as np
import pandas as pd
import pytest

from fdsb.contracts import get_contract
from fdsb.engine import Backtester, SimulatedExecution
from fdsb.engine.events import FillEvent
from fdsb.engine.portfolio import Portfolio
from fdsb.options import black76
from fdsb.rolls import synthetic_term_structure, roll_schedule, continuous_series
from fdsb.strategies import TimeSeriesMomentum, DonchianBreakout
from fdsb.microstructure.ticks import generate_ticks
from fdsb.microstructure.tick_backtest import run_imbalance_strategy
from fdsb.microstructure.bars import tick_bars, volume_bars


def make_bars(symbols=("ES=F", "GC=F"), n=600, seed=0, prices=None):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    if prices is None:
        prices = pd.DataFrame(
            {s: 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))) for s in symbols}, idx)
    open_ = prices.shift(1).fillna(prices)
    return {
        "open": open_, "close": prices,
        "high": np.maximum(open_, prices) * 1.002, "low": np.minimum(open_, prices) * 0.998,
        "volume": pd.DataFrame(1e5, prices.index, prices.columns),
    }


class FixedTargets:
    """Hold a constant number of contracts from bar ``start``."""

    def __init__(self, targets, start=0):
        self.targets, self.start = targets, start

    def on_bar(self, i, ts, bars, pf):
        return self.targets if i >= self.start else None


# ------------------------------------------------------------------ contracts
def test_contract_tick_value():
    assert get_contract("ES=F").tick_value == pytest.approx(12.5)
    assert get_contract("CL=F").tick_value == pytest.approx(10.0)
    assert get_contract("ZN=F").tick_value == pytest.approx(15.625)


# ------------------------------------------------------------------ engine
def test_portfolio_pnl_in_dollars_and_negative_prices():
    pf = Portfolio(["CL=F"], 1_000_000)
    pf.mark_to_market(np.array([20.0]))
    pf.on_fill(FillEvent(None, "CL=F", 2, 20.0, commission=0.0, slippage_cost=0.0))
    pf.mark_to_market(np.array([-37.63]))      # 20-Apr-2020
    assert pf.equity == pytest.approx(1_000_000 + 2 * (-37.63 - 20.0) * 1000)


def test_fills_happen_next_open_with_costs():
    bars = make_bars(("ES=F",), n=50)
    ex = SimulatedExecution(slippage_ticks=1, impact_coef=0.0)
    res = Backtester(bars, FixedTargets({"ES=F": 3}, start=10), initial_capital=1e7,
                     execution=ex, max_margin_to_equity=1.0).run()
    trade = res.trades.iloc[0]
    assert trade["date"] == bars["close"].index[11]                  # next bar
    assert trade["price"] == pytest.approx(bars["open"]["ES=F"].iloc[11] + 0.25)
    assert trade["commission"] == pytest.approx(3 * 2.0)


def test_equity_matches_manual_mark_to_market():
    bars = make_bars(("ES=F",), n=40)
    ex = SimulatedExecution(slippage_ticks=0, impact_coef=0.0)
    res = Backtester(bars, FixedTargets({"ES=F": 1}, start=0), initial_capital=1e7,
                     execution=ex, max_margin_to_equity=1.0).run()
    close, open_ = bars["close"]["ES=F"], bars["open"]["ES=F"]
    expected = 1e7 - 2.0 + (close.iloc[-1] - open_.iloc[1]) * 50
    assert res.equity.iloc[-1] == pytest.approx(expected)


def test_margin_cap_scales_positions():
    bars = make_bars(("ES=F",), n=30)
    res = Backtester(bars, FixedTargets({"ES=F": 1000}), initial_capital=1e6,
                     max_margin_to_equity=0.5).run()
    assert res.positions["ES=F"].max() * 15_000 <= 0.5 * res.equity.max() + 15_000


# ------------------------------------------------------------------ strategies
@pytest.mark.parametrize("strategy", [TimeSeriesMomentum(), DonchianBreakout()])
def test_signals_are_causal(strategy):
    """Signal at bar i must not change when future data is removed."""
    bars = make_bars(n=700, seed=3)
    full = strategy.forecast(bars)
    for i in (400, 550, 699):
        cut = {k: v.iloc[: i + 1] for k, v in bars.items()}
        partial = strategy.forecast(cut)
        pd.testing.assert_series_equal(full.iloc[i], partial.iloc[i], check_names=False)


def test_trend_profits_on_trending_market():
    n = 800
    idx = pd.bdate_range("2018-01-01", periods=n)
    rng = np.random.default_rng(9)
    trend = pd.DataFrame({"ES=F": 3000 + np.cumsum(2 + rng.normal(0, 15, n))}, idx)
    res = Backtester(make_bars(prices=trend), TimeSeriesMomentum()).run()
    assert res.equity.iloc[-1] > res.equity.iloc[0]


# ------------------------------------------------------------------ options
def test_put_call_parity():
    F, K, T, s, r = 100.0, 95.0, 0.5, 0.25, 0.03
    c = black76.price(F, K, T, s, r, "call")
    p = black76.price(F, K, T, s, r, "put")
    assert c - p == pytest.approx(np.exp(-r * T) * (F - K))


def test_implied_vol_roundtrip():
    px = black76.price(5000, 5100, 30 / 365, 0.18, 0.0, "call")
    assert black76.implied_vol(px, 5000, 5100, 30 / 365) == pytest.approx(0.18, abs=1e-8)


def test_greeks_match_finite_differences():
    F, K, T, s = 100.0, 100.0, 0.25, 0.2
    g = black76.greeks(F, K, T, s)
    h = 1e-3
    up, dn = black76.price(F + h, K, T, s), black76.price(F - h, K, T, s)
    mid = black76.price(F, K, T, s)
    assert g["delta"] == pytest.approx((up - dn) / (2 * h), rel=1e-5)
    assert g["gamma"] == pytest.approx((up - 2 * mid + dn) / h**2, rel=1e-3)
    vega_fd = (black76.price(F, K, T, s + h) - black76.price(F, K, T, s - h)) / (2 * h)
    assert g["vega"] == pytest.approx(vega_fd, rel=1e-5)


def test_atm_straddle_delta_near_zero():
    assert abs(black76.straddle(100, 100, 0.1, 0.2)["delta"]) < 0.05


# ------------------------------------------------------------------ rolls
def test_backadjusted_series_reproduces_rolled_pnl():
    spot, chain, expiries, _ = synthetic_term_structure(n_days=400, seed=4)
    held, _ = roll_schedule(expiries, chain.index, days_before=5)
    back = continuous_series(chain, held, "backadjust")
    true_pnl = sum(chain[c].diff().where(held.shift(1) == c).fillna(0) for c in chain.columns).sum()
    assert back.iloc[-1] - back.iloc[0] == pytest.approx(true_pnl, rel=1e-9)


def test_ratio_adjusted_returns_match_held_contract():
    _, chain, expiries, _ = synthetic_term_structure(n_days=300, seed=5)
    held, _ = roll_schedule(expiries, chain.index)
    ratio = continuous_series(chain, held, "ratio")
    i = 100
    c = held.iloc[i]
    assert ratio.iloc[i] / ratio.iloc[i - 1] == pytest.approx(chain[c].iloc[i] / chain[c].iloc[i - 1])


# ------------------------------------------------------------------ ticks
@pytest.fixture(scope="module")
def ticks():
    return generate_ticks(n_days=1, seed=1)


def test_tick_data_is_consistent(ticks):
    assert (ticks["ask"] > ticks["bid"]).all()
    assert ticks["timestamp"].is_monotonic_increasing
    trades = ticks[ticks["trade_size"] > 0]
    assert trades["trade_price"].isin(pd.concat([trades["bid"], trades["ask"]])).all()


def test_latency_does_not_improve_edge(ticks):
    _, fast = run_imbalance_strategy(ticks, latency_ms=0)
    _, slow = run_imbalance_strategy(ticks, latency_ms=2000)
    assert fast["avg_gross_ticks"] > slow["avg_gross_ticks"]


def test_activity_bars_partition_trades(ticks):
    total = ticks["trade_size"].sum()
    assert tick_bars(ticks, 200)["volume"].sum() == total
    assert volume_bars(ticks, 500)["volume"].sum() == total
