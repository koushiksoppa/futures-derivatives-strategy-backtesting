"""Trading core: candles, costs, risk, orders, strategies, candle backtester, evaluation."""

import numpy as np
import pandas as pd
import pytest

from fdsb.trading.backtest import BacktestConfig, CandleBacktester
from fdsb.trading.candles import make_candles, validate_candles
from fdsb.trading.costs import ZerodhaFuturesCharges, PerContractCharges
from fdsb.trading.evaluation import evaluate_strategy, trade_stats
from fdsb.trading.instrument import FuturesContract
from fdsb.trading.orders import Order, OrderType, OrderStatus
from fdsb.trading.risk import RiskManager, RiskLimits, RiskState, atr_position_size, vol_target_lots
from fdsb.trading.strategy import (BarStrategy, Signal, MovingAverageCrossover, TimeSeriesMomentum,
                                   MeanReversion, VWAPReversion, DepthImbalance, DataRequirementError)

DAY = 86_400_000_000_000
T0 = pd.Timestamp("2024-01-01", tz="UTC").value
C1 = FuturesContract("TEST", "X", "TEST", None, lot_size=10, tick_size=0.5, multiplier=2.0, currency="USD")
FREE = PerContractCharges(0.0, 0.0)


def bars_from(closes, opens=None, highs=None, lows=None, volume=1e9, start=T0, step=DAY, **extra):
    closes = np.asarray(closes, float)
    opens = closes if opens is None else np.asarray(opens, float)
    highs = np.maximum(opens, closes) if highs is None else np.asarray(highs, float)
    lows = np.minimum(opens, closes) if lows is None else np.asarray(lows, float)
    df = pd.DataFrame({"ts_event": start + step * np.arange(len(closes)), "open": opens, "high": highs,
                       "low": lows, "close": closes, "volume": volume, **extra})
    return make_candles(df, instrument="TEST", exchange="TEST", interval="day", source="unit", synthetic=True)


class Scripted(BarStrategy):
    """Returns a fixed list of signals (None = keep)."""
    name = "scripted"
    warmup = 0

    def __init__(self, signals):
        self.signals = signals

    def on_bar(self, i):
        return self.signals[i] if i < len(self.signals) else None


def run(bars, signals, cfg=None, risk=None, costs=FREE, contract=C1):
    cfg = cfg or BacktestConfig(initial_capital=1_000_000, sizing="fixed", fixed_lots=1,
                                slippage_ticks=0, spread_ticks=0, max_participation=None)
    return CandleBacktester(bars, Scripted(signals), contract, costs, cfg, risk).run()


# ===================================================================== candles
def test_validate_candles_detects_and_flags():
    b = bars_from([10, 11, 12, 13])
    dup = b.iloc[[1]]
    bad = b.iloc[[2]].assign(high=5.0)                            # high below close
    neg = b.iloc[[3]].assign(ts_event=T0 + 10 * DAY, volume=-5.0)
    nots = b.iloc[[0]].assign(ts_event=np.nan)
    df = pd.concat([b.iloc[[3]], b.iloc[[0, 1, 2]], dup, bad, neg, nots], ignore_index=True)
    out, rep = validate_candles(df)
    assert (rep.duplicates, rep.invalid_timestamps, rep.negative_volume) == (2, 1, 1)
    assert rep.out_of_order >= 1
    assert out["ts_event"].is_monotonic_increasing and len(out) == 4
    assert rep.ohlc_inconsistent == 0          # the inconsistent copy was a duplicate timestamp, dropped first


def test_ohlc_inconsistency_and_session_and_missing_bars():
    step = 5 * 60 * 1_000_000_000
    b = bars_from([10, 11, 12, 13, 14], step=step)
    b.loc[1, "high"] = 9.0
    b = b.drop(index=3)                                         # bar 3 missing from the source
    out, rep = validate_candles(b, session=lambda ts: np.asarray(ts) < T0 + 4 * step, expected_freq="5min")
    assert rep.ohlc_inconsistent == 1 and len(out) == 3
    assert rep.outside_session == 1 and "outside_session" in out["data_quality"].iloc[-1]
    assert rep.missing_bars == 2      # bar 3 absent + bar 1 dropped as invalid: both gaps reported, none filled


# ===================================================================== costs
def test_zerodha_futures_charges_exact():
    z = ZerodhaFuturesCharges()
    buy = z.order_cost(+1, 1_000_000.0)            # Rs 10 lakh turnover
    assert buy["brokerage"] == 20.0                # min(0.03% = 300, 20)
    assert buy["stt"] == 0.0 and buy["stamp"] == pytest.approx(20.0)
    assert buy["exchange_txn"] == pytest.approx(18.3) and buy["sebi"] == pytest.approx(1.0)
    assert buy["gst"] == pytest.approx(0.18 * (20 + 1.0 + 18.3))
    sell = z.order_cost(-1, 1_000_000.0)
    assert sell["stt"] == pytest.approx(500.0) and sell["stamp"] == 0.0
    small = z.order_cost(+1, 10_000.0)
    assert small["brokerage"] == pytest.approx(3.0)    # 0.03% below the Rs 20 cap
    nifty = FuturesContract("N", "NIFTY", "NFO", None, 65, 0.05, 1.0, "INR")
    assert z(-1, 2, 25_000.0, nifty) == pytest.approx(z.order_cost(-1, 2 * 65 * 25_000.0)["total"])


# ===================================================================== risk
def test_risk_limits_and_kill_switch():
    rm = RiskManager(RiskLimits(max_position_lots=3, max_order_lots=2, max_gross_exposure=2.0,
                                margin_rate=0.1, max_margin_utilisation=0.5, max_daily_loss=1000))
    s = RiskState(equity=100_000, position_lots=0, price=1000, day_start_equity=100_000, peak_equity=100_000)
    assert rm.check(1, 3, s, C1) == (False, "max_order_lots")
    assert rm.check(1, 2, s, C1)[0]                                          # 2*10*2*1000 = 40k = 0.4x
    s2 = RiskState(100_000, 2, 1000, 100_000, 100_000)
    assert rm.check(1, 2, s2, C1) == (False, "max_position_lots")
    s3 = RiskState(100_000, 0, 12_000, 100_000, 100_000)                     # 1 lot = 240k = 2.4x equity
    assert rm.check(1, 1, s3, C1) == (False, "max_gross_exposure")
    rm.update(RiskState(98_900, 1, 1000, 100_000, 100_000))
    assert rm.killed and rm.kill_reason == "max_daily_loss"
    assert rm.check(1, 1, RiskState(98_900, 1, 1000, 100_000, 100_000), C1)[1].startswith("kill_switch")
    assert rm.check(-1, 1, RiskState(98_900, 1, 1000, 100_000, 100_000), C1) == (True, "")   # reducing ok
    assert rm.rejections["max_order_lots"] == 1


def test_sizing_helpers():
    assert atr_position_size(1_000_000, 0.01, atr=5, stop_atr_mult=2, contract=C1) == 50   # 10k / (2*5*10*2)
    assert vol_target_lots(1_000_000, 0.1, 0.2, 1000, C1, max_lots=3) == 3
    assert atr_position_size(1e6, 0.01, np.nan, 2, C1) == 0


def test_order_validation_and_fills():
    assert Order("X", 0, 1).validate() and Order("X", 1, 0).validate()
    assert Order("X", 1, 1, OrderType.LIMIT).validate()
    o = Order("X", 1, 4)
    o.apply_fill(1, 100)
    assert o.status == OrderStatus.PARTIALLY_FILLED and o.remaining == 3
    o.apply_fill(3, 104)
    assert o.status == OrderStatus.FILLED and o.avg_fill_price == pytest.approx(103)


# ===================================================================== strategies
def _rand_bars(n=400, seed=0, volume=True):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.002, n))
    h = np.maximum(o, c) * (1 + abs(rng.normal(0, 0.003, n)))
    l = np.minimum(o, c) * (1 - abs(rng.normal(0, 0.003, n)))
    return bars_from(c, o, h, l, volume=rng.integers(100, 1000, n).astype(float) if volume else 0.0,
                     step=5 * 60 * 1_000_000_000)


@pytest.mark.parametrize("strategy", [MovingAverageCrossover(10, 50), TimeSeriesMomentum(30), MeanReversion(20, 1.5),
                                      VWAPReversion(2.0, 20)])
def test_strategies_are_causal(strategy):
    """Signal at bar i must not change when later bars are removed."""
    bars = _rand_bars()
    strategy.prepare(bars)
    full = [strategy.on_bar(i) for i in range(len(bars))]
    for cut in (150, 260, 399):
        strategy.prepare(bars.iloc[:cut + 1])
        part = [strategy.on_bar(i) for i in range(cut + 1)]
        a, b = full[cut], part[cut]
        assert (a is None and b is None) or (a.direction == b.direction and
                                              (a.stop == b.stop or (np.isnan(a.stop or np.nan) and np.isnan(b.stop or np.nan))))


def test_data_requirements_are_enforced():
    with pytest.raises(DataRequirementError):
        VWAPReversion().prepare(_rand_bars(volume=False))
    with pytest.raises(DataRequirementError):
        DepthImbalance().prepare(_rand_bars())                    # candles carry no bid/ask sizes
    b = _rand_bars().assign(bid_sz=np.r_[[300.0] * 200, [10.0] * 200], ask_sz=100.0)
    d = DepthImbalance(threshold=0.3, span=3)
    d.prepare(b)
    assert d.on_bar(100).direction == 1 and d.on_bar(399).direction == -1


# ===================================================================== backtester execution
def test_fill_next_open_and_timestamps():
    b = bars_from([100, 101, 102, 103], opens=[100, 110, 120, 130])
    res = run(b, [Signal(1), None, None, None])
    f = res.fills.iloc[0]
    assert f["price"] == 110 and f["ts_exec"] == T0 + DAY          # next bar open, not the decision close
    assert f["ts_decision"] == T0 + DAY and f["ts_exec"] >= f["ts_decision"]
    with pytest.raises(ValueError):
        CandleBacktester(b, Scripted([]), C1, FREE, BacktestConfig(latency_bars=0))


def test_slippage_spread_and_pnl_exact():
    b = bars_from([100, 100, 100, 100], opens=[100, 100, 104, 104])
    cfg = BacktestConfig(initial_capital=1_000_000, sizing="fixed", fixed_lots=2, slippage_ticks=1,
                         spread_ticks=2, max_participation=None)
    res = run(b, [Signal(1), Signal(0), None, None], cfg=cfg, costs=PerContractCharges(3.0))
    buy, sell = res.fills.iloc[0], res.fills.iloc[1]
    assert buy["price"] == 100 + (1 + 1) * 0.5 and sell["price"] == 104 - (1 + 1) * 0.5
    expected = (103 - 101) * 2 * 10 * 2.0 - 2 * 2 * 3.0                  # points * lots * lot * mult - fees
    assert res.trades["pnl"].iloc[0] == pytest.approx(expected)
    assert res.stats["net_pnl"] == pytest.approx(expected)


def test_latency_bars_delays_execution():
    b = bars_from([100] * 5, opens=[100, 101, 102, 103, 104])
    cfg = BacktestConfig(sizing="fixed", fixed_lots=1, slippage_ticks=0, spread_ticks=0, latency_bars=3,
                         max_participation=None)
    assert run(b, [Signal(1)], cfg=cfg).fills.iloc[0]["price"] == 103


def test_repeated_signal_does_not_starve_working_orders_with_latency():
    """Regression: re-issuing the same decision every bar must not keep resetting the order's
    execution bar (with latency >= 2 the exit would never fill)."""
    b = bars_from([100] * 10, opens=np.arange(100, 110))
    cfg = BacktestConfig(sizing="fixed", fixed_lots=1, slippage_ticks=0, spread_ticks=0, latency_bars=3,
                         max_participation=None)
    res = run(b, [Signal(1)] * 3 + [Signal(0)] * 7, cfg=cfg)
    assert list(res.fills["reason"]) == ["entry", "exit"]
    assert list(res.fills["price"]) == [103, 106]               # decided at bars 0 and 3, filled 3 bars later


def test_partial_fills_from_volume_participation():
    b = bars_from([100] * 5, volume=200.0)                       # 10% of 200 units = 20 units = 2 lots / bar
    cfg = BacktestConfig(sizing="fixed", fixed_lots=5, slippage_ticks=0, spread_ticks=0, max_participation=0.1)
    res = run(b, [Signal(1)] + [Signal(1)] * 4, cfg=cfg)
    assert list(res.fills["lots"]) == [2, 2, 1]
    assert res.stats["open_position_lots"] == 5


def test_stop_gap_fill_and_stop_before_target():
    b = bars_from([100, 100, 100, 100], opens=[100, 100, 90, 100], highs=[100, 100, 120, 100],
                  lows=[100, 100, 85, 100])
    res = run(b, [Signal(1, stop=95, target=110), None, None, None])
    exit_ = res.fills.iloc[1]
    assert exit_["reason"] == "stop" and exit_["price"] == 90     # gapped through 95: fill at the open
    assert exit_["ts_decision"] < exit_["ts_exec"]                # protection was set at the entry fill


def test_no_reentry_on_stale_signal_after_stop():
    b = bars_from([100] * 6, lows=[100, 100, 94, 100, 100, 100])
    res = run(b, [Signal(1, stop=95)] * 4 + [Signal(0), Signal(1, stop=95)])
    reasons = list(res.fills["reason"])
    assert reasons == ["entry", "stop"]                           # signal 1 at bars 2-3 ignored; bar 5 entry still pending


def test_session_flatten_by_clock():
    step = 5 * 60 * 1_000_000_000
    start = pd.Timestamp("2024-01-02 09:30", tz="Asia/Kolkata").tz_convert("UTC").value
    b = bars_from([100] * 6, start=start, step=step)
    cfg = BacktestConfig(sizing="fixed", fixed_lots=1, slippage_ticks=0, spread_ticks=0, max_participation=None,
                         flatten_time="09:45", session_tz="Asia/Kolkata")
    res = run(b, [Signal(1)] * 6, cfg=cfg)
    assert list(res.fills["reason"]) == ["entry", "session_flatten"]
    assert pd.Timestamp(res.fills.iloc[1]["ts_exec"], tz="UTC").tz_convert("Asia/Kolkata").strftime("%H:%M") == "09:45"


def test_roll_uses_both_contracts_prices():
    near = FuturesContract("NEAR", "X", "T", None, 10, 0.5, 2.0, "USD")
    far = FuturesContract("FAR", "X", "T", None, 10, 0.5, 2.0, "USD")
    b = bars_from([100, 102, 110, 111])
    b["instrument"] = ["NEAR", "NEAR", "FAR", "FAR"]
    b["next_close"] = [np.nan, 108.0, np.nan, np.nan]
    res = CandleBacktester(b, Scripted([Signal(1), None, None, None]), {"NEAR": near, "FAR": far}, FREE,
                           BacktestConfig(sizing="fixed", fixed_lots=1, slippage_ticks=0, spread_ticks=0,
                                          max_participation=None)).run()
    assert list(res.fills["reason"]) == ["entry", "roll_out", "roll_in"]
    assert list(res.fills["price"]) == [102, 102, 108]            # entry at bar-1 open (=close 102)
    # P&L: near 102->102 = 0, far 108 -> 111 = 3 points * 10 * 2
    assert res.equity.iloc[-1] - 1_000_000 == pytest.approx(3 * 10 * 2.0)
    b2 = b.assign(next_close=np.nan)
    with pytest.raises(ValueError):                               # holding a position into a roll needs both prices
        CandleBacktester(b2, Scripted([Signal(1)]), {"NEAR": near, "FAR": far}, FREE,
                         BacktestConfig(sizing="fixed", fixed_lots=1, max_participation=None)).run()


def test_kill_switch_flattens_and_blocks():
    b = bars_from([100, 100, 80, 80, 80, 80])
    rm = RiskManager(RiskLimits(max_drawdown=0.0003, max_gross_exposure=None, max_margin_utilisation=None))
    # 1 lot * 10 * 2 * 20 points = 400 loss on 1,000,000 = 0.04% drawdown > 0.03% limit
    res = run(b, [Signal(1)] * 6, risk=rm)
    assert res.killed == "max_drawdown"
    assert list(res.fills["reason"]) == ["entry", "kill_switch"]
    assert res.stats["open_position_lots"] == 0


def test_mixed_data_classes_refused():
    b = pd.concat([bars_from([1, 2]), bars_from([3], start=T0 + 5 * DAY).assign(synthetic=False)], ignore_index=True)
    with pytest.raises(ValueError):
        CandleBacktester(b, Scripted([]), C1, FREE)


# ===================================================================== evaluation
class Threshold(BarStrategy):
    """Long only on bars whose index is >= ``start`` (lets the test control which period profits)."""
    name = "threshold"
    warmup = 0

    def __init__(self, start=0):
        self.start = start

    def on_bar(self, i):
        return Signal(1 if i >= self.start else 0)


def test_parameters_chosen_on_train_only():
    # price rises in train, falls in validation, rises strongly in test
    closes = np.r_[np.linspace(100, 150, 100), np.linspace(150, 120, 50), np.linspace(120, 300, 50)]
    b = bars_from(closes)
    t = pd.to_datetime(b["ts_event"], utc=True)
    periods = {"train": (str(t[0]), str(t[99])), "validation": (str(t[100]), str(t[149])),
               "test": (str(t[150]), str(t[199]))}
    cfg = BacktestConfig(sizing="fixed", fixed_lots=1, slippage_ticks=0, spread_ticks=0, max_participation=None)
    ev = evaluate_strategy(b, Threshold, {"start": [0, 150]}, C1, FREE, cfg, periods, min_trades=0)
    assert ev["params"] == {"start": 0}            # start=150 is best on *test* but was never eligible to win
    assert set(ev["performance"].columns) == {"train", "validation", "test"}


def test_trade_stats_expectancy():
    s = trade_stats(pd.DataFrame({"pnl": [100.0, -50.0, 30.0, -10.0]}))
    assert s["Win Rate"] == 0.5 and s["Profit Factor"] == pytest.approx(130 / 60)
    assert s["Expectancy"] == pytest.approx(s["Avg Trade"]) == pytest.approx(17.5)



# ===================================================================== review fixes (regressions)
def test_reversal_is_not_starved_by_latency():
    """M1: a working long->short reversal must keep its execution clock."""
    b = bars_from([100] * 12, opens=np.arange(100, 112))
    cfg = BacktestConfig(sizing="fixed", fixed_lots=1, slippage_ticks=0, spread_ticks=0, latency_bars=3,
                         max_participation=None)
    res = run(b, [Signal(1)] * 3 + [Signal(-1)] * 9, cfg=cfg)
    assert list(res.fills["reason"]) == ["entry", "entry"]          # buy 1, then sell 2 (reverse)
    assert list(res.fills["lots"]) == [1, 2] and list(res.fills["price"]) == [103, 106]
    assert res.stats["open_position_lots"] == -1


def test_participation_cap_uses_previous_bar_volume():
    """M2: the fill at bar i's open may only use volume known at that time (bar i-1)."""
    cfg = BacktestConfig(sizing="fixed", fixed_lots=5, slippage_ticks=0, spread_ticks=0, max_participation=0.1)
    low_next = run(bars_from([100] * 4, volume=[1000.0, 10.0, 1000.0, 1000.0]), [Signal(1)] * 4, cfg=cfg)
    assert low_next.fills.iloc[0]["lots"] == 5                     # bar 0 volume 1000 -> cap 10 lots
    low_prev = run(bars_from([100] * 4, volume=[10.0, 1000.0, 1000.0, 1000.0]), [Signal(1)] * 4, cfg=cfg)
    assert low_prev.fills.iloc[0]["ts_exec"] == T0 + 2 * DAY       # bar 0 volume 10 -> cap 0 at bar 1


def test_session_window_crossing_midnight():
    """CME-style session: flat 15:00 CT, reopen 17:00 CT, trading through midnight."""
    step = 60 * 60 * 1_000_000_000
    start = pd.Timestamp("2026-03-02 13:00", tz="America/Chicago").tz_convert("UTC").value
    b = bars_from([100] * 8, start=start, step=step)               # 13:00 ... 20:00 CT
    cfg = BacktestConfig(sizing="fixed", fixed_lots=1, slippage_ticks=0, spread_ticks=0, max_participation=None,
                         flatten_time="15:00", session_open="17:00", session_tz="America/Chicago")
    res = run(b, [Signal(1)] * 8, cfg=cfg)
    when = [pd.Timestamp(t, tz="UTC").tz_convert("America/Chicago").strftime("%H:%M") for t in res.fills["ts_exec"]]
    assert list(res.fills["reason"]) == ["entry", "session_flatten", "entry"]
    assert when == ["14:00", "15:00", "18:00"]                     # re-entry decided at 17:00 close


def test_vwap_session_anchor_for_cme():
    ts = pd.to_datetime(["2026-03-02 16:55", "2026-03-02 17:00", "2026-03-02 23:55", "2026-03-03 00:00",
                         "2026-03-03 14:55"]).tz_localize("America/Chicago")
    b = bars_from([1, 2, 3, 4, 5]).assign(ts_event=ts.tz_convert("UTC").as_unit("ns").asi8, volume=10.0)
    s = VWAPReversion(dev_n=2, session_tz="America/Chicago", session_start="17:00")
    s.prepare(b)
    assert np.allclose(s._vwap, [1, 2, 2.5, 3, 3.5])               # resets at 17:00, not at midnight


def test_open_trade_marked_to_market_on_result():
    b = bars_from([100, 100, 104, 106], opens=[100, 100, 102, 105])
    res = run(b, [Signal(1)] * 4)
    ot = res.open_trade
    assert ot["entry_price"] == 100 and ot["lots"] == 1 and ot["mark_price"] == 106
    assert ot["unrealized_pnl"] == pytest.approx((106 - 100) * 10 * 2.0)
    assert len(res.trades) == 0
