"""Paper trading: bar builder, paper broker execution, kill switch, safety, and backtest parity."""

import json

import numpy as np
import pandas as pd
import pytest

from fdsb.brokers.kite.live_broker import LiveTradingDisabled
from fdsb.trading.costs import PerContractCharges
from fdsb.trading.instrument import FuturesContract
from fdsb.trading.orders import Order, OrderType, OrderStatus
from fdsb.trading.paper import BarBuilder, PaperBroker, PaperConfig, PaperTrader, TradingMode, strategy_signal
from fdsb.trading.risk import RiskManager, RiskLimits
from fdsb.trading.strategy import BarStrategy, Signal, MeanReversion, MovingAverageCrossover

NIFTY = FuturesContract("NIFTY-TEST", "NIFTY", "NFO", None, 65, 0.05, 1.0, "INR")
FREE = PerContractCharges(0.0)
MS = 1_000_000


def ist(s):
    return pd.Timestamp(s, tz="Asia/Kolkata").value


def tick(ts, px, vol=None, bid=None, ask=None, bid_sz=650.0, ask_sz=650.0, depth=1):
    t = {"ts_event": ts, "last_price": px, "volume": vol if vol is not None else np.nan, "oi": np.nan,
         "instrument": "NIFTY-TEST", "synthetic": True}
    for k in range(5):
        on = k < depth
        t[f"bid_px_{k:02d}"] = (bid - k * 0.05) if (bid is not None and on) else np.nan
        t[f"ask_px_{k:02d}"] = (ask + k * 0.05) if (ask is not None and on) else np.nan
        t[f"bid_sz_{k:02d}"] = bid_sz if on else np.nan
        t[f"ask_sz_{k:02d}"] = ask_sz if on else np.nan
    return t


def test_bar_builder_aligns_to_session_and_uses_volume_deltas():
    bb = BarBuilder(5, "Asia/Kolkata", "09:15")
    assert bb.add(tick(ist("2026-01-05 09:15:10"), 100, vol=1000)) is None
    assert bb.add(tick(ist("2026-01-05 09:17:00"), 103, vol=1300)) is None
    assert bb.add(tick(ist("2026-01-05 09:19:59"), 99, vol=1350)) is None
    bar = bb.add(tick(ist("2026-01-05 09:20:00"), 101, vol=1400))
    assert bar["ts_event"] == ist("2026-01-05 09:15")
    assert (bar["open"], bar["high"], bar["low"], bar["close"], bar["volume"]) == (100, 103, 99, 99, 350)


def test_paper_broker_latency_and_depth_partial_fills():
    pb = PaperBroker(NIFTY, FREE, latency_ns=50 * MS)
    t0 = ist("2026-01-05 10:00")
    o = pb.submit(Order("NIFTY-TEST", 1, 3, ts_created=t0))
    assert pb.on_tick(tick(t0 + 10 * MS, 100, bid=99.95, ask=100.0)) == []          # still in flight
    fills = pb.on_tick(tick(t0 + 60 * MS, 100, bid=99.95, ask=100.0, ask_sz=130.0, depth=2))
    # ask level 0 holds 130 units = 2 lots of 65; the third lot comes from level 1
    assert [f.lots for f in fills] == [2, 1] and [f.price for f in fills] == [100.0, 100.05]
    assert o.status == OrderStatus.FILLED and pb.position == 3
    o2 = pb.submit(Order("NIFTY-TEST", -1, 5, ts_created=t0))
    pb.on_tick(tick(t0 + 100 * MS, 100, bid=99.95, ask=100.0, bid_sz=130.0, depth=1))
    assert o2.status == OrderStatus.PARTIALLY_FILLED and o2.remaining == 3        # depth exhausted


def test_paper_broker_limit_and_stop_orders():
    pb = PaperBroker(NIFTY, FREE, latency_ns=0)
    t0 = ist("2026-01-05 10:00")
    lim = pb.submit(Order("NIFTY-TEST", 1, 1, OrderType.LIMIT, limit_price=99.0, ts_created=t0))
    pb.on_tick(tick(t0 + 1, 100, bid=99.95, ask=100.0))
    assert lim.status == OrderStatus.OPEN
    pb.on_tick(tick(t0 + 2, 99.0, bid=98.95, ask=99.0))
    assert lim.status == OrderStatus.FILLED and lim.avg_fill_price == 99.0
    stp = pb.submit(Order("NIFTY-TEST", -1, 1, OrderType.STOP, stop_price=98.0, ts_created=t0))
    pb.on_tick(tick(t0 + 3, 98.5, bid=98.45, ask=98.5))
    assert stp.status == OrderStatus.OPEN
    pb.on_tick(tick(t0 + 4, 97.9, bid=97.85, ask=97.9))
    assert stp.status == OrderStatus.FILLED and stp.avg_fill_price == 97.85 and pb.position == 0
    bad = pb.submit(Order("NIFTY-TEST", 1, 1, OrderType.LIMIT))
    assert bad.status == OrderStatus.REJECTED


class Always(BarStrategy):
    name = "always"
    warmup = 0

    def __init__(self, d=1, boom=False):
        self.d, self.boom = d, boom

    def on_bar(self, i):
        if self.boom:
            raise RuntimeError("strategy bug")
        return Signal(self.d)


def session_ticks(start="2026-01-05 09:15:00", minutes=60, step_s=30, px0=100.0, drift=0.0):
    out, t = [], pd.Timestamp(start, tz="Asia/Kolkata")
    for k in range(int(minutes * 60 / step_s)):
        px = round(px0 + drift * k, 2)
        out.append(tick((t + pd.Timedelta(seconds=step_s * k)).value, px, vol=1000 + 10 * k, bid=px - 0.05, ask=px))
    return out


def trader(strategy, **cfg):
    return PaperTrader(strategy, PaperBroker(NIFTY, FREE, latency_ns=0, initial_cash=5_000_000),
                       RiskManager(RiskLimits(max_daily_loss=cfg.pop("max_daily_loss", None))),
                       PaperConfig(**cfg))


def test_live_mode_is_refused():
    with pytest.raises(LiveTradingDisabled):
        trader(Always(), mode=TradingMode.LIVE)


def test_paper_trader_trades_logs_and_ignores_out_of_session(tmp_path):
    log = tmp_path / "exec.jsonl"
    pt = trader(Always(), log_path=str(log), flatten_time=None)
    pt.on_tick(tick(ist("2026-01-05 08:00"), 100, vol=1, bid=99.95, ask=100))          # pre-open: ignored
    s = pt.run_replay(session_ticks())
    assert s["mode"] == "PAPER" and s["position_lots"] == 1 and s["fills"] == 1
    events = [json.loads(line)["event"] for line in log.read_text().splitlines()]
    assert "order_submitted" in events and "fill" in events and events.count("bar") >= 10
    fill = next(json.loads(line) for line in log.read_text().splitlines() if '"fill"' in line)
    assert fill["ts_exec"] > fill["ts_decision"]


def test_session_flatten_time():
    pt = trader(Always(), flatten_time="09:40")
    pt.run_replay(session_ticks(minutes=45))
    tags = [r.get("tag") for r in pt.log_records if r["event"] == "fill"]
    assert tags[0] == "entry" and tags[-1] == "session_flatten" and pt.broker.position == 0


def test_kill_file_flattens_and_blocks(tmp_path):
    kf = tmp_path / "KILL"
    pt = trader(Always(), kill_file=str(kf), flatten_time=None)
    ticks = session_ticks(minutes=60)
    pt.run_replay(ticks[:40])
    assert pt.broker.position == 1
    kf.write_text("stop")
    pt.run_replay(ticks[40:])
    assert pt.risk.killed and pt.risk.kill_reason == "kill_file" and pt.broker.position == 0
    assert sum(1 for r in pt.log_records if r["event"] == "order_submitted" and r["tag"] == "entry") == 1


def test_max_daily_loss_kill_switch():
    pt = trader(Always(), max_daily_loss=5_000, flatten_time=None)
    s = pt.run_replay(session_ticks(minutes=60, drift=-1.0))      # 1 lot = 65 units; -120 pts = -7,800 > 5,000
    assert s["killed"] == "max_daily_loss" and pt.broker.position == 0


def test_repeated_errors_trip_kill_switch():
    pt = trader(Always(boom=True), max_consecutive_errors=3)
    pt.run_replay(session_ticks(minutes=30))
    assert pt.risk.kill_reason == "too_many_errors"
    assert sum(r["event"] == "error" for r in pt.log_records) >= 3


@pytest.mark.parametrize("make", [lambda: MeanReversion(10, 1.0, allow_short=True), lambda: MovingAverageCrossover(5, 20, True)])
def test_paper_decisions_match_backtester_decisions(make):
    """Same strategy object, same bars -> identical decision sequence in paper and backtest paths."""
    rng = np.random.default_rng(4)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.004, 120)))
    bars = pd.DataFrame({"ts_event": ist("2026-01-05 09:15") + np.arange(120) * 300 * 10**9, "open": c,
                         "high": c * 1.001, "low": c * 0.999, "close": c, "volume": 1000.0})
    s = make()
    s.prepare(bars)
    backtest = [getattr(s.on_bar(i), "direction", None) for i in range(len(bars))]
    paper = [getattr(strategy_signal(make(), bars.iloc[:i + 1].reset_index(drop=True)), "direction", None)
             for i in range(len(bars))]
    warm = make().warmup
    assert backtest[warm + 1:] == paper[warm + 1:]


def test_no_entry_decided_at_or_after_flatten_time():
    """Regression: the bar that *closes* at the cut-off must not open a position."""
    pt = trader(Always(), flatten_time="09:40")
    pt.run_replay(session_ticks(minutes=45))
    entries = [r for r in pt.log_records if r["event"] == "order_submitted" and r["tag"] == "entry"]
    for e in entries:
        idx = pt.log_records.index(e)
        prev_bar = [r for r in pt.log_records[:idx] if r["event"] == "bar"][-1]
        close_time = pd.Timestamp(prev_bar["ts_event"], tz="UTC").tz_convert("Asia/Kolkata") + pd.Timedelta(minutes=5)
        assert close_time.strftime("%H:%M") < "09:40"



# ===================================================================== review fixes (regressions)
def test_disconnect_suspends_decisions_until_a_fresh_bar():
    """M5: after a disconnect the partial bar is dropped and no decision is taken on stale data."""
    pt = trader(Always(), flatten_time=None)
    ticks = session_ticks(minutes=40)
    pt.run_replay(ticks[:25])                         # first decision at the 09:20 bar close
    assert pt.broker.position == 1
    pt.strategy.d = -1                                # strategy now wants to reverse ...
    pt.on_feed_status(False)                          # ... but the feed drops
    assert pt.stale and pt.builder.cur is None
    pt.run_replay(ticks[25:32])                       # post-reconnect ticks: first bar only rebuilds freshness
    assert pt.broker.position == 1 and not any(r["event"] == "order_submitted" and r["tag"] == "entry"
                                               and r["side"] == -1 for r in pt.log_records)
    pt.run_replay(ticks[32:])
    assert pt.broker.position == -1                   # decisions resume on fresh bars
    events = [r["event"] for r in pt.log_records]
    assert "feed_stale" in events and "feed_fresh" in events


def test_intra_session_gap_marks_feed_stale():
    pt = trader(Always(), flatten_time=None, stale_feed_seconds=60)
    ticks = session_ticks(minutes=30)
    gap = ticks[:20] + ticks[30:]                     # 5 minutes missing
    pt.run_replay(gap)
    stale = [r for r in pt.log_records if r["event"] == "feed_stale"]
    assert len(stale) == 1 and stale[0]["reason"] == "gap" and stale[0]["gap_seconds"] > 60


def test_replay_log_can_be_reproducible(tmp_path):
    logs = []
    for k in range(2):
        path = tmp_path / f"log{k}.jsonl"
        trader(Always(), log_path=str(path), log_wall_time=False, flatten_time=None).run_replay(session_ticks(minutes=20))
        logs.append(path.read_text())
    assert logs[0] == logs[1] and "wall_time_ns" not in logs[0]
