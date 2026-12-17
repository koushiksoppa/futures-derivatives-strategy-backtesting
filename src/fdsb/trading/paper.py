"""Paper trading: same strategy / risk / order interfaces as the backtester, simulated fills.

Data flow::

    tick source (Kite WebSocket via KiteTicker, or a replay of recorded/
    synthetic ticks) -> PaperTrader.on_tick -> PaperBroker (works open orders
    against the tick) -> BarBuilder (time bars in exchange time) -> on bar
    close: strategy (identical decision path to the backtester) -> sizing ->
    RiskManager -> PaperBroker.submit

Execution rules (PaperBroker):
* an order is eligible only on ticks with ``ts_event >= submit_time + latency``
* market orders take the displayed depth (5 levels from Kite "full" mode);
  without depth they fill at last_price +/- slippage ticks. Unfilled
  quantity keeps working on later ticks (partial fills).
* limit orders fill when the opposite best price crosses the limit;
  stop-market orders trigger on last_price and fill like market orders.

Safety: the trader runs only in PAPER mode. Requesting LIVE raises
``LiveTradingDisabled``. A kill switch (manual call, ``kill_file`` present,
risk-limit breach, or too many consecutive errors) flattens the position and
blocks new risk. Every action is appended to a JSONL execution log.

Stale feed: a disconnect reported by the ticker (``on_feed_status``) or an
intra-session gap longer than ``stale_feed_seconds`` marks the feed stale and
discards the partial bar that spans the gap. Strategy decisions stay
suspended until a complete bar has been built from post-gap ticks
(protective stops / kill switch keep working on every tick).

Differences from the backtester (by design, documented): fixed ``lots``
sizing (no volatility targeting), strategy history truncated to
``history_bars`` (EWMA indicators therefore start later than in a full-history
backtest), and the first tick of a session / after a reset contributes no
volume (cumulative volume has no previous value to difference against).
Kite exchange timestamps have 1-second resolution, so with real ticks the
effective order latency is at least until the next timestamp second.
"""

from __future__ import annotations

import enum
import itertools
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from fdsb.brokers.kite.live_broker import LiveTradingDisabled
from fdsb.trading.orders import Fill, Order, OrderStatus, OrderType
from fdsb.trading.risk import RiskManager, RiskState
from fdsb.trading.strategy import BarStrategy


class TradingMode(str, enum.Enum):
    PAPER = "PAPER"
    LIVE = "LIVE"


def strategy_signal(strategy: BarStrategy, bars: pd.DataFrame):
    """Decision for the last closed bar, computed exactly as in the backtester
    (prepare on the history, then on_bar sequentially so stateful strategies match)."""
    strategy.prepare(bars)
    sig = None
    for i in range(len(bars)):
        sig = strategy.on_bar(i)
    return sig if len(bars) > getattr(strategy, "warmup", 0) else None


class BarBuilder:
    """Aggregates ticks into fixed-interval bars aligned to the session open."""

    def __init__(self, interval_minutes: int, tz="Asia/Kolkata", session_open="09:15"):
        self.step = interval_minutes * 60 * 1_000_000_000
        self.tz = tz
        hh, mm = map(int, session_open.split(":"))
        self.open_offset = (hh * 60 + mm) * 60 * 1_000_000_000
        self.cur = None
        self.last_volume = None

    def reset(self):
        """Drop the partial bar (e.g. it spans a feed gap) and the volume reference."""
        self.cur = None
        self.last_volume = None

    def _bucket(self, ts):
        local = pd.Timestamp(ts, tz="UTC").tz_convert(self.tz)
        midnight = local.normalize()
        since_open = local.value - midnight.value - self.open_offset
        start_local = midnight.value + self.open_offset + (since_open // self.step) * self.step
        return start_local

    def add(self, tick: dict):
        """Returns the completed bar when ``tick`` starts a new interval, else None."""
        ts, px = tick["ts_event"], tick["last_price"]
        b = self._bucket(ts)
        vol = tick.get("volume")
        dv = 0.0
        if vol is not None and np.isfinite(vol):
            dv = max(vol - self.last_volume, 0.0) if self.last_volume is not None else 0.0
            self.last_volume = vol
        done = None
        if self.cur is not None and b != self.cur["ts_event"]:
            done, self.cur = self.cur, None
        if self.cur is None:
            self.cur = {"ts_event": b, "open": px, "high": px, "low": px, "close": px, "volume": 0.0,
                        "instrument": tick.get("instrument"), "oi": np.nan,
                        "bid_px": np.nan, "bid_sz": np.nan, "ask_px": np.nan, "ask_sz": np.nan}
        c = self.cur
        c["high"], c["low"], c["close"] = max(c["high"], px), min(c["low"], px), px
        c["volume"] += dv
        if np.isfinite(tick.get("oi", np.nan)):
            c["oi"] = tick["oi"]
        if np.isfinite(tick.get("bid_px_00", np.nan)):
            c["bid_px"], c["bid_sz"] = tick["bid_px_00"], tick["bid_sz_00"]
        if np.isfinite(tick.get("ask_px_00", np.nan)):
            c["ask_px"], c["ask_sz"] = tick["ask_px_00"], tick["ask_sz_00"]
        return done


class PaperBroker:
    def __init__(self, contract, costs, slippage_ticks=1.0, latency_ns=50_000_000, initial_cash=1_000_000.0):
        self.contract, self.costs = contract, costs
        self.slippage_ticks, self.latency_ns = slippage_ticks, latency_ns
        self.cash, self.position = float(initial_cash), 0.0
        self.orders: dict[int, Order] = {}
        self.fills: list[Fill] = []
        self.last_price = np.nan

    def submit(self, order: Order) -> Order:
        err = order.validate()
        if err:
            order.status, order.reject_reason = OrderStatus.REJECTED, err
        else:
            order.status = OrderStatus.OPEN
            self.orders[order.id] = order
        return order

    def cancel(self, order_id: int):
        o = self.orders.get(order_id)
        if o is not None and not o.is_terminal:
            o.status = OrderStatus.CANCELLED
        return o

    def open_orders(self):
        return [o for o in self.orders.values() if not o.is_terminal]

    def _fill(self, o, lots, price, ts):
        fees = float(self.costs(o.side, lots, price, self.contract))
        self.cash -= o.side * lots * self.contract.lot_size * self.contract.multiplier * price + fees
        self.position += o.side * lots
        o.apply_fill(lots, price)
        f = Fill(o.id, o.symbol, o.side, lots, price, fees, o.ts_created, int(ts), o.tag)
        self.fills.append(f)
        return f

    def _take(self, o, tick):
        """Market-style execution against displayed depth (or LTP +/- slippage)."""
        side, lot = o.side, self.contract.lot_size
        book = "ask" if side > 0 else "bid"
        levels = [(tick.get(f"{book}_px_{k:02d}", np.nan), tick.get(f"{book}_sz_{k:02d}", np.nan)) for k in range(5)]
        levels = [(p, q) for p, q in levels if np.isfinite(p) and np.isfinite(q) and q > 0]
        out = []
        if levels:
            for p, q in levels:
                lots_here = np.floor(q / lot)
                take = min(o.remaining, lots_here)
                if take > 0:
                    out.append(self._fill(o, take, p, tick["ts_event"]))
                if o.remaining <= 1e-9:
                    break
        else:
            px = tick["last_price"] + side * self.slippage_ticks * self.contract.tick_size
            out.append(self._fill(o, o.remaining, px, tick["ts_event"]))
        return out

    def on_tick(self, tick: dict) -> list[Fill]:
        self.last_price = tick["last_price"]
        fills = []
        for o in self.open_orders():
            if tick["ts_event"] < o.ts_created + self.latency_ns:
                continue                                      # not yet at the exchange
            if o.order_type == OrderType.MARKET:
                fills += self._take(o, tick)
            elif o.order_type == OrderType.LIMIT:
                best = tick.get("ask_px_00" if o.side > 0 else "bid_px_00", np.nan)
                ref = best if np.isfinite(best) else tick["last_price"]
                if (o.side > 0 and ref <= o.limit_price) or (o.side < 0 and ref >= o.limit_price):
                    fills.append(self._fill(o, o.remaining, o.limit_price, tick["ts_event"]))
            elif o.order_type == OrderType.STOP:
                lp = tick["last_price"]
                if (o.side > 0 and lp >= o.stop_price) or (o.side < 0 and lp <= o.stop_price):
                    fills += self._take(o, tick)
        return fills

    def equity(self, price=None):
        p = self.last_price if price is None else price
        return self.cash + self.position * self.contract.lot_size * self.contract.multiplier * p


@dataclass
class PaperConfig:
    mode: TradingMode = TradingMode.PAPER
    interval_minutes: int = 5
    session_tz: str = "Asia/Kolkata"
    session_open: str = "09:15"
    session_close: str = "15:30"
    flatten_time: str | None = "15:20"
    lots: int = 1
    history_bars: int = 500
    stale_feed_seconds: float = 30.0
    max_consecutive_errors: int = 5
    log_path: str | None = None
    kill_file: str | None = None
    log_wall_time: bool = True          # False makes replay logs reproducible byte-for-byte


@dataclass
class PaperTrader:
    strategy: BarStrategy
    broker: PaperBroker
    risk: RiskManager
    config: PaperConfig = field(default_factory=PaperConfig)
    history: pd.DataFrame | None = None

    def __post_init__(self):
        if self.config.mode != TradingMode.PAPER:
            raise LiveTradingDisabled("PaperTrader only runs in PAPER mode; live execution is disabled")
        self.builder = BarBuilder(self.config.interval_minutes, self.config.session_tz, self.config.session_open)
        self.bars = self.history.copy() if self.history is not None else pd.DataFrame()
        self.log_records: list[dict] = []
        self.errors = 0
        self.last_tick_ts = None
        self.peak = self.day_start = self.broker.cash
        self.day = None
        self.stop = self.target = None
        self.stale = False
        self._order_ids = itertools.count(1)     # run-local ids: logs do not depend on other runs

    # ------------------------------------------------------------------ helpers
    def _log(self, event, **kw):
        rec = {"event": event, **({"wall_time_ns": time.time_ns()} if self.config.log_wall_time else {}), **kw}
        self.log_records.append(rec)
        if self.config.log_path:
            with open(self.config.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, default=str) + "\n")

    def _local_minutes(self, ts):
        t = pd.Timestamp(ts, tz="UTC").tz_convert(self.config.session_tz)
        return t.hour * 60 + t.minute, t.date()

    @staticmethod
    def _hm(s):
        hh, mm = map(int, s.split(":"))
        return hh * 60 + mm

    def _submit(self, side, lots, tag, ts):
        o = Order(self.broker.contract.symbol, side, lots, ts_created=int(ts), tag=tag, id=next(self._order_ids))
        state = RiskState(self.broker.equity(), self.broker.position, self.broker.last_price,
                          self.day_start, self.peak)
        ok, reason = self.risk.check(side, lots, state, self.broker.contract)
        if not ok:
            o.status, o.reject_reason = OrderStatus.REJECTED, reason
            self._log("order_rejected", side=side, lots=lots, reason=reason, tag=tag)
            return o
        for w in self.broker.open_orders():                    # one working order at a time
            self.broker.cancel(w.id)
            self._log("order_cancelled", order_id=w.id)
        self.broker.submit(o)
        self._log("order_submitted", order_id=o.id, side=side, lots=lots, tag=tag)
        return o

    def flatten(self, tag, ts):
        if self.broker.position != 0:
            self._submit(-int(np.sign(self.broker.position)), abs(self.broker.position), tag, ts)

    def kill(self, reason="manual", ts=None):
        self.risk.kill(reason)
        self._log("kill_switch", reason=reason)
        self.flatten("kill_switch", ts if ts is not None else (self.last_tick_ts or 0))

    # ------------------------------------------------------------------ event handlers
    def _mark_stale(self, reason, **kw):
        if not self.stale:
            self._log("feed_stale", reason=reason, **kw)
        self.stale = True
        self.builder.reset()                  # never build a bar across a gap

    def on_feed_status(self, connected: bool):
        self._log("feed_connected" if connected else "feed_disconnected")
        if not connected:
            self._mark_stale("disconnected")

    def on_tick(self, tick: dict):
        try:
            self._on_tick(tick)
        except Exception as exc:          # never let one bad tick crash the loop
            self.errors += 1
            self._log("error", error=f"{type(exc).__name__}: {exc}")
            if self.errors >= self.config.max_consecutive_errors and not self.risk.killed:
                self.kill("too_many_errors", tick.get("ts_event"))

    def _on_tick(self, tick):
        ts = tick["ts_event"]
        if self.config.kill_file and Path(self.config.kill_file).exists() and not self.risk.killed:
            self.kill("kill_file", ts)
        minute, day = self._local_minutes(ts)
        if not (self._hm(self.config.session_open) <= minute < self._hm(self.config.session_close)):
            return                                                # outside session: ignore
        if (self.last_tick_ts is not None and day == self.day
                and (ts - self.last_tick_ts) / 1e9 > self.config.stale_feed_seconds):     # intra-session gaps only
            self._mark_stale("gap", gap_seconds=(ts - self.last_tick_ts) / 1e9)
        self.last_tick_ts = ts
        if day != self.day:
            self.day, self.day_start = day, self.broker.equity(tick["last_price"])

        for f in self.broker.on_tick(tick):
            self._log("fill", order_id=f.order_id, side=f.side, lots=f.lots, price=f.price, fees=f.fees,
                      ts_decision=f.ts_decision, ts_exec=f.ts_exec, tag=f.reason)
            if self.broker.position == 0:
                self.stop = self.target = None

        # protective exits on every tick
        pos = self.broker.position
        lp = tick["last_price"]
        if pos and not self.broker.open_orders():
            d = int(np.sign(pos))
            if self.stop is not None and (lp <= self.stop if d > 0 else lp >= self.stop):
                self.flatten("stop", ts)
            elif self.target is not None and (lp >= self.target if d > 0 else lp <= self.target):
                self.flatten("target", ts)

        eq = self.broker.equity(lp)
        self.peak = max(self.peak, eq)
        self.risk.update(RiskState(eq, self.broker.position, lp, self.day_start, self.peak))
        if self.risk.killed and self.broker.position and not self.broker.open_orders():
            self.flatten("kill_switch", ts)

        if self.config.flatten_time and minute >= self._hm(self.config.flatten_time):
            if self.broker.position and not self.broker.open_orders():
                self.flatten("session_flatten", ts)

        bar = self.builder.add(tick)
        if bar is not None:
            self._on_bar(bar, ts)

    def _on_bar(self, bar, ts):
        self.bars = pd.concat([self.bars, pd.DataFrame([bar])], ignore_index=True).tail(self.config.history_bars)
        self._log("bar", ts_event=bar["ts_event"], close=bar["close"], volume=bar["volume"])
        minute, _ = self._local_minutes(ts)      # decision time = the tick that closed the bar
        if self.stale:
            # this bar was built entirely from post-gap ticks (the builder was reset at the gap):
            # the feed is fresh again from the *next* decision on
            self.stale = False
            self._log("feed_fresh")
            return
        if self.risk.killed:
            return
        if self.config.flatten_time and minute >= self._hm(self.config.flatten_time):
            return
        sig = strategy_signal(self.strategy, self.bars.reset_index(drop=True))
        self.errors = 0          # consecutive-error count resets only after a successful decision
        if sig is None:
            return
        cur = int(np.sign(self.broker.position))
        if sig.direction == cur:
            return
        target_lots = sig.direction * self.config.lots
        delta = target_lots - self.broker.position
        if delta:
            o = self._submit(int(np.sign(delta)), abs(delta), "entry" if sig.direction else "exit", ts)
            if o.status != OrderStatus.REJECTED and sig.direction:
                self.stop, self.target = sig.stop, sig.target

    # ------------------------------------------------------------------ drivers
    def run_replay(self, ticks):
        """Feed recorded / synthetic ticks (iterable of normalised tick dicts)."""
        for t in ticks:
            self.on_tick(t)
        return self.summary()

    async def run_live(self, ticker, symbols: dict):
        """Wire a KiteTicker: ticks -> normalize -> on_tick (still PAPER execution)."""
        from fdsb.brokers.kite.ticker import normalize_tick

        def handle(ticks):
            for t in ticks:
                self.on_tick(normalize_tick(t, symbols))
        ticker.on_ticks = handle
        ticker.on_status = self.on_feed_status          # disconnects suspend decisions
        await ticker.run()

    def summary(self):
        eq = self.broker.equity()
        return {"mode": self.config.mode.value, "equity": eq, "position_lots": self.broker.position,
                "fills": len(self.broker.fills), "killed": self.risk.kill_reason or None,
                "rejections": dict(self.risk.rejections), "log_events": len(self.log_records)}
