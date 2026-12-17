"""Event-driven candle backtester (bar replay) for futures.

Timeline for bar i (all prices from the *traded contract*, never adjusted):

1. Bar i opens. If the clock is past ``flatten_time`` the position is closed
   at the open and resting entries are cancelled. Pending market orders
   decided at an earlier close execute at this open:
       price = open +/- (slippage_ticks + spread_ticks / 2) * tick
   capped at ``max_participation`` x the *previous* bar's volume (the current
   bar's volume is not known at its open); the remainder stays working ->
   partial fills across bars.
2. Protective stop / take-profit are checked against bar i's high/low. If
   both are touched in the same bar the stop is assumed to fill first
   (conservative). A gap through the stop fills at the open.
3. Bar i closes: mark to market, update the risk manager (daily loss,
   drawdown -> kill switch). If the next bar trades a different contract
   (roll schedule) an open position is rolled at this close: old contract
   at ``close``, new contract at ``next_close``, both with slippage + fees.
4. The strategy sees bars 0..i only and returns a ``Signal``. Orders are
   sized, risk-checked and queued for bar i + ``latency_bars`` (>= 1).

So no order can fill on information that did not exist when it was
decided: ``ts_exec`` (next bar open) > ``ts_decision`` (bar close).
A working order is kept (its execution clock is not reset) as long as the
strategy still needs an order on the same side - entries, exits and
reversals alike. A contract roll cancels a working order; the strategy
re-decides at the next close (one-bar delay).
Session window: with ``session_open`` set, the no-trading window is
[flatten_time, session_open) in local time, which also handles sessions that
cross midnight (CME: flatten 15:00 CT, reopen 17:00 CT).
After a stop or target exit the same direction is not re-entered until the
strategy's signal changes (prevents instant re-entry on a stale signal).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fdsb.trading.instrument import FuturesContract
from fdsb.trading.orders import Fill, Order, OrderStatus, OrderType
from fdsb.trading.risk import RiskManager, RiskState, vol_target_lots, atr_position_size
from fdsb.trading.strategy import BarStrategy


@dataclass
class BacktestConfig:
    initial_capital: float = 1_000_000.0
    sizing: str = "vol_target"          # "fixed" | "vol_target" | "risk"
    fixed_lots: int = 1
    target_vol: float = 0.15            # annualised, for sizing="vol_target"
    risk_per_trade: float = 0.01        # fraction of equity, for sizing="risk" (needs a stop)
    vol_lookback: int = 20
    periods_per_year: float = 252.0     # bars per year, for annualising vol in sizing / metrics
    slippage_ticks: float = 1.0
    spread_ticks: float = 1.0           # assumed quoted spread when the data has no bid/ask
    latency_bars: int = 1
    max_participation: float | None = 0.10
    flatten_time: str | None = None     # e.g. "15:20": intraday - flat after this local time
    session_open: str | None = None     # e.g. "17:00" (CME) - trading resumes; None = next calendar day
    session_tz: str = "UTC"
    max_lots: int = 50                  # hard cap applied to every sizing mode (set it for unit-sized assets)


@dataclass
class BacktestResult:
    equity: pd.Series
    returns: pd.Series
    trades: pd.DataFrame
    fills: pd.DataFrame
    orders: pd.DataFrame
    rejections: dict
    stats: dict = field(default_factory=dict)
    killed: str = ""
    open_trade: dict | None = None      # position still open at the end, marked to the last close


class CandleBacktester:
    def __init__(self, bars: pd.DataFrame, strategy: BarStrategy, contracts, costs,
                 config: BacktestConfig | None = None, risk: RiskManager | None = None):
        if "synthetic" in bars and bars["synthetic"].nunique() > 1:
            raise ValueError("bars mix real and synthetic rows")
        if not bars["ts_event"].is_monotonic_increasing:
            raise ValueError("bars must be sorted by ts_event (run validate_candles)")
        self.bars = bars.reset_index(drop=True)
        self.strategy = strategy
        self.contracts = contracts if isinstance(contracts, dict) else None
        self.default_contract = contracts if isinstance(contracts, FuturesContract) else None
        self.costs = costs
        self.cfg = config or BacktestConfig()
        if self.cfg.latency_bars < 1:
            raise ValueError("latency_bars must be >= 1 (no same-bar fills on closing prices)")
        self.risk = risk or RiskManager()

    # ------------------------------------------------------------------ helpers
    def contract(self, symbol) -> FuturesContract:
        if self.contracts is not None:
            return self.contracts[symbol]
        return self.default_contract

    def _fill(self, order: Order, lots, price, ts_exec, reason):
        c = self.contract(order.symbol)
        fees = float(self.costs(order.side, lots, price, c))
        before = self.pos
        self.cash -= order.side * lots * c.lot_size * c.multiplier * price + fees
        self.pos = before + order.side * lots
        self.fees_paid += fees
        order.apply_fill(lots, price)
        self.fills.append(Fill(order.id, order.symbol, order.side, lots, price, fees,
                               order.ts_created, int(ts_exec), reason))
        value = self.cash + self.pos * c.lot_size * c.multiplier * price
        if before == 0 and self.pos != 0:
            self._trip = {"entry_ts": int(ts_exec), "entry_price": price, "side": order.side,
                          "symbol": order.symbol, "start_value": value + fees}
        elif before != 0 and (self.pos == 0 or np.sign(self.pos) != np.sign(before)):
            self.trades.append({**self._trip, "exit_ts": int(ts_exec), "exit_price": price,
                                "exit_reason": reason, "pnl": value - self._trip["start_value"]})
            self._trip = None
            if self.pos != 0:
                self._trip = {"entry_ts": int(ts_exec), "entry_price": price, "side": order.side,
                              "symbol": order.symbol, "start_value": value}

    def _exec_price(self, side, ref_price, contract):
        cfg = self.cfg
        return ref_price + side * (cfg.slippage_ticks + cfg.spread_ticks / 2) * contract.tick_size

    def _market_now(self, side, lots, price_ref, ts_exec, reason, symbol, ts_decision):
        o = Order(symbol, side, lots, OrderType.MARKET, ts_created=ts_decision, tag=reason)
        o.status = OrderStatus.OPEN
        self.orders.append(o)
        self._fill(o, lots, self._exec_price(side, price_ref, self.contract(symbol)), ts_exec, reason)

    def _size(self, i, direction, stop):
        cfg, c = self.cfg, self.contract(self.sym[i])
        if direction == 0:
            return 0
        eq = max(self._equity_now, 0.0)
        if cfg.sizing == "fixed":
            lots = cfg.fixed_lots
        elif cfg.sizing == "risk":
            if stop is None or not np.isfinite(stop):
                return cfg.fixed_lots
            dist = abs(self.close[i] - stop)
            lots = atr_position_size(eq, cfg.risk_per_trade, dist, 1.0, c, cfg.max_lots)
        else:
            vol = self.ret_vol[i]
            if not np.isfinite(vol) or vol <= 0:
                return 0
            lots = vol_target_lots(eq, cfg.target_vol, vol, self.close[i], c, cfg.max_lots)
        cap = cfg.max_lots
        for lim in (self.risk.limits.max_order_lots, self.risk.limits.max_position_lots):
            if lim is not None:
                cap = min(cap, lim)              # size within limits; rejections = real violations
        return int(min(max(lots, 0), cap))

    def _after_flatten(self, i):
        if self.flatten_minutes is None:
            return False
        t = self.local_min[i]
        if self.open_minutes is None:
            return t >= self.flatten_minutes
        if self.open_minutes > self.flatten_minutes:          # e.g. flat 15:00 -> reopen 17:00
            return self.flatten_minutes <= t < self.open_minutes
        return t >= self.flatten_minutes or t < self.open_minutes   # e.g. flat 15:20 -> reopen 09:15

    # ------------------------------------------------------------------ main loop
    def run(self) -> BacktestResult:
        b, cfg = self.bars, self.cfg
        n = len(b)
        self.sym = b["instrument"].astype(str).to_numpy()
        self.open, self.high, self.low, self.close = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        vol = b["volume"].to_numpy(float) if "volume" in b else np.full(n, np.nan)
        next_close = b["next_close"].to_numpy(float) if "next_close" in b else np.full(n, np.nan)
        ts = b["ts_event"].to_numpy(np.int64)
        step = int(np.median(np.diff(ts))) if n > 1 else 0
        bar_end = ts + step                       # decision time = bar close
        local = pd.to_datetime(ts, utc=True).tz_convert(cfg.session_tz)
        self.local_min = np.asarray(local.hour * 60 + local.minute)
        day = np.asarray(local.date)
        self.flatten_minutes = self.open_minutes = None
        if cfg.flatten_time:
            hh, mm = map(int, cfg.flatten_time.split(":"))
            self.flatten_minutes = hh * 60 + mm
        if cfg.session_open:
            hh, mm = map(int, cfg.session_open.split(":"))
            self.open_minutes = hh * 60 + mm
        px = b["signal_close"] if "signal_close" in b and b["signal_close"].notna().any() else b["close"]
        self.ret_vol = (px.pct_change().rolling(cfg.vol_lookback).std() * np.sqrt(cfg.periods_per_year)).to_numpy()

        self.strategy.prepare(b)
        self.cash, self.pos, self.fees_paid = cfg.initial_capital, 0.0, 0.0
        self.fills, self.trades, self.orders = [], [], []
        self._trip = None
        pending: Order | None = None
        pending_bar = -1
        pending_sig = None
        stop = target = None
        protect_ts = 0                      # when the current stop/target was set (entry fill)
        rearm_block = 0
        equity = np.empty(n)
        peak = day_start = cfg.initial_capital
        self._equity_now = cfg.initial_capital

        for i in range(n):
            c = self.contract(self.sym[i])
            # --- 1a) clock-based session flatten at the open
            if self._after_flatten(i):
                if pending is not None:
                    pending.status = OrderStatus.CANCELLED
                    pending = None
                if self.pos != 0:
                    self._market_now(-int(np.sign(self.pos)), abs(self.pos), self.open[i], ts[i],
                                     "session_flatten", self.sym[i], ts[i])
                    stop = target = None
            # --- 1b) working market order executes at this open
            if pending is not None and i >= pending_bar:
                if pending.symbol != self.sym[i]:          # contract rolled while working: drop
                    pending.status = OrderStatus.CANCELLED
                    pending = None
                else:
                    cap = pending.remaining
                    prev_vol = vol[i - 1] if i > 0 else np.nan      # known at this open; vol[i] is not
                    if cfg.max_participation is not None and np.isfinite(prev_vol) and prev_vol > 0:
                        cap = min(cap, np.floor(cfg.max_participation * prev_vol / c.lot_size))
                    if cap > 0:
                        was_flat = self.pos == 0
                        self._fill(pending, cap, self._exec_price(pending.side, self.open[i], c), ts[i],
                                   pending.tag)
                        if pending_sig is not None and (was_flat or np.sign(self.pos) == pending.side):
                            stop, target, protect_ts = pending_sig.stop, pending_sig.target, int(ts[i])
                        if self.pos == 0:
                            stop = target = None
                    if pending.remaining <= 1e-9:
                        pending = None
            # --- 2) protective exits inside the bar (stop before target)
            if self.pos != 0 and (stop is not None or target is not None):
                d = int(np.sign(self.pos))
                hit_stop = stop is not None and (self.low[i] <= stop if d > 0 else self.high[i] >= stop)
                hit_tgt = target is not None and (self.high[i] >= target if d > 0 else self.low[i] <= target)
                if hit_stop:
                    ref = min(self.open[i], stop) if d > 0 else max(self.open[i], stop)
                    self._market_now(-d, abs(self.pos), ref, ts[i], "stop", self.sym[i], protect_ts)
                elif hit_tgt:
                    ref = max(self.open[i], target) if d > 0 else min(self.open[i], target)
                    o = Order(self.sym[i], -d, abs(self.pos), OrderType.LIMIT, limit_price=target,
                              ts_created=protect_ts, tag="target")
                    self.orders.append(o)
                    self._fill(o, abs(self.pos), ref, ts[i], "target")   # limit: no slippage
                if hit_stop or hit_tgt:
                    stop = target = None
                    rearm_block = d
                    if pending is not None:
                        pending.status = OrderStatus.CANCELLED
                        pending = None
            # --- 3) close: mark, roll, risk
            eq = self.cash + self.pos * c.lot_size * c.multiplier * self.close[i]
            if i + 1 < n and self.sym[i + 1] != self.sym[i] and self.pos != 0:
                if not np.isfinite(next_close[i]):
                    raise ValueError(f"roll at bar {i} needs next_close for {self.sym[i + 1]}")
                d, lots = int(np.sign(self.pos)), abs(self.pos)
                self._market_now(-d, lots, self.close[i], bar_end[i], "roll_out", self.sym[i], bar_end[i])
                self._market_now(d, lots, next_close[i], bar_end[i], "roll_in", self.sym[i + 1], bar_end[i])
                shift = next_close[i] - self.close[i]
                stop = stop + shift if stop is not None else None
                target = target + shift if target is not None else None
                c = self.contract(self.sym[i + 1])
                eq = self.cash + self.pos * c.lot_size * c.multiplier * next_close[i]
            if i > 0 and day[i] != day[i - 1]:
                day_start = equity[i - 1]
            peak = max(peak, eq)
            self._equity_now = eq
            equity[i] = eq
            state = RiskState(eq, self.pos, self.close[i], day_start, peak)
            self.risk.update(state)
            if self.risk.killed and pending is not None and pending.tag != "kill_switch":
                pending.status = OrderStatus.CANCELLED          # no new risk once killed
                pending = None
            if self.risk.killed and self.pos != 0 and pending is None:
                o = Order(self.sym[i], -int(np.sign(self.pos)), abs(self.pos), ts_created=int(bar_end[i]),
                          tag="kill_switch")
                o.status = OrderStatus.OPEN
                self.orders.append(o)
                pending, pending_bar, pending_sig = o, i + cfg.latency_bars, None
                continue

            # --- 4) strategy decision on data up to this close
            sig = self.strategy.on_bar(i)
            if i < getattr(self.strategy, "warmup", 0) or sig is None or self.risk.killed:
                continue
            direction = int(sig.direction)
            if self._after_flatten(i):
                direction = 0
            if rearm_block:
                if direction == rearm_block:
                    direction = 0
                else:
                    rearm_block = 0
            cur_dir = int(np.sign(self.pos))
            if direction == cur_dir and cur_dir != 0:
                if pending is not None and pending.side != cur_dir:   # strategy no longer wants out
                    pending.status = OrderStatus.CANCELLED
                    pending = None
                continue                                  # keep position (and any order still building it)
            target_lots = direction * self._size(i, direction, sig.stop) if direction else 0
            delta = target_lots - self.pos
            need_side = int(np.sign(round(delta, 9)))
            if pending is not None:
                if need_side != 0 and pending.side == need_side:
                    continue                              # same-side order already working: keep its clock
                pending.status = OrderStatus.CANCELLED    # strategy changed its mind: replace working order
                pending = None
            if abs(delta) < 1e-9:
                continue
            side = int(np.sign(delta))
            o = Order(self.sym[i], side, abs(delta), OrderType.MARKET, ts_created=int(bar_end[i]),
                      tag="exit" if target_lots == 0 else "entry")
            err = o.validate()
            ok, reason = (False, err) if err else self.risk.check(side, abs(delta), state, c)
            self.orders.append(o)
            if not ok:
                o.status, o.reject_reason = OrderStatus.REJECTED, reason
                continue
            o.status = OrderStatus.OPEN
            pending, pending_bar, pending_sig = o, i + cfg.latency_bars, sig

        if pending is not None:
            pending.status = OrderStatus.EXPIRED
        return self._result(ts, bar_end, equity)

    def _result(self, ts, bar_end, equity):
        eq = pd.Series(equity, index=pd.to_datetime(bar_end, utc=True), name="equity")
        rets = eq.pct_change().fillna(eq.iloc[0] / self.cfg.initial_capital - 1)
        trades = pd.DataFrame(self.trades, columns=["entry_ts", "entry_price", "side", "symbol", "start_value",
                                                    "exit_ts", "exit_price", "exit_reason", "pnl"])
        fills = pd.DataFrame([f.__dict__ for f in self.fills])
        orders = pd.DataFrame([{k: (v.value if hasattr(v, "value") else v) for k, v in o.__dict__.items()}
                               for o in self.orders])
        stats = {"final_equity": float(eq.iloc[-1]), "net_pnl": float(eq.iloc[-1] - self.cfg.initial_capital),
                 "fees": self.fees_paid, "round_trips": len(trades), "fills": len(fills),
                 "rejected_orders": int((orders["status"] == "REJECTED").sum()) if len(orders) else 0,
                 "partial_fill_orders": int(((orders["filled_lots"] > 0) & (orders["filled_lots"] < orders["lots"])).sum())
                 if len(orders) else 0,
                 "open_position_lots": self.pos}
        open_trade = None
        if self._trip is not None and self.pos != 0:
            open_trade = {**self._trip, "lots": abs(self.pos), "mark_price": float(self.close[-1]),
                          "unrealized_pnl": float(eq.iloc[-1] - self._trip["start_value"])}
        return BacktestResult(eq, rets, trades, fills, orders, dict(self.risk.rejections), stats,
                              self.risk.kill_reason, open_trade)
