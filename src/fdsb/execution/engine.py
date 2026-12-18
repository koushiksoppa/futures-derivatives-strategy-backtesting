"""Multi-instrument event-driven execution engine.

``MultiInstrumentBacktester`` replays labelled events of many contracts
(futures and options, one exchange or several) in chronological order and
executes a strategy's orders against **each contract's own book**:

* one ``fdsb.tick.matcher.BookMatcher`` per contract - the same fill model as
  ``TickBacktester`` - with its own book, working orders, stale / halt state
  and random stream (seeded from the run seed and the contract key);
* orders are routed by contract key only, so an order can never execute
  against another instrument's book; cancels are routed to the contract of
  the order they cancel;
* one portfolio: cash in one currency, positions, fees and round trips per
  contract, equity marked at each contract's last mid.

Event loop (per event j of contract c at time t)
------------------------------------------------
1. Orders whose arrival time is strictly before t reach their contract's
   matcher (in (arrival, order id) order); an order whose contract is inside
   an unfinished multi-record exchange event waits for it to close.
2. The event updates contract c only (QUOTE / TRADE / CLEAR / STATUS).
3. Resting orders of c are checked against the trade / the new book.
4. Experimental stop orders of c are triggered by c's trades.
5. Portfolio equity is sampled on an exchange-time grid.
6. The strategy sees the event if c's book is complete, tradable and fresh.

Execution assumptions (all explicit, see ``MultiExecutionConfig`` and
``result.assumptions``): latency stages as in ``TickBacktester``; takers walk
displayed depth x ``liquidity_scale``; slippage in ticks on market orders
only; no queue-position model (a resting order fills only when the book
crosses it, or a trade prints through it, or - with ``touch_fill_prob`` -
at it); trades with an unknown aggressor do not fill resting orders unless
``unknown_aggressor="both_sides"``; our orders do not move later prices.

Inputs it refuses
-----------------
* candles (OHLC frames), order-level messages (rebuild the book first with
  ``fdsb.india.nse_book``), mixed data classes or granularities;
* broker snapshots (``depth_snapshot``, e.g. Kite) unless
  ``allow_depth_snapshot=True`` - results are then flagged as snapshot-based;
* NSE reconstructed books whose provenance does not state the modify-
  quantity reading (``"total"`` or ``"remaining"``);
* data failing the quality gate (``quality="gate"``, the default) - the
  report is attached to every result.

Prices come only from the events; no model (e.g. Black-76) price is ever
used as an execution price.
"""

from __future__ import annotations

import heapq
import zlib
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from fdsb.events.classification import DataClass, Granularity, LabelError, reject_candles
from fdsb.events.provenance import Provenance
from fdsb.events.quality import QualityThresholds, quality_report
from fdsb.events.replay import Source, replay
from fdsb.execution.spec import InstrumentSpec
from fdsb.tick.matcher import CANCEL, LIMIT, MARKET, BookMatcher, ExecutionConfig, Order
from fdsb.tick.schema import CLEAR, QUOTE, STATUS, TRADE, book_arrays, book_depth

STOP = "STOP"
TIFS = ("GTC", "IOC")
NSE_RECONSTRUCTED = "fao_book_reconstructed"


class ExecutionInputError(ValueError):
    """The input data or its provenance cannot be executed against safely."""


@dataclass
class MultiExecutionConfig(ExecutionConfig):
    unknown_aggressor: str = "ignore"          # "ignore" (conservative) or "both_sides" (TickBacktester)
    experimental_stop_orders: bool = False     # stop orders are refused unless enabled
    allow_depth_snapshot: bool = False         # broker snapshots are refused unless enabled
    quality: str = "gate"                      # "gate", "report" or "off" (explicit)
    quality_thresholds: QualityThresholds | None = None
    calendars: dict | None = None              # exchange -> calendar for the quality report
    equity_sample_ns: int = 1_000_000_000


@dataclass
class ExecOrder(Order):
    instrument: str = ""
    tif: str = "GTC"
    stop_px: float = float("nan")
    experimental: bool = False


@dataclass
class ExecFill:
    order_id: int
    instrument: str
    side: int
    qty: float
    price: float
    fee: float
    liquidity: str
    ts_event: int
    ts_observe: int
    ts_submit: int
    ts_arrival: int
    ts_exec: int
    replay_index: int


@dataclass
class MultiBacktestResult:
    fills: pd.DataFrame
    orders: pd.DataFrame
    positions: pd.DataFrame
    round_trips: pd.DataFrame
    equity: pd.Series
    stats: dict
    assumptions: dict
    data: dict
    quality: object | None = None


class BookView:
    """Read-only view of one contract's book for strategies."""

    def __init__(self, m: BookMatcher):
        self._m = m

    bid_px = property(lambda self: self._m.bid_px)
    bid_sz = property(lambda self: self._m.bid_sz)
    ask_px = property(lambda self: self._m.ask_px)
    ask_sz = property(lambda self: self._m.ask_sz)
    last_mid = property(lambda self: self._m.last_mid)
    tradable = property(lambda self: self._m.has_book() and self._m.can_match and not self._m.packet_open)


class MultiContext:
    """What a strategy can see and do: every contract's book, the portfolio, order entry."""

    def __init__(self, engine):
        self._e = engine

    @property
    def t(self):
        return self._e.t

    @property
    def instrument(self):
        return self._e.cur_key

    @property
    def event_type(self):
        return self._e.cur_etype

    @property
    def last_trade(self):
        return self._e.cur_trade

    @property
    def instruments(self):
        return list(self._e.specs)

    def book(self, key) -> BookView:
        return BookView(self._e.matchers[key])

    def position(self, key):
        return self._e.positions[key]

    @property
    def positions(self):
        return dict(self._e.positions)

    @property
    def cash(self):
        return self._e.cash

    def equity(self):
        return self._e.mark_equity()

    def order(self, order_id):
        """Read-only lookup of any order submitted in this run (live or finished)."""
        return self._e.order_by_id.get(order_id)

    def open_orders(self, key=None):
        return {i: o for m_key, m in self._e.matchers.items() if key in (None, m_key) for i, o in m.live.items()}

    def submit_market(self, key, side, lots):
        return self._e.submit(key, side, lots, MARKET, np.nan)

    def submit_limit(self, key, side, lots, price, tif="GTC"):
        return self._e.submit(key, side, lots, LIMIT, float(price), tif=tif)

    def submit_stop(self, key, side, lots, stop_px):
        """Stop-market order: EXPERIMENTAL, refused unless ``experimental_stop_orders`` is enabled."""
        return self._e.submit(key, side, lots, STOP, np.nan, stop_px=float(stop_px))

    def cancel(self, order_id):
        return self._e.submit(None, 0, 0, CANCEL, np.nan, target_id=order_id)


class MultiStrategy:
    def on_start(self, ctx):
        pass

    def on_event(self, ctx, instrument):
        raise NotImplementedError

    def on_fill(self, ctx, fill):
        pass


class MultiInstrumentBacktester:
    def __init__(self, events, strategy: MultiStrategy, instruments: Iterable[InstrumentSpec],
                 config: MultiExecutionConfig | None = None, initial_capital=1_000_000.0, clock="ts_event",
                 gate_packets=True, provenance: Provenance | Iterable[Provenance] | None = None):
        self.cfg = config or MultiExecutionConfig()
        if self.cfg.quality not in ("gate", "report", "off"):
            raise ValueError("quality must be 'gate', 'report' or 'off'")
        self.specs = {s.key: s for s in instruments}
        if not self.specs:
            raise ValueError("at least one InstrumentSpec is required")
        currencies = {s.currency for s in self.specs.values()}
        if len(currencies) > 1:
            raise ValueError(f"one portfolio currency is required, got {sorted(currencies)}")
        self.currency = currencies.pop()
        self.strategy, self.clock, self.gate_packets = strategy, clock, gate_packets
        self.initial_capital = float(initial_capital)
        self.provenance = [provenance] if isinstance(provenance, Provenance) else list(provenance or [])
        self.events = events
        self.quality = None
        if isinstance(events, pd.DataFrame):
            self._check_frame(events)
        elif not isinstance(events, Mapping):
            raise TypeError("events must be a labelled DataFrame or a mapping of replay sources")
        elif self.cfg.quality != "off":
            raise ExecutionInputError("streamed sources cannot be quality-gated here: gate the stored data with "
                                      "fdsb.events.quality first and pass quality='off' explicitly")

    # ------------------------------------------------------------------ input checks
    def _check_frame(self, ev: pd.DataFrame):
        reject_candles(ev.columns)
        ts = ev[self.clock].to_numpy(np.int64)
        if len(ts) > 1 and (np.diff(ts) < 0).any():
            raise ExecutionInputError(f"events must be in {self.clock} order - merge them with fdsb.events.replay")
        self._check_labels(ev)
        if self.cfg.quality != "off" and len(ev):
            self.quality = quality_report(ev, clock=self.clock, calendars=self.cfg.calendars)
            if self.cfg.quality == "gate":
                self.quality.gate(self.cfg.quality_thresholds)

    def _check_labels(self, chunk: pd.DataFrame):
        if "data_class" in chunk:
            dc = set(chunk["data_class"].dropna().unique())
            self._seen_class = getattr(self, "_seen_class", set()) | dc
            if len(self._seen_class) > 1:
                raise LabelError(f"events mix data classes {sorted(self._seen_class)}")
        elif "synthetic" in chunk:
            flags = set(chunk["synthetic"].astype(bool).unique())
            self._seen_flags = getattr(self, "_seen_flags", set()) | flags
            if len(self._seen_flags) > 1:
                raise LabelError("events mix synthetic and recorded rows")
        if "granularity" in chunk:
            g = set(chunk["granularity"].dropna().unique())
            self._seen_gran = getattr(self, "_seen_gran", set()) | g
            if len(self._seen_gran) > 1:
                raise LabelError(f"events mix granularities {sorted(self._seen_gran)}")
            if Granularity.ORDER_LEVEL.value in g:
                raise ExecutionInputError("order-level messages are not a book: rebuild books first "
                                          "(fdsb.india.nse_book.reconstruct_book)")
            if Granularity.DEPTH_SNAPSHOT.value in g and not self.cfg.allow_depth_snapshot:
                raise ExecutionInputError("depth_snapshot data (e.g. Kite) is conflated, not exchange ticks; "
                                          "pass allow_depth_snapshot=True to accept snapshot-based results")
        if "dataset" in chunk and NSE_RECONSTRUCTED in set(chunk["dataset"].dropna().unique()):
            mq = [p.extra.get("modify_quantity") for p in self.provenance if p.dataset == NSE_RECONSTRUCTED]
            if not mq or any(m not in ("total", "remaining") for m in mq):
                raise ExecutionInputError("NSE reconstructed books need their provenance with an explicit "
                                          "modify_quantity ('total' or 'remaining'); refusing to execute")

    # ------------------------------------------------------------------ orders
    def submit(self, key, side, lots, order_type, limit_px, tif="GTC", stop_px=np.nan, target_id=None):
        t = int(self.t)
        t_obs = t + self.cfg.md_latency_ns
        t_sub = t_obs + self.cfg.decision_latency_ns
        self.next_id += 1
        if order_type == CANCEL:
            tgt_key = self.order_instrument.get(target_id)
            o = ExecOrder(self.next_id, 0, 0.0, CANCEL, np.nan, t, t_obs, t_sub, t_sub + self.cfg.order_latency_ns,
                          target_id=target_id, instrument=tgt_key or "")
            o.status = "PENDING" if tgt_key else "REJECTED"
            o.reject_reason = None if tgt_key else "UNKNOWN_ORDER"
            self.all_orders.append(o)
            self.order_by_id[o.id] = o
            if tgt_key:
                heapq.heappush(self.pending, (o.ts_arrival, o.id, o))
            return o.id
        o = ExecOrder(self.next_id, int(side), float(lots), MARKET if order_type == STOP else order_type, limit_px,
                      t, t_obs, t_sub, t_sub + self.cfg.order_latency_ns, instrument=key or "", tif=tif,
                      stop_px=stop_px, experimental=order_type == STOP)
        self.all_orders.append(o)
        self.order_by_id[o.id] = o
        reason = self._submit_reject(key, side, lots, order_type, limit_px, tif, stop_px)
        if reason:
            o.status, o.reject_reason = "REJECTED", reason
            self.rejections[reason] += 1
            return o.id
        self.order_instrument[o.id] = key
        self.matchers[key].live[o.id] = o
        if order_type == STOP:
            o.status = "STOP_PENDING"
            self.stops[key][o.id] = o
        else:
            heapq.heappush(self.pending, (o.ts_arrival, o.id, o))
        return o.id

    def _submit_reject(self, key, side, lots, order_type, limit_px, tif, stop_px):
        if key not in self.specs:
            return "UNKNOWN_INSTRUMENT"
        if side not in (1, -1) or not lots > 0:
            return "INVALID_ORDER"
        if abs(lots - round(lots)) > 1e-9:
            return "NON_INTEGER_LOTS"
        if tif not in TIFS:
            return "INVALID_TIF"
        spec = self.specs[key]
        if order_type == LIMIT and (not np.isfinite(limit_px) or limit_px <= 0 or not spec.on_tick(limit_px)):
            return "OFF_TICK_OR_INVALID_PRICE"
        if order_type == STOP:
            if not self.cfg.experimental_stop_orders:
                return "STOP_ORDERS_DISABLED"
            if not np.isfinite(stop_px) or not spec.on_tick(stop_px):
                return "OFF_TICK_OR_INVALID_PRICE"
        return None

    def _arrive(self, o):
        m = self.matchers[o.instrument]
        if o.order_type != CANCEL and o.status == "PENDING":
            lim = self.specs[o.instrument].max_position_lots
            if lim is not None and abs(self.positions[o.instrument] + o.side * o.qty) > lim + 1e-9:
                o.status, o.reject_reason = "REJECTED", "POSITION_LIMIT"
                m.live.pop(o.id, None)
                self.rejections["POSITION_LIMIT"] += 1
                return
        if o.order_type == CANCEL:
            tgt = m.live.get(o.target_id)
            stop = self.stops[o.instrument].pop(o.target_id, None)
            if stop is not None:
                stop.status = "CANCELLED"
                m.live.pop(stop.id, None)
            elif tgt is None or tgt.status not in ("WORKING", "PENDING"):
                o.reject_reason = "TOO_LATE"              # already filled, rejected or expired
        before = o.status
        m.arrive(o)
        if o.order_type == MARKET and before == "PENDING" and o.filled == 0 and o.status == "CANCELLED":
            o.reject_reason = "NO_LIQUIDITY"
            self.rejections["NO_LIQUIDITY"] += 1
        elif o.status == "REJECTED":
            self.rejections[o.reject_reason] += 1

    def _trigger_stops(self, key, trade_px, t):
        for oid in list(self.stops[key]):
            o = self.stops[key][oid]
            if (o.side > 0 and trade_px >= o.stop_px) or (o.side < 0 and trade_px <= o.stop_px):
                del self.stops[key][oid]
                o.status = "PENDING"
                o.ts_arrival = max(int(t), o.ts_arrival)      # becomes a market order now
                heapq.heappush(self.pending, (o.ts_arrival, o.id, o))

    # ------------------------------------------------------------------ accounting
    def _fill_handler(self, key):
        spec = self.specs[key]

        def on_fill(o, qty, price, liquidity, ts_exec):
            fee = spec.cost(o.side, qty, price)
            pv = spec.point_value
            before = self.positions[key]
            self.cash -= o.side * qty * price * pv + fee
            self.positions[key] = before + o.side * qty
            self.fees[key] += fee
            self.traded[key] += qty
            o.filled += qty
            f = ExecFill(o.id, key, o.side, qty, price, fee, liquidity, o.ts_event, o.ts_observe, o.ts_submit,
                         o.ts_arrival, int(ts_exec), self.replay_index)
            self.fills.append(f)
            ep = self.episodes[key]
            after = self.positions[key]
            if before == 0 and after != 0:
                ep["ts"] = int(ts_exec)
                ep["cost"] = -o.side * qty * price * pv - fee            # cash flow of the trip so far
            elif before != 0:
                ep["cost"] += -o.side * qty * price * pv - fee
                if after == 0 or np.sign(after) != np.sign(before):
                    # close the trip at this price; a flip re-opens with the remainder
                    pnl = ep["cost"] + after * price * pv
                    self.round_trips.append({"instrument": key, "entry_ts": ep["ts"], "exit_ts": int(ts_exec),
                                             "side": int(np.sign(before)), "pnl": pnl})
                    if after != 0:
                        ep["ts"], ep["cost"] = int(ts_exec), -after * price * pv
            self.strategy.on_fill(self.ctx, f)
        return on_fill

    def mark_equity(self):
        value = self.cash
        for k, pos in self.positions.items():
            if pos:
                value += pos * self.matchers[k].last_mid * self.specs[k].point_value
        return value

    # ------------------------------------------------------------------ main loop
    def _chunks(self):
        if isinstance(self.events, pd.DataFrame):
            yield self.events
        else:
            srcs = {k: (s if isinstance(s, Source) else Source(s)) for k, s in self.events.items()}
            for chunk in replay(srcs, clock=self.clock):
                self._check_labels(chunk)
                reject_candles(chunk.columns)
                yield chunk

    def run(self) -> MultiBacktestResult:
        cfg = self.cfg
        self.cash = self.initial_capital
        self.positions = {k: 0.0 for k in self.specs}
        self.fees, self.traded = defaultdict(float), defaultdict(float)
        self.episodes = defaultdict(dict)
        self.pending, self.all_orders, self.fills, self.round_trips = [], [], [], []
        self.order_by_id = {}
        self.order_instrument, self.stops = {}, defaultdict(dict)
        self.rejections = defaultdict(int)
        self.next_id, self.t, self.replay_index = 0, 0, -1
        self.cur_key, self.cur_etype, self.cur_trade = None, -1, None
        self.matchers: dict[str, BookMatcher] = {}
        self.events_seen, self.events_ignored = defaultdict(int), defaultdict(int)
        self.ctx = MultiContext(self)
        eq_t, eq_v, next_sample = [], [], None
        depth = None
        started = False

        for chunk in self._chunks():
            if not len(chunk):
                continue
            if depth is None:
                depth = book_depth(chunk)
                for k, s in self.specs.items():
                    rng = np.random.default_rng([cfg.seed, zlib.crc32(k.encode())])
                    self.matchers[k] = BookMatcher(depth, s.tick_size, cfg, rng, self._fill_handler(k),
                                                   cfg.unknown_aggressor)
            if not started:
                self.strategy.on_start(self.ctx)
                started = True
            keys = chunk["instrument"].astype(object).to_numpy()
            ts = chunk[self.clock].to_numpy(np.int64)
            et_raw = chunk["event_type"].to_numpy()
            etype = np.select([et_raw == QUOTE, et_raw == TRADE, et_raw == CLEAR, et_raw == STATUS], [0, 1, 2, 3], -1)
            n = len(chunk)
            is_last = (chunk["is_last"].fillna(True).to_numpy(bool)
                       if self.gate_packets and "is_last" in chunk else np.ones(n, bool))
            is_trading = chunk["is_trading"].astype(float).to_numpy() if "is_trading" in chunk else np.full(n, np.nan)
            stale = chunk["stale"].fillna(False).to_numpy(bool) if "stale" in chunk else np.zeros(n, bool)
            bpx, bsz, apx, asz = book_arrays(chunk, depth)
            tpx = chunk["trade_px"].to_numpy(float) if "trade_px" in chunk else np.full(n, np.nan)
            tsz = chunk["trade_sz"].to_numpy(float) if "trade_sz" in chunk else np.full(n, np.nan)
            aggr = chunk["aggressor"].fillna(0).to_numpy(np.int64) if "aggressor" in chunk else np.zeros(n, np.int64)
            if next_sample is None:
                next_sample = int(ts[0])

            for j in range(n):
                key, t = keys[j], int(ts[j])
                self.replay_index += 1
                m = self.matchers.get(key)
                if m is None:                       # contract not configured: its events are ignored
                    self.events_ignored[key] += 1
                    continue
                self.events_seen[key] += 1
                self.t, self.cur_key, self.cur_etype = t, key, etype[j]

                # 1) arrivals strictly before this event, per contract packet gating
                deferred = []
                while self.pending and self.pending[0][0] < t:
                    item = heapq.heappop(self.pending)
                    if self.matchers[item[2].instrument].packet_open:
                        deferred.append(item)
                    else:
                        self._arrive(item[2])
                for item in deferred:
                    heapq.heappush(self.pending, item)

                # 2) apply the event to this contract only
                e = etype[j]
                if e == 3:
                    if not np.isnan(is_trading[j]):
                        m.trading = bool(is_trading[j])
                elif e == 2:
                    m.apply_clear()
                elif e == 0:
                    m.apply_quote(bpx[j], bsz[j], apx[j], asz[j])
                was_open = m.packet_open
                if e in (0, 1, 2):
                    m.packet_open = not is_last[j]
                m.stale = bool(stale[j])
                can_match = m.trading and not m.stale
                self.cur_trade = (tpx[j], tsz[j], int(aggr[j])) if e == 1 else None
                if e == 1 and m.resting and can_match:
                    m.check_resting_on_trade(tpx[j], tsz[j] * cfg.liquidity_scale, aggr[j], t)
                if e == 1 and self.stops[key] and can_match:
                    self._trigger_stops(key, tpx[j], t)
                book_closed = not m.packet_open and (e == 0 or (was_open and e in (1, 2)))
                if book_closed and m.resting and can_match:
                    m.check_resting_on_quote(t)

                # 3) equity on an exchange-time grid (only once every open position has a mark)
                if t >= next_sample and all(not p or not np.isnan(self.matchers[k].last_mid)
                                            for k, p in self.positions.items()):
                    eq_t.append(t)
                    eq_v.append(self.mark_equity())
                    next_sample = t + cfg.equity_sample_ns

                # 4) strategy
                if m.has_book() and not m.packet_open and m.trading and not m.stale:
                    self.strategy.on_event(self.ctx, key)

        for k, m in self.matchers.items():
            m.expire_all(o for _, _, o in self.pending if o.instrument == k)
            for o in self.stops[k].values():
                o.status = "EXPIRED"
        if eq_t:
            eq_t.append(self.t)
            eq_v.append(self.mark_equity())
        return self._result(eq_t, eq_v)

    def _result(self, eq_t, eq_v):
        fills = pd.DataFrame([asdict(f) for f in self.fills])
        orders = pd.DataFrame([{k: v for k, v in o.__dict__.items()} for o in self.all_orders
                               if o.order_type != CANCEL])
        rts = pd.DataFrame(self.round_trips, columns=["instrument", "entry_ts", "exit_ts", "side", "pnl"])
        equity = pd.Series(eq_v, index=pd.to_datetime(eq_t, utc=True), name="equity")
        equity = equity[~equity.index.duplicated(keep="last")]
        pos = []
        for k, s in self.specs.items():
            m = self.matchers.get(k)
            mid = m.last_mid if m is not None else np.nan
            pos.append({"instrument": k, "position_lots": self.positions.get(k, 0.0) if self.positions else 0.0,
                        "last_mid": mid, "lots_traded": self.traded.get(k, 0.0), "fees": self.fees.get(k, 0.0),
                        "events": self.events_seen.get(k, 0), "lot_size": s.lot_size, "multiplier": s.multiplier,
                        "tick_size": s.tick_size, "spec_source": s.source})
        positions = pd.DataFrame(pos)
        fees = float(fills["fee"].sum()) if len(fills) else 0.0
        net = float(equity.iloc[-1] - self.initial_capital) if len(equity) else 0.0
        stats = {
            "events": int(sum(self.events_seen.values())), "instruments": len(self.specs),
            "events_ignored": dict(self.events_ignored), "orders": len(orders), "fills": len(fills),
            "lots_traded": float(fills["qty"].sum()) if len(fills) else 0.0,
            "rejections": dict(self.rejections), "round_trips": len(rts), "fees": fees,
            "net_pnl": net, "gross_pnl": net + fees, "currency": self.currency,
        }
        data = {"data_class": sorted(getattr(self, "_seen_class", set())) or
                ([DataClass.SYNTHETIC.value] if getattr(self, "_seen_flags", set()) == {True} else []),
                "granularity": sorted(getattr(self, "_seen_gran", set())),
                "snapshot_based": Granularity.DEPTH_SNAPSHOT.value in getattr(self, "_seen_gran", set()),
                "provenance": [p.header() for p in self.provenance]}
        return MultiBacktestResult(fills, orders, positions, rts, equity, stats, self.assumptions(), data, self.quality)

    def assumptions(self) -> dict:
        c = self.cfg
        return {
            "latency_ns": {"market_data": c.md_latency_ns, "decision": c.decision_latency_ns, "order": c.order_latency_ns},
            "slippage_ticks_market_orders": c.slippage_ticks,
            "liquidity_scale": c.liquidity_scale,
            "queue_model": "none - resting orders fill only when crossed or traded through; touch fills with "
                           f"probability {c.touch_fill_prob} (assumption; exchange queue priority NOT verified)",
            "passive_fill_prob": c.passive_fill_prob,
            "unknown_aggressor": c.unknown_aggressor,
            "stop_orders": "EXPERIMENTAL (trigger on own-contract trade prints)" if c.experimental_stop_orders
                           else "disabled",
            "ioc": "unfilled remainder cancelled on arrival",
            "market_impact": "none - own trades do not move later prices",
            "costs": {k: (s.source or "spec") + (" / custom fee model" if s.fee is not None else
                                                f" / {s.fee_per_lot} per lot") for k, s in self.specs.items()},
            "execution_prices": "event book / trade prices only; no model prices",
            "seed": c.seed,
        }
