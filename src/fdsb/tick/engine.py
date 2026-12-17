"""Event-driven tick-by-tick backtester.

Event loop (exchange-time order, one iteration per event j at time t_j):

1. **Order arrival.** Every pending order whose arrival time is strictly
   earlier than t_j reaches the matching engine and executes against the
   book as it stood at its arrival (i.e. after all events with
   ts <= arrival). Market orders and the marketable part of limit orders
   take liquidity level by level; the rest of a limit order rests.
2. **Apply event j.** QUOTE rows replace the book; TRADE rows are checked
   against resting limit orders.
3. **Strategy.** ``on_event`` observes the book after event j and may
   submit / cancel orders. They are stamped::

       ts_event   = t_j                          (market event)
       ts_observe = t_j + md_latency             (strategy observation)
       ts_submit  = ts_observe + decision_latency (order leaves strategy)
       ts_arrival = ts_submit + order_latency     (order reaches exchange)
       ts_exec    = time of the fill              (>= ts_arrival)

Because orders only execute before an event with a *strictly later*
timestamp, an order can never trade on information from the event that
triggered it or on anything earlier (no same-event fills, no look-ahead).

Fill model (explicit simplifications - no queue-position modelling):
* Takers walk displayed depth (x ``liquidity_scale``); un-fillable market
  quantity is cancelled (IOC), so thin books produce partial fills.
* A resting buy limit at L fills when a later quote shows asks <= L
  (book crossed through us) or a seller-initiated trade prints *below* L
  (trade-through), size-capped by the available quantity. Prints *at* L
  fill only with probability ``touch_fill_prob`` (default 0: we assume
  we are at the back of the queue).
* Slippage adds ``slippage_ticks`` adverse ticks to market-order fills
  (never to limit orders); fees are commission + exchange fee per contract
  per side.
* Real-data safeguards (active only when the columns exist, so synthetic
  runs are unchanged): with ``is_last`` (vendor F_LAST) the engine never
  matches orders or calls the strategy on a half-applied multi-record
  exchange event; CLEAR empties the book; STATUS rows with
  ``is_trading == False`` and rows flagged ``stale`` (see
  ``validation.flag_stale_quotes``) reject arriving orders, suspend passive
  fills and suspend strategy decisions. ``clock="ts_recv"`` replays on the
  vendor capture clock (monotonic per instrument for Databento files).
* Replay limitation: recorded data does not contain our orders. Liquidity
  we take is removed from the *current* book only until the next QUOTE,
  which restores the recorded sizes; our trades do not move later prices.
  Results are therefore only meaningful for sizes that are small relative
  to displayed depth.
"""

import heapq
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fdsb.contracts import ContractSpec, get_contract
from fdsb.tick.schema import QUOTE, TRADE, CLEAR, STATUS, book_arrays, book_depth

MARKET, LIMIT, CANCEL = "MARKET", "LIMIT", "CANCEL"


@dataclass
class ExecutionConfig:
    md_latency_ns: int = 0
    decision_latency_ns: int = 0
    order_latency_ns: int = 1_000_000          # 1 ms strategy -> exchange
    slippage_ticks: float = 0.0
    commission_per_contract: float | None = None  # None -> contract spec
    exchange_fee_per_contract: float = 0.0
    liquidity_scale: float = 1.0
    touch_fill_prob: float = 0.0
    passive_fill_prob: float = 1.0
    seed: int = 0


@dataclass
class Order:
    id: int
    side: int            # +1 buy, -1 sell
    qty: float
    order_type: str
    limit_px: float
    ts_event: int
    ts_observe: int
    ts_submit: int
    ts_arrival: int
    filled: float = 0.0
    status: str = "PENDING"   # PENDING -> WORKING -> FILLED / CANCELLED / PARTIAL_CANCELLED
    target_id: int | None = None  # for cancel requests
    reject_reason: str | None = None

    @property
    def remaining(self):
        return self.qty - self.filled


@dataclass
class Fill:
    order_id: int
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
    event_index: int


@dataclass
class TickBacktestResult:
    fills: pd.DataFrame
    orders: pd.DataFrame
    round_trips: pd.DataFrame
    equity: pd.Series
    stats: dict = field(default_factory=dict)


class Context:
    """What a strategy can see and do at an event."""

    def __init__(self, engine):
        self._e = engine

    # market state (after the current event)
    @property
    def index(self):
        return self._e.j

    @property
    def t(self):
        return int(self._e.ts[self._e.j])

    @property
    def event_type(self):
        return self._e.etype[self._e.j]

    @property
    def bid_px(self):
        return self._e.cur_bid_px

    @property
    def bid_sz(self):
        return self._e.cur_bid_sz

    @property
    def ask_px(self):
        return self._e.cur_ask_px

    @property
    def ask_sz(self):
        return self._e.cur_ask_sz

    @property
    def last_trade(self):
        j = self._e.j
        if self._e.etype[j] != 1:
            return None
        return self._e.trade_px[j], self._e.trade_sz[j], self._e.aggr[j]

    # account
    @property
    def position(self):
        return self._e.position

    @property
    def open_orders(self):
        return {o.id: o for o in self._e.live_orders.values()}

    def equity(self):
        return self._e.mark_equity()

    # actions
    def submit_market(self, side, qty):
        return self._e.submit(side, qty, MARKET, np.nan)

    def submit_limit(self, side, qty, price):
        return self._e.submit(side, qty, LIMIT, float(price))

    def cancel(self, order_id):
        return self._e.submit(0, 0, CANCEL, np.nan, target_id=order_id)


class TickStrategy:
    def on_start(self, ctx):
        pass

    def on_event(self, ctx):
        raise NotImplementedError

    def on_fill(self, ctx, fill):
        pass


class TickBacktester:
    def __init__(self, events: pd.DataFrame, strategy: TickStrategy, contract="ES=F",
                 config: ExecutionConfig | None = None, initial_capital=1_000_000.0,
                 equity_sample_ns=1_000_000_000, clock="ts_event", gate_packets=True):
        if "synthetic" in events.columns and events["synthetic"].nunique(dropna=False) > 1:
            raise ValueError("events mix real and synthetic rows - keep data classes separate")
        ts = events[clock].to_numpy(np.int64)
        if len(ts) > 1 and (np.diff(ts) < 0).any():
            raise ValueError(f"events must be sorted by {clock} - run validate_events() first")
        self.spec = contract if isinstance(contract, ContractSpec) else get_contract(contract)
        self.cfg = config or ExecutionConfig()
        self.strategy = strategy
        self.ts = ts
        et = events["event_type"].to_numpy()
        self.etype = np.select([et == QUOTE, et == TRADE, et == CLEAR, et == STATUS], [0, 1, 2, 3], -1)
        n = len(events)
        self.is_last = (events["is_last"].fillna(True).to_numpy(bool)
                        if gate_packets and "is_last" in events.columns else np.ones(n, bool))
        self.is_trading = (events["is_trading"].astype("float").to_numpy()
                           if "is_trading" in events.columns else np.full(n, np.nan))
        self.stale = (events["stale"].fillna(False).to_numpy(bool)
                      if "stale" in events.columns else np.zeros(n, bool))
        self.depth = book_depth(events)
        self.bpx, self.bsz, self.apx, self.asz = book_arrays(events, self.depth)
        self.trade_px = events["trade_px"].to_numpy(float)
        self.trade_sz = events["trade_sz"].to_numpy(float)
        self.aggr = events["aggressor"].fillna(0).to_numpy(np.int64)

        self.initial_capital = float(initial_capital)
        self.equity_sample_ns = int(equity_sample_ns)
        self.rng = np.random.default_rng(self.cfg.seed)
        fee = self.spec.commission if self.cfg.commission_per_contract is None \
            else self.cfg.commission_per_contract
        self.fee_per_contract = fee + self.cfg.exchange_fee_per_contract

    # ------------------------------------------------------------------ helpers
    def mark_equity(self):
        mid = 0.5 * (self.cur_bid_px[0] + self.cur_ask_px[0])
        if np.isnan(mid):
            mid = self.last_mid
        return self.cash + self.position * mid * self.spec.multiplier

    def submit(self, side, qty, order_type, limit_px, target_id=None):
        t = int(self.ts[self.j])
        t_obs = t + self.cfg.md_latency_ns
        t_sub = t_obs + self.cfg.decision_latency_ns
        self.next_id += 1
        o = Order(self.next_id, int(side), float(qty), order_type, limit_px,
                  t, t_obs, t_sub, t_sub + self.cfg.order_latency_ns, target_id=target_id)
        if order_type != CANCEL:
            if qty <= 0 or side not in (1, -1):
                raise ValueError("orders need side +1/-1 and positive quantity")
            self.live_orders[o.id] = o
        heapq.heappush(self.pending, (o.ts_arrival, o.id, o))
        self.all_orders.append(o)
        return o.id

    def _record_fill(self, o, qty, price, liquidity, ts_exec):
        fee = qty * self.fee_per_contract
        mult = self.spec.multiplier
        before = self.position
        self.cash -= o.side * qty * price * mult + fee
        self.position = before + o.side * qty
        o.filled += qty
        f = Fill(o.id, o.side, qty, price, fee, liquidity, o.ts_event, o.ts_observe,
                 o.ts_submit, o.ts_arrival, int(ts_exec), self.j)
        self.fills.append(f)

        # round-trip bookkeeping (episode = from flat to flat / sign flip)
        if before == 0 and self.position != 0:
            # value just before the entry fill (so the entry fee counts against the trip)
            self.episode_start_ts = int(ts_exec)
            self.episode_start_value = self.cash + self.position * price * mult + fee
        elif before != 0 and (self.position == 0 or np.sign(self.position) != np.sign(before)):
            value = self.cash + self.position * price * mult
            self.round_trips.append({
                "entry_ts": self.episode_start_ts, "exit_ts": int(ts_exec),
                "side": int(np.sign(before)), "pnl": value - self.episode_start_value,
            })
            if self.position != 0:                 # flipped: new trip starts here
                self.episode_start_ts = int(ts_exec)
                self.episode_start_value = value
        self.strategy.on_fill(self.ctx, f)

    def _take(self, o, ts_exec, limit_px=np.nan):
        """Walk displayed depth on the opposite side; returns filled qty."""
        px, avail = (self.cur_ask_px, self.avail_ask) if o.side > 0 else (self.cur_bid_px, self.avail_bid)
        tick = self.spec.tick_size
        done = 0.0
        for k in range(self.depth):
            if o.remaining <= 1e-12:
                break
            p = px[k]
            if np.isnan(p) or avail[k] <= 0:
                continue
            if not np.isnan(limit_px) and (p > limit_px if o.side > 0 else p < limit_px):
                break
            q = min(o.remaining, avail[k])
            avail[k] -= q
            # slippage applies to market orders only; a limit never fills beyond its price
            slip = self.cfg.slippage_ticks * tick if o.order_type == MARKET else 0.0
            self._record_fill(o, q, p + o.side * slip, "TAKER", ts_exec)
            done += q
        return done

    def _arrive(self, o):
        if o.order_type == CANCEL:
            tgt = self.live_orders.get(o.target_id)
            if tgt is not None and tgt.status in ("WORKING", "PENDING"):
                tgt.status = "CANCELLED" if tgt.filled == 0 else "PARTIAL_CANCELLED"
                self.live_orders.pop(tgt.id, None)
                self.resting.pop(tgt.id, None)
            o.status = "DONE"
            return
        if o.status != "PENDING":          # cancelled while in flight
            return
        reason = ("NOT_TRADING" if not self.trading else "STALE_BOOK" if self.cur_stale
                  else "NO_BOOK" if np.isnan(self.cur_bid_px[0]) and np.isnan(self.cur_ask_px[0]) else None)
        if reason:
            o.status, o.reject_reason = "REJECTED", reason
            self.live_orders.pop(o.id, None)
            return
        if o.order_type == MARKET:
            self._take(o, o.ts_arrival)
            o.status = "FILLED" if o.remaining <= 1e-12 else (
                "PARTIAL_CANCELLED" if o.filled > 0 else "CANCELLED")
            self.live_orders.pop(o.id, None)
        else:
            self._take(o, o.ts_arrival, o.limit_px)
            if o.remaining <= 1e-12:
                o.status = "FILLED"
                self.live_orders.pop(o.id, None)
            else:
                o.status = "WORKING"
                self.resting[o.id] = o

    def _passive_allowed(self):
        return self.cfg.passive_fill_prob >= 1.0 or self.rng.random() < self.cfg.passive_fill_prob

    def _check_resting_on_quote(self, t):
        for oid in list(self.resting):
            o = self.resting[oid]
            if o.side > 0:
                cross = (self.cur_ask_px <= o.limit_px) & ~np.isnan(self.cur_ask_px)
                avail = self.avail_ask
            else:
                cross = (self.cur_bid_px >= o.limit_px) & ~np.isnan(self.cur_bid_px)
                avail = self.avail_bid
            qty_avail = float(avail[cross].sum())
            if qty_avail <= 0 or not self._passive_allowed():
                continue
            q = min(o.remaining, qty_avail)
            left = q
            for k in np.flatnonzero(cross):
                use = min(left, avail[k])
                avail[k] -= use
                left -= use
            self._record_fill(o, q, o.limit_px, "MAKER", t)
            if o.remaining <= 1e-12:
                o.status = "FILLED"
                self.resting.pop(oid)
                self.live_orders.pop(oid, None)

    def _check_resting_on_trade(self, j, t):
        p, sz, ag = self.trade_px[j], self.trade_sz[j] * self.cfg.liquidity_scale, self.aggr[j]
        for oid in list(self.resting):
            o = self.resting[oid]
            if o.side > 0:
                through, at = p < o.limit_px, p == o.limit_px
                hits_us = ag <= 0          # seller-initiated or unknown
            else:
                through, at = p > o.limit_px, p == o.limit_px
                hits_us = ag >= 0
            if not hits_us:
                continue
            if through:
                ok = self._passive_allowed()
            elif at and self.cfg.touch_fill_prob > 0:
                ok = self.rng.random() < self.cfg.touch_fill_prob and self._passive_allowed()
            else:
                ok = False
            if not ok:
                continue
            q = min(o.remaining, sz)
            if q <= 0:
                continue
            self._record_fill(o, q, o.limit_px, "MAKER", t)
            if o.remaining <= 1e-12:
                o.status = "FILLED"
                self.resting.pop(oid)
                self.live_orders.pop(oid, None)

    # ------------------------------------------------------------------ main loop
    def run(self) -> TickBacktestResult:
        n = len(self.ts)
        d = self.depth
        self.cur_bid_px = np.full(d, np.nan)
        self.cur_ask_px = np.full(d, np.nan)
        self.cur_bid_sz = np.zeros(d)
        self.cur_ask_sz = np.zeros(d)
        self.avail_bid = np.zeros(d)
        self.avail_ask = np.zeros(d)
        self.cash = self.initial_capital
        self.position = 0.0
        self.last_mid = np.nan
        self.pending, self.live_orders, self.resting = [], {}, {}
        self.all_orders, self.fills, self.round_trips = [], [], []
        self.next_id = 0
        self.episode_start_ts, self.episode_start_value = 0, 0.0
        self.j = 0
        self.trading, self.cur_stale, self.packet_open = True, False, False
        self.ctx = Context(self)
        eq_t, eq_v = [], []
        next_sample = self.ts[0] if n else 0

        self.strategy.on_start(self.ctx)
        for j in range(n):
            self.j = j
            t = self.ts[j]

            # 1) orders that reached the exchange before this event
            #    (never in the middle of a multi-record exchange event)
            while self.pending and self.pending[0][0] < t and not self.packet_open:
                _, _, o = heapq.heappop(self.pending)
                self._arrive(o)

            # 2) apply the event
            et = self.etype[j]
            if et == 3:
                if not np.isnan(self.is_trading[j]):
                    self.trading = bool(self.is_trading[j])
            elif et == 2:
                self.cur_bid_px = np.full(d, np.nan)
                self.cur_ask_px = np.full(d, np.nan)
                self.cur_bid_sz, self.cur_ask_sz = np.zeros(d), np.zeros(d)
                self.avail_bid, self.avail_ask = np.zeros(d), np.zeros(d)
            elif et == 0:
                self.cur_bid_px = self.bpx[j].copy()
                self.cur_ask_px = self.apx[j].copy()
                self.cur_bid_sz = np.nan_to_num(self.bsz[j])
                self.cur_ask_sz = np.nan_to_num(self.asz[j])
                self.avail_bid = self.cur_bid_sz * self.cfg.liquidity_scale
                self.avail_ask = self.cur_ask_sz * self.cfg.liquidity_scale
                mid = 0.5 * (self.cur_bid_px[0] + self.cur_ask_px[0])
                if not np.isnan(mid):
                    self.last_mid = mid
            was_open = self.packet_open
            if et in (0, 1, 2):
                self.packet_open = not self.is_last[j]
            self.cur_stale = self.stale[j]
            can_match = self.trading and not self.cur_stale
            if et == 1 and self.resting and can_match:
                self._check_resting_on_trade(j, t)
            # crossing check against the book once it is consistent: after a complete
            # QUOTE, or when a multi-record exchange event closes on a non-QUOTE record
            book_closed = not self.packet_open and (et == 0 or (was_open and et in (1, 2)))
            if book_closed and self.resting and can_match:
                self._check_resting_on_quote(t)

            # 3) equity sampling on an exchange-time grid
            if t >= next_sample and not np.isnan(self.last_mid):
                eq_t.append(t)
                eq_v.append(self.mark_equity())
                next_sample = t + self.equity_sample_ns

            # 4) strategy decision (only on a complete, tradable, non-stale book)
            if (not np.isnan(self.cur_bid_px[0]) and not self.packet_open
                    and self.trading and not self.cur_stale):
                self.strategy.on_event(self.ctx)

        # orders still in flight at the end of data never reach the exchange
        for _, _, o in self.pending:
            if o.status == "PENDING":
                o.status = "EXPIRED"
        for o in self.resting.values():
            o.status = "EXPIRED"
        if n:
            eq_t.append(int(self.ts[-1]))
            eq_v.append(self.mark_equity())

        return self._result(eq_t, eq_v)

    def _result(self, eq_t, eq_v):
        fills = pd.DataFrame([f.__dict__ for f in self.fills])
        orders = pd.DataFrame([{k: v for k, v in o.__dict__.items()} for o in self.all_orders
                               if o.order_type != CANCEL])
        rts = pd.DataFrame(self.round_trips, columns=["entry_ts", "exit_ts", "side", "pnl"])
        equity = pd.Series(eq_v, index=pd.to_datetime(eq_t, utc=True), name="equity")
        equity = equity[~equity.index.duplicated(keep="last")]

        fees = float(fills["fee"].sum()) if len(fills) else 0.0
        net = float(equity.iloc[-1] - self.initial_capital) if len(equity) else 0.0
        wins = rts["pnl"][rts["pnl"] > 0].sum()
        losses = -rts["pnl"][rts["pnl"] < 0].sum()
        lim = orders[orders["order_type"] == LIMIT] if len(orders) else orders
        stats = {
            "events": len(self.ts),
            "orders": len(orders),
            "fills": len(fills),
            "contracts_traded": float(fills["qty"].sum()) if len(fills) else 0.0,
            "partial_fills": int((orders["status"] == "PARTIAL_CANCELLED").sum()) if len(orders) else 0,
            "limit_fill_ratio": float((lim["filled"] > 0).mean()) if len(lim) else np.nan,
            "round_trips": len(rts),
            "win_rate": float((rts["pnl"] > 0).mean()) if len(rts) else np.nan,
            "profit_factor": float(wins / losses) if losses > 0 else np.nan,
            "avg_trade_pnl": float(rts["pnl"].mean()) if len(rts) else np.nan,
            "fees": fees,
            "net_pnl": net,
            "gross_pnl": net + fees,
            "final_position": self.position,
        }
        return TickBacktestResult(fills, orders, rts, equity, stats)
