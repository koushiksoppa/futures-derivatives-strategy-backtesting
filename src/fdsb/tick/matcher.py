"""Per-instrument book state and order matching, shared by the tick engines.

``BookMatcher`` holds one instrument's displayed book and its working
orders, and implements the fill model of ``fdsb.tick.engine`` (see that
module's docstring for the rules): order arrival with rejection on a halted,
stale or empty book; takers walking displayed depth (x ``liquidity_scale``);
resting limit orders filled when a later quote crosses them or a trade
prints through them; prints *at* the limit only with ``touch_fill_prob``.

It knows nothing about cash, positions or strategies: every execution is
reported through ``on_fill(order, qty, price, liquidity, ts_exec)``, and the
owning engine does the accounting. ``TickBacktester`` uses one matcher;
``fdsb.execution.MultiInstrumentBacktester`` uses one per contract, so an
order can only ever execute against its own instrument's book.

Two behaviours are configurable because they are assumptions, not facts:

``unknown_aggressor``  how a trade whose aggressor side is unknown (0)
                       affects resting orders. ``"both_sides"`` (the original
                       engine behaviour, kept for CME compatibility) lets it
                       fill resting orders on either side; ``"ignore"`` (the
                       conservative choice for feeds without an aggressor
                       flag, e.g. NSE) never fills a resting order from it -
                       only a crossing quote can.
time in force          orders carrying ``tif == "IOC"`` never rest: any
                       quantity not filled on arrival is cancelled at once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MARKET, LIMIT, CANCEL = "MARKET", "LIMIT", "CANCEL"
UNKNOWN_AGGRESSOR = ("both_sides", "ignore")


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


class BookMatcher:
    def __init__(self, depth: int, tick_size: float, config: ExecutionConfig, rng, on_fill,
                 unknown_aggressor: str = "both_sides"):
        if unknown_aggressor not in UNKNOWN_AGGRESSOR:
            raise ValueError(f"unknown_aggressor must be one of {UNKNOWN_AGGRESSOR}")
        self.depth, self.tick_size, self.cfg, self.rng = depth, tick_size, config, rng
        self.on_fill = on_fill
        self.unknown_aggressor = unknown_aggressor
        self.reset()

    def reset(self):
        d = self.depth
        self.bid_px = np.full(d, np.nan)
        self.ask_px = np.full(d, np.nan)
        self.bid_sz = np.zeros(d)
        self.ask_sz = np.zeros(d)
        self.avail_bid = np.zeros(d)
        self.avail_ask = np.zeros(d)
        self.last_mid = np.nan
        self.trading, self.stale, self.packet_open = True, False, False
        self.live, self.resting = {}, {}

    # ------------------------------------------------------------------ book updates
    def apply_quote(self, bpx, bsz, apx, asz):
        self.bid_px = bpx.copy()
        self.ask_px = apx.copy()
        self.bid_sz = np.nan_to_num(bsz)
        self.ask_sz = np.nan_to_num(asz)
        self.avail_bid = self.bid_sz * self.cfg.liquidity_scale
        self.avail_ask = self.ask_sz * self.cfg.liquidity_scale
        mid = 0.5 * (self.bid_px[0] + self.ask_px[0])
        if not np.isnan(mid):
            self.last_mid = mid

    def apply_clear(self):
        d = self.depth
        self.bid_px = np.full(d, np.nan)
        self.ask_px = np.full(d, np.nan)
        self.bid_sz, self.ask_sz = np.zeros(d), np.zeros(d)
        self.avail_bid, self.avail_ask = np.zeros(d), np.zeros(d)

    def has_book(self) -> bool:
        return not np.isnan(self.bid_px[0])

    @property
    def can_match(self) -> bool:
        return self.trading and not self.stale

    # ------------------------------------------------------------------ matching
    def take(self, o, ts_exec, limit_px=np.nan):
        """Walk displayed depth on the opposite side; returns filled qty."""
        px, avail = (self.ask_px, self.avail_ask) if o.side > 0 else (self.bid_px, self.avail_bid)
        tick = self.tick_size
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
            self.on_fill(o, q, p + o.side * slip, "TAKER", ts_exec)
            done += q
        return done

    def reject_reason(self):
        return ("NOT_TRADING" if not self.trading else "STALE_BOOK" if self.stale
                else "NO_BOOK" if np.isnan(self.bid_px[0]) and np.isnan(self.ask_px[0]) else None)

    def arrive(self, o):
        if o.order_type == CANCEL:
            tgt = self.live.get(o.target_id)
            if tgt is not None and tgt.status in ("WORKING", "PENDING"):
                tgt.status = "CANCELLED" if tgt.filled == 0 else "PARTIAL_CANCELLED"
                self.live.pop(tgt.id, None)
                self.resting.pop(tgt.id, None)
            o.status = "DONE"
            return
        if o.status != "PENDING":          # cancelled while in flight
            return
        reason = self.reject_reason()
        if reason:
            o.status, o.reject_reason = "REJECTED", reason
            self.live.pop(o.id, None)
            return
        if o.order_type == MARKET:
            self.take(o, o.ts_arrival)
            o.status = "FILLED" if o.remaining <= 1e-12 else (
                "PARTIAL_CANCELLED" if o.filled > 0 else "CANCELLED")
            self.live.pop(o.id, None)
        else:
            self.take(o, o.ts_arrival, o.limit_px)
            if o.remaining <= 1e-12:
                o.status = "FILLED"
                self.live.pop(o.id, None)
            elif getattr(o, "tif", "GTC") == "IOC":      # never rests
                o.status = "PARTIAL_CANCELLED" if o.filled > 0 else "CANCELLED"
                self.live.pop(o.id, None)
            else:
                o.status = "WORKING"
                self.resting[o.id] = o

    def _passive_allowed(self):
        return self.cfg.passive_fill_prob >= 1.0 or self.rng.random() < self.cfg.passive_fill_prob

    def check_resting_on_quote(self, t):
        for oid in list(self.resting):
            o = self.resting[oid]
            if o.side > 0:
                cross = (self.ask_px <= o.limit_px) & ~np.isnan(self.ask_px)
                avail = self.avail_ask
            else:
                cross = (self.bid_px >= o.limit_px) & ~np.isnan(self.bid_px)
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
            self.on_fill(o, q, o.limit_px, "MAKER", t)
            if o.remaining <= 1e-12:
                o.status = "FILLED"
                self.resting.pop(oid)
                self.live.pop(oid, None)

    def check_resting_on_trade(self, p, sz, ag, t):
        if ag == 0 and self.unknown_aggressor == "ignore":
            return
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
            self.on_fill(o, q, o.limit_px, "MAKER", t)
            if o.remaining <= 1e-12:
                o.status = "FILLED"
                self.resting.pop(oid)
                self.live.pop(oid, None)

    def expire_all(self, pending_orders=()):
        for o in pending_orders:
            if o.status == "PENDING":
                o.status = "EXPIRED"
        for o in self.resting.values():
            o.status = "EXPIRED"
