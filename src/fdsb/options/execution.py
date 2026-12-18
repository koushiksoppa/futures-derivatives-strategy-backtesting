"""Executing multi-leg option strategies on the multi-instrument engine.

Every leg is an ordinary order on its own contract, matched by that
contract's ``BookMatcher`` in ``fdsb.execution.MultiInstrumentBacktester``.
Legs fill at their own times and prices - simultaneity is never assumed - and
``MultiLegExecutor`` tracks each leg's fills, fees and slippage and derives
the strategy's state from them:

``COMPLETE``           every leg filled its full quantity
``PARTIAL``            some legs (or parts of legs) filled, the rest did not
``FAILED``             nothing filled (or the strategy could not be sent)
``UNWOUND``            (``all_or_unwind``) an incomplete entry was reversed
``UNWIND_INCOMPLETE``  the reversal itself did not fully fill
``WORKING``            orders still open

A strategy is never reported complete unless every leg is.

Execution policies
------------------
``simultaneous``   all legs are sent at once, each as its own order.
``sequential``     legging: leg 1 is sent, the next leg only after the previous
                   one filled completely; the first leg that does not fill
                   stops the sequence (``PARTIAL``).
``all_or_unwind``  all legs are sent as IOC orders; if any leg ends unfilled
                   or partly filled, the filled quantities are reversed with
                   market orders (costs and slippage of the unwind included).

Order pricing: market orders, or limit orders at the touch plus / minus
``limit_offset_ticks`` of the contract's tick (``tif`` GTC or IOC; GTC legs
can be cancelled after ``timeout_ns``). Costs, slippage settings and lot
sizes are those of the engine's ``InstrumentSpec``s.

Before anything is sent the executor refuses the whole strategy (``FAILED``,
no orders) when a leg's contract is not configured in the engine, has
expired (trade date after its expiry, from the exchange calendar), or has no
tradable book.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fdsb.events.calendar import get_calendar
from fdsb.events.contracts import ContractId
from fdsb.execution.engine import MultiStrategy
from fdsb.options.strategy import OptionLeg, OptionStrategy

POLICIES = ("simultaneous", "sequential", "all_or_unwind")
ORDER_TYPES = ("MARKET", "LIMIT")
TERMINAL = {"FILLED", "CANCELLED", "PARTIAL_CANCELLED", "REJECTED", "EXPIRED"}
_ids = itertools.count(1)


@dataclass
class LegExecution:
    leg: OptionLeg
    target_lots: float
    side: int
    order_ids: list = field(default_factory=list)
    filled_lots: float = 0.0
    notional: float = 0.0            # sum of qty * price (per-unit price x lots)
    fees: float = 0.0
    reference_px: float = float("nan")
    sent_ts: int | None = None
    status: str = "NOT_SENT"         # NOT_SENT, WORKING, FILLED, PARTIAL, UNFILLED
    reasons: list = field(default_factory=list)

    @property
    def avg_price(self) -> float:
        return self.notional / self.filled_lots if self.filled_lots else float("nan")

    @property
    def complete(self) -> bool:
        return self.filled_lots >= self.target_lots - 1e-9

    @property
    def slippage_per_unit(self) -> float:
        """Adverse price difference vs the mid at sending (positive = cost)."""
        return self.side * (self.avg_price - self.reference_px) if self.filled_lots else float("nan")


@dataclass
class StrategyOrder:
    id: int
    strategy: OptionStrategy
    policy: str
    legs: list
    created_ts: int
    status: str = "WORKING"
    unwind: list = field(default_factory=list)
    done_ts: int | None = None
    notes: list = field(default_factory=list)

    @property
    def is_complete(self) -> bool:
        return self.status == "COMPLETE"

    @property
    def is_final(self) -> bool:
        return self.status not in ("WORKING", "UNWINDING")

    def net_position(self) -> dict:
        """Signed lots held from this order per contract (entry fills minus unwind fills)."""
        pos = {}
        for le in self.legs + self.unwind:
            pos[le.leg.key] = pos.get(le.leg.key, 0.0) + le.side * le.filled_lots
        return {k: v for k, v in pos.items() if abs(v) > 1e-12}

    def executed_strategy(self) -> OptionStrategy | None:
        """The strategy actually held: filled legs at their average fill prices (None if nothing is held)."""
        pos = self.net_position()
        legs = [OptionLeg(le.leg.contract, int(np.sign(pos[le.leg.key])), abs(pos[le.leg.key]), le.leg.lot_size,
                          le.leg.multiplier, le.avg_price, le.leg.label)
                for le in self.legs if le.leg.key in pos]
        return OptionStrategy(f"{self.strategy.name} (executed)", tuple(legs)) if legs else None

    def summary(self) -> pd.DataFrame:
        rows = []
        for kind, group in (("entry", self.legs), ("unwind", self.unwind)):
            for le in group:
                rows.append({"part": kind, "contract": le.leg.key, "label": le.leg.label, "side": le.side,
                             "target_lots": le.target_lots, "filled_lots": le.filled_lots,
                             "avg_price": le.avg_price, "reference_mid": le.reference_px,
                             "slippage_per_unit": le.slippage_per_unit, "fees": le.fees, "status": le.status,
                             "reasons": ";".join(le.reasons)})
        return pd.DataFrame(rows)

    def cash_flow(self) -> float:
        """Premium cash from the fills (negative = paid) minus fees."""
        total = 0.0
        for le in self.legs + self.unwind:
            total -= le.side * le.notional * le.leg.lot_size * le.leg.multiplier + le.fees
        return total


class MultiLegExecutor:
    def __init__(self, specs, policy="simultaneous", order_type="MARKET", limit_offset_ticks=0, tif="IOC",
                 timeout_ns: int | None = None):
        if policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}")
        if order_type not in ORDER_TYPES:
            raise ValueError(f"order_type must be one of {ORDER_TYPES}")
        if tif not in ("GTC", "IOC"):
            raise ValueError("tif must be GTC or IOC")
        if policy == "all_or_unwind" and tif != "IOC" and order_type == "LIMIT":
            raise ValueError("all_or_unwind needs IOC legs (resting legs would never resolve)")
        self.specs = {s.key: s for s in specs}
        self.policy, self.order_type, self.offset, self.tif = policy, order_type, limit_offset_ticks, tif
        self.timeout_ns = timeout_ns
        self.orders: list[StrategyOrder] = []
        self._by_oid: dict[int, tuple] = {}
        self._ctx = None

    # ------------------------------------------------------------------ submission
    def submit(self, ctx, strategy: OptionStrategy, close: bool = False) -> StrategyOrder:
        self._ctx = ctx
        strat = strategy.reversed() if close else strategy
        so = StrategyOrder(next(_ids), strat, self.policy,
                           [LegExecution(lg, lg.lots, lg.side) for lg in strat.legs], int(ctx.t))
        self.orders.append(so)
        problems = self._precheck(ctx, strat)
        if problems:
            for le in so.legs:
                le.status = "UNFILLED"
                le.reasons += problems.get(le.leg.key, [])
            so.status, so.done_ts = "FAILED", int(ctx.t)
            so.notes.append("not sent: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in problems.items()))
            return so
        to_send = so.legs[:1] if self.policy == "sequential" else so.legs
        for le in to_send:
            self._send(ctx, so, le)
        return so

    def _precheck(self, ctx, strat) -> dict:
        problems = {}
        for lg in strat.legs:
            p = []
            if lg.key not in ctx.instruments or lg.key not in self.specs:
                p.append("contract not configured")
            else:
                spec = self.specs[lg.key]
                if abs(spec.lot_size - lg.lot_size) > 1e-9 or abs(spec.multiplier - lg.multiplier) > 1e-9:
                    p.append(f"leg lot size / multiplier {lg.lot_size}/{lg.multiplier} differ from the "
                             f"instrument spec {spec.lot_size}/{spec.multiplier}")
                c = ContractId.from_key(lg.key)
                today = pd.Timestamp(get_calendar(c.exchange).trade_date([int(ctx.t)])[0]).date()
                if c.expiry is not None and today > c.expiry:
                    p.append(f"contract expired on {c.expiry}")
                elif not ctx.book(lg.key).tradable:
                    p.append("no tradable book")
            if p:
                problems[lg.key] = p
        return problems

    def _send(self, ctx, so, le, side=None, lots=None, market=False):
        side = le.side if side is None else side
        lots = le.target_lots if lots is None else lots
        book = ctx.book(le.leg.key)
        le.reference_px = 0.5 * (book.bid_px[0] + book.ask_px[0])
        le.sent_ts = int(ctx.t)
        if market or self.order_type == "MARKET":
            oid = ctx.submit_market(le.leg.key, side, lots)
        else:
            tick = self.specs[le.leg.key].tick_size
            touch = book.ask_px[0] if side > 0 else book.bid_px[0]
            px = round(round((touch + side * self.offset * tick) / tick) * tick, 10)
            oid = ctx.submit_limit(le.leg.key, side, lots, px, tif=self.tif)
        le.order_ids.append(oid)
        le.status = "WORKING"
        self._by_oid[oid] = (so, le)

    # ------------------------------------------------------------------ callbacks from the host strategy
    def on_fill(self, ctx, fill):
        hit = self._by_oid.get(fill.order_id)
        if hit is None:
            return
        _, le = hit
        le.filled_lots += fill.qty
        le.notional += fill.qty * fill.price
        le.fees += fill.fee

    def on_event(self, ctx):
        for so in self.orders:
            if not so.is_final:
                self._advance(ctx, so)

    def finalize(self, ctx=None):
        """Read the final order states after the run (open orders end as EXPIRED)."""
        ctx = ctx or self._ctx
        if ctx is None:
            return
        for so in self.orders:
            if not so.is_final:
                self._advance(ctx, so, final=True)

    # ------------------------------------------------------------------ state machine
    def _leg_state(self, ctx, le, final=False):
        if le.status in ("NOT_SENT", "FILLED", "PARTIAL", "UNFILLED"):
            return
        orders = [ctx.order(i) for i in le.order_ids]
        if all(o is not None and o.status in TERMINAL for o in orders) or final:
            for o in orders:
                if o is not None and o.reject_reason:
                    le.reasons.append(o.reject_reason)
                elif o is not None and o.status in ("EXPIRED", "CANCELLED", "PARTIAL_CANCELLED"):
                    le.reasons.append(o.status)
                if o is not None and o.status not in TERMINAL:
                    le.reasons.append(f"still {o.status} at end of data")
            le.status = "FILLED" if le.complete else "PARTIAL" if le.filled_lots > 0 else "UNFILLED"
        elif self.timeout_ns is not None and int(ctx.t) - le.sent_ts >= self.timeout_ns:
            for o in orders:
                if o is not None and o.status in ("WORKING", "PENDING"):
                    ctx.cancel(o.id)
                    le.reasons.append("timeout cancel")

    def _advance(self, ctx, so, final=False):
        legs = so.unwind if so.status == "UNWINDING" else so.legs
        for le in legs:
            self._leg_state(ctx, le, final)
        if so.status == "UNWINDING":
            if all(le.status not in ("WORKING", "NOT_SENT") for le in so.unwind):
                so.status = "UNWOUND" if all(le.complete for le in so.unwind) else "UNWIND_INCOMPLETE"
                so.done_ts = int(ctx.t)
            return
        if self.policy == "sequential":
            current = next((le for le in so.legs if le.status in ("WORKING",)), None)
            if current is not None:
                return
            last = next((le for le in reversed(so.legs) if le.status != "NOT_SENT"), None)
            nxt = next((le for le in so.legs if le.status == "NOT_SENT"), None)
            if last is not None and last.status == "FILLED" and nxt is not None and not final:
                self._send(ctx, so, nxt)
                return
            for le in so.legs:
                if le.status == "NOT_SENT":
                    le.status = "UNFILLED"
                    le.reasons.append("not sent: an earlier leg did not fill")
            self._finish(ctx, so)
            return
        if any(le.status == "WORKING" for le in so.legs):
            return
        if self.policy == "all_or_unwind" and not all(le.complete for le in so.legs) \
                and any(le.filled_lots > 0 for le in so.legs) and not final:
            for le in so.legs:
                if le.filled_lots > 0:
                    ue = LegExecution(le.leg, le.filled_lots, -le.side)
                    so.unwind.append(ue)
                    self._send(ctx, so, ue, side=-le.side, lots=le.filled_lots, market=True)
            so.status = "UNWINDING"
            so.notes.append("incomplete entry: filled legs reversed with market orders")
            return
        self._finish(ctx, so)

    @staticmethod
    def _finish(ctx, so):
        if all(le.complete for le in so.legs):
            so.status = "COMPLETE"
        elif any(le.filled_lots > 0 for le in so.legs):
            so.status = "PARTIAL"
        else:
            so.status = "FAILED"
        so.done_ts = int(ctx.t)


class ScheduledStrategyRunner(MultiStrategy):
    """Opens (and optionally closes) option strategies at given times through a ``MultiLegExecutor``.

    ``schedule``: list of (time ns, "open" | "close", OptionStrategy). An action
    fires at the first event at or after its time once every leg's book is
    tradable (``wait_for_books``); a "close" reverses what the matching open
    actually filled (never the requested quantities)."""

    def __init__(self, executor: MultiLegExecutor, schedule, wait_for_books=True):
        self.ex = executor
        self.schedule = sorted(schedule, key=lambda a: a[0])
        self.wait = wait_for_books
        self.done = [False] * len(self.schedule)
        self.opened: dict[str, StrategyOrder] = {}
        self.ctx = None

    def on_start(self, ctx):
        self.ctx = ctx

    def on_event(self, ctx, instrument):
        for i, (t, action, strat) in enumerate(self.schedule):
            if self.done[i] or ctx.t < t:
                continue
            target = strat
            if action == "close":
                so = self.opened.get(strat.name)
                if so is None or not so.is_final:
                    continue
                target = so.executed_strategy()
                if target is None:
                    self.done[i] = True
                    continue
            if self.wait and not all(ctx.book(lg.key).tradable for lg in target.legs
                                     if lg.key in ctx.instruments):
                continue
            so = self.ex.submit(ctx, target, close=action == "close")
            if action == "open":
                self.opened[strat.name] = so
            self.done[i] = True
        self.ex.on_event(ctx)

    def on_fill(self, ctx, fill):
        self.ex.on_fill(ctx, fill)
