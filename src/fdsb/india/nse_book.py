"""Order-book reconstruction from NSE historical F&O order and trade files.

Input: the labelled events of ``fdsb.india.nse_hist`` - order messages (MBO
rows) and trades (TRADE rows) of the same trade date. Output: per-contract
price-level book snapshots (QUOTE rows, ``depth`` levels with order counts)
after every exchange timestamp at which a book changed, plus the trades with
an inferred aggressor. Rows are labelled ``reconstructed`` (or ``fixture``
when the inputs are fixtures) with the parents' raw-file hashes as
provenance.

Rules and the evidence behind them
----------------------------------
Measured on NSE's official F&O sample (common time window: 300,000 order
messages, 1,499 trades); see docs/NSE_HISTORICAL_DATA.md.

1. **Fills come from the trades file.** Fully filled orders receive no
   further order message, so each trade reduces the buy and the sell order
   by its quantity (orders reaching zero leave the book).
2. **The quantity on a modify is ambiguous** and is therefore a required,
   explicit choice (``modify_quantity``): ``"total"`` (new total order
   quantity; remaining = total - filled) or ``"remaining"`` (new open
   quantity). The specification does not say. In the sample, cancels after a
   partial fill repeat the last entered quantity (35 of 35) and several
   partially filled orders are later modified with an unchanged size - both
   readings fit those; one order is filled for more than its entered size
   under ``"total"`` but not under ``"remaining"``. ``BookReport`` counts the
   anomalies so the two readings can be compared on licensed data.
3. **Order numbers are unique per contract, not globally**: combination
   orders (spread / 2-leg / 3-leg) reuse one number across legs. Orders are
   keyed by (contract, order number).
4. **Combination orders are not in the outright book.** Their messages are
   skipped (counted); their fills reduce only the outright counterparty.
5. **Messages before trades at the same jiffy.** An aggressive entry is
   applied, then its trades; snapshots are taken only after every message of
   a timestamp, so the transient cross between the entry and its trades is
   never emitted. Crossed books that remain after a timestamp are flagged
   (``book_crossed``) and counted.
6. **Aggressor = the side whose order has a message at the trade's
   timestamp** (exactly one side in 98.9% of sample trades, neither never).
   When both or neither have one, the aggressor is 0 (unknown) and
   ``aggressor_basis`` says why.
7. **Market orders do not rest; IOC orders rest until their cancel** (the
   sample shows IOC entry -> cancel); **stop-loss orders rest only after a
   message without the stop flag** (activation; few cases in the sample -
   low evidence).
8. Priority (when a later queue-position model needs it): a modify that
   changes the price or increases the size loses priority, a size decrease
   keeps it - the usual exchange convention, *not verified* for NSE.

Anything that does not fit (cancel / modify / fill of an unknown order,
duplicate entry, fill larger than the order) is counted in
``BookReport.anomalies``, never repaired silently.
"""

from __future__ import annotations

import heapq
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fdsb.events.classification import DataClass, Granularity, LabelError, derived_class
from fdsb.events.contracts import ContractId
from fdsb.events.provenance import Provenance
from fdsb.events.replay import Source, frame_source, replay
from fdsb.events.schema import annotate, data_class_of
from fdsb.tick.book import L3Book
from fdsb.tick.schema import level_columns

SIDE = {"B": "B", "S": "A"}


@dataclass
class _Order:
    side: str
    price: float
    total: float
    filled: float = 0.0
    in_book: bool = False
    pending_stop: bool = False
    market: bool = False
    closed: bool = False


@dataclass
class BookReport:
    order_messages: int = 0
    trades: int = 0
    snapshots: int = 0
    crossed_snapshots: int = 0
    anomalies: dict = field(default_factory=lambda: defaultdict(int))
    counts: dict = field(default_factory=lambda: defaultdict(int))
    aggressor: dict = field(default_factory=lambda: defaultdict(int))
    passive_checked: int = 0
    passive_at_trade_price: int = 0
    window: tuple | None = None
    truncated: dict = field(default_factory=dict)

    def summary(self) -> dict:
        inferred = self.aggressor.get("buy", 0) + self.aggressor.get("sell", 0)
        return {"order_messages": self.order_messages, "trades": self.trades, "snapshots": self.snapshots,
                "crossed_snapshots": self.crossed_snapshots, "anomalies": dict(self.anomalies),
                "counts": dict(self.counts), "aggressor": dict(self.aggressor),
                "aggressor_inferred_share": inferred / self.trades if self.trades else float("nan"),
                "passive_at_trade_price_share": (self.passive_at_trade_price / self.passive_checked
                                                 if self.passive_checked else float("nan")),
                "window": self.window, "truncated": self.truncated}


def _common_window(orders, trades, window):
    if window not in ("strict", "common"):
        raise ValueError("window must be 'strict' or 'common'")
    o_end, t_end = int(orders["ts_event"].max()), int(trades["ts_event"].max()) if len(trades) else 0
    if window == "strict":
        if len(trades) and t_end > o_end:
            raise LabelError("trades extend beyond the last order message - the order file looks incomplete "
                             "(use window='common' only for samples / partial files)")
        return orders, trades, (int(orders["ts_event"].min()), o_end), {}
    end = min(o_end, t_end) if len(trades) else o_end
    o2, t2 = orders[orders["ts_event"] <= end], trades[trades["ts_event"] <= end]
    return o2, t2, (int(orders["ts_event"].min()), end), {"orders": len(orders) - len(o2),
                                                           "trades": len(trades) - len(t2)}


MODIFY_QUANTITY = ("total", "remaining")


def reconstruct_book(orders: pd.DataFrame, trades: pd.DataFrame, modify_quantity: str, depth=5, window="strict",
                     orders_provenance: Provenance | None = None, trades_provenance: Provenance | None = None):
    """Rebuild per-contract books. Returns (labelled events, BookReport, Provenance).

    ``modify_quantity`` ("total" or "remaining") must be chosen explicitly - see rule 2."""
    if modify_quantity not in MODIFY_QUANTITY:
        raise ValueError(f"modify_quantity must be one of {MODIFY_QUANTITY}")
    for name, df, et in (("orders", orders, "MBO"), ("trades", trades, "TRADE")):
        if len(df) and set(df["event_type"].unique()) != {et}:
            raise LabelError(f"{name} must contain only {et} rows")
    if len(orders) == 0:
        raise LabelError("no order messages to rebuild a book from")
    parents = [data_class_of(df) for df in (orders, trades) if len(df)]
    if len(set(parents)) != 1:
        raise LabelError(f"orders and trades have different data classes {sorted(p.value for p in parents)}")
    out_class = derived_class(parents[0])

    rep = BookReport()
    orders, trades, rep.window, rep.truncated = _common_window(orders, trades, window)
    books: dict[str, L3Book] = defaultdict(lambda: L3Book(fills_modify_book=True))
    meta: dict[tuple, _Order] = {}
    combos: set = set()
    rows: list[dict] = []

    group_ts, changed, msg_keys = None, set(), set()
    names = [(f"bid_px_{k:02d}", f"bid_sz_{k:02d}", f"bid_ct_{k:02d}",
              f"ask_px_{k:02d}", f"ask_sz_{k:02d}", f"ask_ct_{k:02d}") for k in range(depth)]
    nan = float("nan")

    def flush():
        # top-of-book from the L3 book's level totals: best `depth` levels without sorting every level
        for c in sorted(changed):
            b = books[c]
            bid_px = heapq.nlargest(depth, b.totals["B"])
            ask_px = heapq.nsmallest(depth, b.totals["A"])
            r = {"ts_event": group_ts, "instrument": c, "event_type": "QUOTE"}
            for k, (bp, bs, bc, ap, as_, ac) in enumerate(names):
                if k < len(bid_px):
                    p = bid_px[k]
                    r[bp], r[bs], r[bc] = p, b.totals["B"][p], len(b.queues["B"][p])
                else:
                    r[bp] = r[bs] = r[bc] = nan
                if k < len(ask_px):
                    p = ask_px[k]
                    r[ap], r[as_], r[ac] = p, b.totals["A"][p], len(b.queues["A"][p])
                else:
                    r[ap] = r[as_] = r[ac] = nan
            crossed = bool(bid_px and ask_px and bid_px[0] >= ask_px[0])
            r["book_crossed"] = crossed
            rep.crossed_snapshots += int(crossed)
            rep.snapshots += 1
            rows.append(r)

    cols_o = ["ts_event", "contract_key", "order_id", "side", "action", "price", "size", "spread_type",
              "is_market", "is_stop"]
    cols_t = ["ts_event", "contract_key", "buy_order_id", "sell_order_id", "trade_px", "trade_sz"] + \
             (["trade_id"] if "trade_id" in trades else [])
    # plain Python objects for the per-row loop (Arrow-backed strings are slow to index one by one)
    sources = {"0_orders": frame_source(orders[cols_o].astype({"contract_key": object, "side": object,
                                                               "action": object, "spread_type": object}), priority=0)}
    if len(trades):                                       # an order-only day (no trades) is valid input
        sources["1_trades"] = frame_source(trades[cols_t].astype({"contract_key": object}), priority=1)
    for chunk in replay(sources):
        for r in chunk.itertuples(index=False):
            ts, c = int(r.ts_event), r.contract_key
            if ts != group_ts:
                if group_ts is not None:
                    flush()
                group_ts, changed, msg_keys = ts, set(), set()
            if r.source_id == "0_orders":
                _order(r, c, books, meta, combos, rep, changed, msg_keys, modify_quantity)
            else:
                rows.append(_trade(r, c, ts, books, meta, combos, rep, changed, msg_keys))
    if group_ts is not None:
        flush()

    ev = pd.DataFrame(rows) if rows else pd.DataFrame({"ts_event": pd.Series([], dtype=np.int64),
                                                         "instrument": pd.Series([], dtype=object),
                                                         "event_type": pd.Series([], dtype=object)})
    for col in level_columns(depth, counts=True) + ["trade_px", "trade_sz", "aggressor", "book_crossed"]:
        if col not in ev:
            ev[col] = np.nan
    ev["aggressor"] = ev["aggressor"].fillna(0).astype(np.int8)
    ev["book_crossed"] = ev["book_crossed"].astype("boolean")
    ev["ts_recv"] = ev["ts_event"]
    ev["sequence"] = np.arange(len(ev), dtype=np.int64)

    parents_prov = [p for p in (orders_provenance, trades_provenance) if p is not None]
    derived = tuple(sorted({s.sha256 for p in parents_prov for s in p.source_files})) or ("nse_hist events",)
    prov = Provenance(provider="nse", dataset="fao_book_reconstructed", data_class=out_class,
                      granularity=Granularity.L1_TICK, adapter="fdsb.india.nse_book.reconstruct_book",
                      adapter_version="1", timestamp_source="exchange", timestamp_resolution_ns=15_259,
                      derived_from=derived,
                      notes=f"rebuilt from NSE order + trade files; depth {depth}; modify quantity read as "
                            f"{modify_quantity}; rules in fdsb.india.nse_book",
                      extra={"modify_quantity": modify_quantity, "aggressor": "inferred (unknown stays 0)",
                             "queue_priority": "unverified", "stop_activation": "experimental"})
    keys = ev["instrument"].unique()
    labelled = annotate(ev.drop(columns=["synthetic"], errors="ignore"), prov,
                        {k: ContractId.from_key(k) for k in keys})
    return labelled, rep, prov


def _order(r, c, books, meta, combos, rep, changed, msg_keys, modify_quantity):
    rep.order_messages += 1
    key = (c, int(r.order_id))
    msg_keys.add(key)
    if r.spread_type != "*":
        combos.add(key)
        rep.counts["combination_messages_skipped"] += 1
        return
    side = SIDE[r.side]
    book = books[c]
    if r.action == "A":
        if key in meta and not meta[key].closed:
            rep.anomalies["duplicate_entry"] += 1
            m = meta[key]
            if m.in_book:
                book.apply("C", key[1])
            m.total, m.price = float(r.size), float(r.price)
        else:
            m = meta[key] = _Order(side, float(r.price), float(r.size))
        m.market, m.pending_stop, m.in_book = bool(r.is_market), bool(r.is_stop), False
        if m.market:
            rep.counts["market_entries_not_resting"] += 1
        elif m.pending_stop:
            rep.counts["stop_entries_pending"] += 1
        else:
            remaining = m.total - m.filled
            if remaining > 0:
                book.apply("A", key[1], side, m.price, remaining)
                m.in_book = True
                changed.add(c)
    elif r.action == "M":
        m = meta.get(key)
        if m is None or m.closed:
            rep.anomalies["modify_unknown_order"] += 1
            return
        if modify_quantity == "total":
            m.total = float(r.size)
        else:                                            # size = new open quantity
            m.total = m.filled + float(r.size)
        m.price = float(r.price)
        remaining = m.total - m.filled
        if m.pending_stop and not bool(r.is_stop):
            m.pending_stop = False
            rep.counts["stop_activations"] += 1
        if m.pending_stop or m.market:
            return
        if remaining <= 0:
            rep.anomalies["modify_to_no_remaining_quantity"] += 1
            if m.in_book:
                book.apply("C", key[1])
                m.in_book = False
                changed.add(c)
            return
        book.apply("M" if m.in_book else "A", key[1], side, m.price, remaining)
        m.in_book = True
        changed.add(c)
    elif r.action == "C":
        m = meta.get(key)
        if m is None or m.closed:
            rep.anomalies["cancel_unknown_order"] += 1
            return
        if m.in_book:
            book.apply("C", key[1])
            changed.add(c)
        m.in_book, m.closed = False, True
    else:
        raise LabelError(f"unknown order action {r.action!r}")


def _trade(r, c, ts, books, meta, combos, rep, changed, msg_keys):
    rep.trades += 1
    qty, px = float(r.trade_sz), float(r.trade_px)
    bkey, skey = (c, int(r.buy_order_id)), (c, int(r.sell_order_id))
    b_hit, s_hit = bkey in msg_keys, skey in msg_keys
    if b_hit != s_hit:
        aggr, basis = (1, "buy order message at trade time") if b_hit else (-1, "sell order message at trade time")
        rep.aggressor["buy" if b_hit else "sell"] += 1
        passive = skey if b_hit else bkey
        pm = meta.get(passive)
        if pm is not None and pm.in_book:
            rep.passive_checked += 1
            rep.passive_at_trade_price += int(pm.price == px)
    else:
        aggr, basis = 0, "both sides have a message at trade time" if b_hit else "no order message at trade time"
        rep.aggressor["ambiguous" if b_hit else "none"] += 1
    for key in (bkey, skey):
        m = meta.get(key)
        if m is None:
            rep.anomalies["fill_on_combination_order" if key in combos else "fill_unknown_order"] += 1
            continue
        m.filled += qty
        if m.filled > m.total + 1e-9:
            rep.anomalies["fill_exceeds_order_quantity"] += 1
        if m.in_book:
            books[c].apply("F", key[1], size=qty)
            if m.filled >= m.total - 1e-9:
                m.in_book = False
            changed.add(c)
    out = {"ts_event": ts, "instrument": c, "event_type": "TRADE", "trade_px": px, "trade_sz": qty,
           "aggressor": aggr, "aggressor_basis": basis, "buy_order_id": int(r.buy_order_id),
           "sell_order_id": int(r.sell_order_id)}
    if hasattr(r, "trade_id"):
        out["trade_id"] = int(r.trade_id)
    return out
