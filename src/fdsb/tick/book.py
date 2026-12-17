"""Order-book reconstruction from L3 market-by-order (MBO) messages.

MBO feeds carry every order add / cancel / modify with an order id.
``mbo_to_mbp`` replays them through ``L3Book`` and emits market-by-price
QUOTE rows (top ``depth`` levels), so the engine consumes one book format.

Action semantics (Databento normalisation of CME MDP 3.0, verified against
Databento's order-book construction guide):

* A add, C cancel (removes the order), M modify, R clear book
  -> these are the **only** actions that change the book.
* T trade and F fill describe executions. On CME the resulting book change
  arrives as a separate C / M message, so T and F do **not** modify the
  book (``fills_modify_book=False``, the default). Applying both would
  double-count every execution. Set ``fills_modify_book=True`` only for a
  feed whose fills are not followed by book updates.
* M keeps queue priority when it only *reduces* size at the same price;
  a price change or a size increase sends the order to the back of the queue.

Real feeds are imperfect (orders that existed before a snapshot, replays),
so unknown-order cancels / modifies and duplicate adds are counted in
``anomalies`` instead of raising. Unknown action codes still raise.
"""

from collections import defaultdict

import numpy as np
import pandas as pd

from fdsb.tick.schema import QUOTE, TRADE, CLEAR, F_LAST, level_columns

PROVENANCE = ["ts_recv", "ts_exch_send", "venue_sequence", "instrument_id", "publisher_id",
              "flags", "is_snapshot", "bad_ts_recv", "maybe_bad_book"]


class L3Book:
    def __init__(self, fills_modify_book=False):
        self.fills_modify_book = fills_modify_book
        self.anomalies = defaultdict(int)
        self.clear()

    def clear(self):
        self.orders = {}                                       # id -> (side, price, size)
        self.queues = {"B": defaultdict(dict), "A": defaultdict(dict)}   # price -> {id: size} (FIFO)
        self.totals = {"B": defaultdict(float), "A": defaultdict(float)}

    # ----------------------------------------------------------------- internals
    def _insert(self, oid, side, price, size):
        self.orders[oid] = (side, price, size)
        self.queues[side][price][oid] = size                  # dicts keep insertion order = time priority
        self.totals[side][price] += size

    def _delete(self, oid):
        side, price, size = self.orders.pop(oid)
        del self.queues[side][price][oid]
        self.totals[side][price] -= size
        if not self.queues[side][price]:
            del self.queues[side][price]
            del self.totals[side][price]

    def _reduce(self, oid, qty):
        side, price, size = self.orders[oid]
        if qty >= size:
            self._delete(oid)
            return
        self.orders[oid] = (side, price, size - qty)
        self.queues[side][price][oid] = size - qty            # in place: priority kept
        self.totals[side][price] -= qty

    # ----------------------------------------------------------------- public
    def apply(self, action, order_id=None, side=None, price=None, size=None):
        if action == "R":
            self.clear()
        elif action == "A":
            if order_id in self.orders:
                self.anomalies["duplicate_add"] += 1
                self._delete(order_id)
            if side not in ("B", "A"):
                self.anomalies["add_without_side"] += 1
                return
            self._insert(order_id, side, price, size)
        elif action == "C":
            if order_id not in self.orders:
                self.anomalies["cancel_unknown_order"] += 1
                return
            self._delete(order_id)
        elif action == "M":
            if order_id not in self.orders:
                # e.g. order that pre-dates the snapshot: treat as an add
                self.anomalies["modify_unknown_order"] += 1
                if side in ("B", "A"):
                    self._insert(order_id, side, price, size)
                return
            old_side, old_price, old_size = self.orders[order_id]
            new_side = side if side in ("B", "A") else old_side
            if new_side == old_side and price == old_price and size <= old_size:
                self._reduce(order_id, old_size - size)          # keeps priority
            else:
                self._delete(order_id)                            # loses priority
                self._insert(order_id, new_side, price, size)
        elif action in ("T", "F", "N"):
            if action == "F" and self.fills_modify_book and order_id in self.orders:
                self._reduce(order_id, size)
        else:
            raise ValueError(f"unknown MBO action {action!r}")

    def top(self, depth):
        bids = sorted(self.totals["B"].items(), key=lambda kv: -kv[0])[:depth]
        asks = sorted(self.totals["A"].items(), key=lambda kv: kv[0])[:depth]
        pad = lambda lv: lv + [(np.nan, np.nan)] * (depth - len(lv))  # noqa: E731
        return pad(bids), pad(asks)

    def order_counts(self, side, prices):
        return [len(self.queues[side].get(p, {})) if not np.isnan(p) else np.nan for p in prices]

    def queue_ahead(self, order_id):
        """Displayed quantity ahead of ``order_id`` at its price (queue-position research)."""
        side, price, _ = self.orders[order_id]
        ahead = 0.0
        for oid, sz in self.queues[side][price].items():
            if oid == order_id:
                return ahead
            ahead += sz
        raise KeyError(order_id)


def mbo_to_mbp(mbo: pd.DataFrame, depth=5, emit="last", fills_modify_book=False) -> pd.DataFrame:
    """Replay MBO messages into MBP-``depth`` QUOTE rows (+ TRADE / CLEAR rows).

    ``emit="last"`` writes a QUOTE only when an exchange event is complete
    (``F_LAST`` set, or no ``flags`` column); ``emit="all"`` writes one after
    every book-changing message. Trades (action T) always become TRADE rows.
    """
    book = L3Book(fills_modify_book)
    rows = []
    has_flags = "flags" in mbo.columns
    for r in mbo.itertuples(index=False):
        action = r.action
        book.apply(action, getattr(r, "order_id", None), getattr(r, "side", None),
                   getattr(r, "price", None), getattr(r, "size", None))
        base = {"ts_event": r.ts_event, "instrument": r.instrument,
                "source": getattr(r, "source", "mbo"), "synthetic": getattr(r, "synthetic", False)}
        for c in PROVENANCE:
            if hasattr(r, c):
                base[c] = getattr(r, c)
        flags = int(getattr(r, "flags", 0) or 0) if has_flags else F_LAST
        last = bool(flags & F_LAST)
        base["is_last"] = last

        if action == "T":
            agg = {"B": 1, "A": -1}.get(getattr(r, "side", None), 0)
            rows.append({**base, "event_type": TRADE, "trade_px": r.price,
                         "trade_sz": r.size, "aggressor": agg})
            continue
        if action == "R":
            rows.append({**base, "event_type": CLEAR})
            continue
        if action not in ("A", "C", "M") or (emit == "last" and not last):
            continue
        bids, asks = book.top(depth)
        lv = {}
        for k in range(depth):
            lv[f"bid_px_{k:02d}"], lv[f"bid_sz_{k:02d}"] = bids[k]
            lv[f"ask_px_{k:02d}"], lv[f"ask_sz_{k:02d}"] = asks[k]
        bct = book.order_counts("B", [b[0] for b in bids])
        act = book.order_counts("A", [a[0] for a in asks])
        for k in range(depth):
            lv[f"bid_ct_{k:02d}"], lv[f"ask_ct_{k:02d}"] = bct[k], act[k]
        rows.append({**base, "event_type": QUOTE, **lv})

    out = pd.DataFrame(rows)
    for c in level_columns(depth, counts=True) + ["trade_px", "trade_sz", "aggressor"]:
        if c not in out:
            out[c] = np.nan
    out["aggressor"] = out["aggressor"].fillna(0).astype(np.int8)
    if "ts_recv" not in out:
        out["ts_recv"] = out["ts_event"]
    out["sequence"] = np.arange(len(out), dtype=np.int64)
    out.attrs["anomalies"] = dict(book.anomalies)
    return out
