"""Standard tick-event schema.

One row per market event, in exchange-time order. Column names follow the
widely used market-by-price convention (``bid_px_00`` = best bid,
``bid_px_01`` = second level, ...), so vendor MBP-N files map directly.

Columns
-------
ts_event    int64   exchange/matching-engine timestamp, ns since epoch (UTC)
ts_recv     int64   capture timestamp, ns (defaults to ts_event)
sequence    int64   tie-breaker for events sharing a timestamp
instrument  str     instrument identifier (e.g. "ES=F", "ESH7")
event_type  str     QUOTE (book update / MBP snapshot), TRADE, CLEAR (book cleared),
                    STATUS (trading-status change) or MBO (L3 message)
bid_px_NN / bid_sz_NN / ask_px_NN / ask_sz_NN   book levels (QUOTE rows; NaN otherwise)
bid_ct_NN / ask_ct_NN   optional order counts per level (MBP-10 vendors)
trade_px, trade_sz  float  last-trade price / size (TRADE rows)
aggressor   int8    +1 buyer-initiated, -1 seller-initiated, 0 unknown
order_id, side, action, price, size   L3 market-by-order fields (MBO rows)
source      str     provenance, e.g. "synthetic:fdsb.generate_ticks" or a file name
synthetic   bool    True when the row was generated, never for recorded data

Optional vendor / provenance columns (filled by real-data loaders such as
``fdsb.tick.databento``; absent from synthetic data, so all existing code
paths keep working):

ts_exch_send    int64  exchange send time (ts_recv - ts_in_delta)
venue_sequence  int64  venue message sequence number (per channel, *not* per instrument)
instrument_id   int64  venue numeric id (may be remapped between days - see symbology)
publisher_id, rtype    vendor dataset/venue id and record type
flags           int64  raw vendor flag byte
is_last         bool   F_LAST: last record of an exchange event (book consistent)
is_snapshot     bool   F_SNAPSHOT: record replayed from a snapshot, not live
bad_ts_recv     bool   F_BAD_TS_RECV: capture timestamp unreliable
maybe_bad_book  bool   F_MAYBE_BAD_BOOK: unrecoverable gap detected in the channel
book_action, book_side, book_depth   the update that produced an MBP row
is_trading      bool   STATUS rows: trading allowed after this status change
status_action, status_reason, trading_event   STATUS rows: vendor codes
stale           bool   set by ``validation.flag_stale_quotes``
"""

import numpy as np
import pandas as pd

QUOTE, TRADE, MBO, CLEAR, STATUS = "QUOTE", "TRADE", "MBO", "CLEAR", "STATUS"
EVENT_TYPES = (QUOTE, TRADE, MBO, CLEAR, STATUS)

# Databento / DBN flag bits (identical across all DBN schemas)
F_LAST, F_TOB, F_SNAPSHOT, F_MBP = 1 << 7, 1 << 6, 1 << 5, 1 << 4
F_BAD_TS_RECV, F_MAYBE_BAD_BOOK, F_PUBLISHER_SPECIFIC = 1 << 3, 1 << 2, 1 << 1

PROVENANCE_COLUMNS = ["ts_exch_send", "venue_sequence", "instrument_id", "publisher_id", "rtype",
                      "flags", "is_last", "is_snapshot", "bad_ts_recv", "maybe_bad_book"]

BASE_COLUMNS = ["ts_event", "ts_recv", "sequence", "instrument", "event_type"]
TRADE_COLUMNS = ["trade_px", "trade_sz", "aggressor"]
MBO_COLUMNS = ["order_id", "side", "action", "price", "size"]
META_COLUMNS = ["source", "synthetic"]


def level_columns(depth, counts=False):
    """Book column names for ``depth`` levels per side (optionally with order counts)."""
    cols = []
    for k in range(depth):
        cols += [f"bid_px_{k:02d}", f"bid_sz_{k:02d}", f"ask_px_{k:02d}", f"ask_sz_{k:02d}"]
        if counts:
            cols += [f"bid_ct_{k:02d}", f"ask_ct_{k:02d}"]
    return cols


def book_depth(df):
    """Number of book levels present in a frame."""
    k = 0
    while f"bid_px_{k:02d}" in df.columns:
        k += 1
    return k


def book_arrays(df, depth=None):
    """(bid_px, bid_sz, ask_px, ask_sz) as float arrays of shape (n, depth)."""
    depth = depth or book_depth(df)
    get = lambda name: np.column_stack(  # noqa: E731
        [df[f"{name}_{k:02d}"].to_numpy(dtype=float) for k in range(depth)])
    return get("bid_px"), get("bid_sz"), get("ask_px"), get("ask_sz")


def empty_events(depth=1):
    cols = BASE_COLUMNS + level_columns(depth) + TRADE_COLUMNS + META_COLUMNS
    return pd.DataFrame(columns=cols)
