"""Timestamp normalisation and data-quality validation for tick events.

``validate_events`` never invents data: it sorts, removes exact duplicates
and rows that cannot be valid (crossed books, non-positive prices,
negative sizes), and reports everything it found so the caller can decide
whether the file is usable.
"""

from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

from fdsb.tick.schema import QUOTE, TRADE, CLEAR, STATUS, book_depth

_UNIT_BY_MAGNITUDE = [(1e17, "ns"), (1e14, "us"), (1e11, "ms"), (0, "s")]


def normalize_timestamps(values) -> np.ndarray:
    """Convert timestamps to int64 nanoseconds since epoch, UTC.

    Accepts datetime-like values / ISO strings (naive = UTC, aware =
    converted to UTC) or numeric epochs; the numeric unit (s, ms, us, ns)
    is inferred from the magnitude of the median value.
    """
    s = pd.Series(values)
    if pd.api.types.is_numeric_dtype(s):
        med = float(np.nanmedian(np.abs(s.to_numpy(dtype=float)))) if len(s) else 0.0
        unit = next(u for bound, u in _UNIT_BY_MAGNITUDE if med >= bound)
        ts = pd.to_datetime(s, unit=unit, utc=True)
    else:
        ts = pd.to_datetime(s, utc=True, format="mixed")
    if ts.isna().any():
        raise ValueError(f"{int(ts.isna().sum())} timestamps could not be parsed")
    return ts.astype("datetime64[ns, UTC]").astype("int64").to_numpy()


@dataclass
class ValidationReport:
    rows_in: int = 0
    rows_out: int = 0
    out_of_order: int = 0
    duplicates: int = 0
    crossed_quotes: int = 0
    locked_quotes: int = 0
    nonpositive_prices: int = 0
    negative_sizes: int = 0
    non_monotone_levels: int = 0
    invalid_trades: int = 0
    missing_top_of_book: int = 0
    one_sided_quotes: int = 0
    clear_events: int = 0
    status_events: int = 0
    snapshot_rows: int = 0
    bad_ts_recv_rows: int = 0
    maybe_bad_book_rows: int = 0
    venue_sequence_regressions: int = 0
    venue_sequence_jumps: int = 0
    max_gap_seconds: float = 0.0
    gaps_over_threshold: int = 0
    notes: list = field(default_factory=list)

    def to_series(self):
        d = asdict(self)
        d.pop("notes")
        return pd.Series(d)


def validate_events(df, allow_locked=False, gap_threshold_s=5.0, drop_invalid=True,
                    order_by="ts_event", allow_one_sided=False):
    """Sort, de-duplicate and quality-check an event frame.

    order_by        "ts_event" (default), "ts_recv" (vendor capture order, the
                    right clock for Databento files) or "file" (keep row order,
                    only report inversions). Ties keep ``sequence`` order.
    allow_one_sided keep QUOTE rows with an empty bid or ask side (real books
                    can be one-sided, e.g. pre-open); they are still counted.
                    Rows with *both* sides empty are always invalid QUOTEs;
                    an emptied book must be a CLEAR event.

    Returns (clean_frame, ValidationReport).
    """
    rep = ValidationReport(rows_in=len(df))
    out = df.copy()
    if "sequence" not in out:
        out["sequence"] = np.arange(len(out), dtype=np.int64)
    if "ts_recv" not in out:
        out["ts_recv"] = out["ts_event"]

    clock = "ts_event" if order_by == "file" else order_by
    ts = out[clock].to_numpy()
    rep.out_of_order = int((np.diff(ts) < 0).sum()) if len(ts) > 1 else 0
    if order_by != "file":
        out = out.sort_values([clock, "sequence"], kind="stable")

    dup_cols = [c for c in out.columns if c != "sequence"]
    dup = out.duplicated(subset=dup_cols, keep="first")
    rep.duplicates = int(dup.sum())
    out = out[~dup]

    bad = pd.Series(False, index=out.index)
    is_q = out["event_type"].eq(QUOTE)
    depth = book_depth(out)
    rep.clear_events = int(out["event_type"].eq(CLEAR).sum())
    rep.status_events = int(out["event_type"].eq(STATUS).sum())
    for col, attr in (("is_snapshot", "snapshot_rows"), ("bad_ts_recv", "bad_ts_recv_rows"),
                      ("maybe_bad_book", "maybe_bad_book_rows")):
        if col in out:
            setattr(rep, attr, int(out[col].fillna(False).astype(bool).sum()))
    if "venue_sequence" in out and "instrument_id" in out:
        # CME sequences are per *channel*: jumps within one instrument are normal
        # (informational); a decrease in capture order is suspicious.
        vs = out[out["venue_sequence"] >= 0]
        d = vs.groupby("instrument_id")["venue_sequence"].diff().dropna()
        rep.venue_sequence_regressions = int((d < 0).sum())
        rep.venue_sequence_jumps = int((d > 1).sum())

    if depth:
        bb, ba = out["bid_px_00"], out["ask_px_00"]
        both_missing = is_q & bb.isna() & ba.isna()
        one_sided = is_q & (bb.isna() ^ ba.isna())
        rep.one_sided_quotes = int(one_sided.sum())
        missing = both_missing | (one_sided if not allow_one_sided else False)
        crossed = is_q & (bb > ba)
        locked = is_q & (bb == ba)
        rep.missing_top_of_book = int(missing.sum())
        rep.crossed_quotes = int(crossed.sum())
        rep.locked_quotes = int(locked.sum())
        bad |= missing | crossed | (locked if not allow_locked else False)

        px_cols = [f"{s}_px_{k:02d}" for s in ("bid", "ask") for k in range(depth)]
        sz_cols = [f"{s}_sz_{k:02d}" for s in ("bid", "ask") for k in range(depth)]
        nonpos = is_q & (out[px_cols] <= 0).any(axis=1)
        negsz = is_q & (out[sz_cols] < 0).any(axis=1)
        rep.nonpositive_prices += int(nonpos.sum())
        rep.negative_sizes += int(negsz.sum())
        bad |= nonpos | negsz

        nm = pd.Series(False, index=out.index)
        for k in range(1, depth):
            b0, b1 = out[f"bid_px_{k - 1:02d}"], out[f"bid_px_{k:02d}"]
            a0, a1 = out[f"ask_px_{k - 1:02d}"], out[f"ask_px_{k:02d}"]
            nm |= (b1.notna() & (b1 >= b0)) | (a1.notna() & (a1 <= a0))
        nm &= is_q
        rep.non_monotone_levels = int(nm.sum())
        bad |= nm

    is_t = out["event_type"].eq(TRADE)
    if "trade_px" in out:
        inv_t = is_t & (out["trade_px"].isna() | (out["trade_px"] <= 0)
                        | out["trade_sz"].isna() | (out["trade_sz"] <= 0))
        rep.invalid_trades = int(inv_t.sum())
        bad |= inv_t

    if drop_invalid:
        out = out[~bad]
    elif bad.any():
        rep.notes.append(f"{int(bad.sum())} invalid rows kept (drop_invalid=False)")

    if len(out) > 1:
        gaps = np.diff(out["ts_event"].to_numpy()) / 1e9
        rep.max_gap_seconds = float(gaps.max())
        rep.gaps_over_threshold = int((gaps > gap_threshold_s).sum())

    out = out.reset_index(drop=True)
    out["sequence"] = np.arange(len(out), dtype=np.int64)
    rep.rows_out = len(out)
    return out, rep


# ------------------------------------------------------------------ stale-book flagging
STALE_REASONS = ("not_trading", "snapshot_book", "after_bad_book", "quote_age")


def flag_stale_quotes(events: pd.DataFrame, max_quote_age_s=5.0, clock="ts_recv"):
    """Mark rows at which the reconstructed book should not be trusted.

    Adds boolean ``stale`` and string ``stale_reason`` columns (first reason
    that applies) and returns (events, counts). Nothing is dropped.

    not_trading     latest STATUS row says is_trading == False
    snapshot_book   the book in force came from a snapshot (F_SNAPSHOT) and no
                    live update has arrived since
    after_bad_book  an F_MAYBE_BAD_BOOK record was seen and the book has not
                    been rebuilt by a CLEAR since
    quote_age       a TRADE prints while the latest book update is older than
                    ``max_quote_age_s`` (book probably missing updates)

    Also counts, without flagging, trades printed outside the reconstructed
    best bid/offer: on CME this happens legitimately through implied
    liquidity, which MBP-10 (real orders only) does not show.
    """
    out = events.copy()
    n = len(out)
    et = out["event_type"].to_numpy()
    ts = out[clock].to_numpy(np.int64)
    snap = out["is_snapshot"].fillna(False).to_numpy(bool) if "is_snapshot" in out else np.zeros(n, bool)
    bad = out["maybe_bad_book"].fillna(False).to_numpy(bool) if "maybe_bad_book" in out else np.zeros(n, bool)
    trading_col = out["is_trading"] if "is_trading" in out else None
    bid0 = out["bid_px_00"].to_numpy(float) if "bid_px_00" in out else np.full(n, np.nan)
    ask0 = out["ask_px_00"].to_numpy(float) if "ask_px_00" in out else np.full(n, np.nan)
    tpx = out["trade_px"].to_numpy(float) if "trade_px" in out else np.full(n, np.nan)
    max_age = int(max_quote_age_s * 1e9)

    trading, book_from_snapshot, bad_book = True, False, False
    last_quote_ts, cur_bid, cur_ask = None, np.nan, np.nan
    stale = np.zeros(n, bool)
    reason = np.full(n, "", dtype=object)
    outside = 0
    for i in range(n):
        e = et[i]
        if e == STATUS and trading_col is not None and pd.notna(trading_col.iat[i]):
            trading = bool(trading_col.iat[i])
        elif e == CLEAR:
            bad_book, book_from_snapshot = False, bool(snap[i])
            cur_bid = cur_ask = np.nan
            last_quote_ts = ts[i]
        elif e == QUOTE:
            book_from_snapshot = bool(snap[i])
            cur_bid, cur_ask, last_quote_ts = bid0[i], ask0[i], ts[i]
        if bad[i]:
            bad_book = True

        r = ""
        if not trading:
            r = "not_trading"
        elif book_from_snapshot:
            r = "snapshot_book"
        elif bad_book:
            r = "after_bad_book"
        elif e == TRADE and last_quote_ts is not None and ts[i] - last_quote_ts > max_age:
            r = "quote_age"
        if e == TRADE and not np.isnan(tpx[i]) and (tpx[i] > cur_ask or tpx[i] < cur_bid):
            outside += 1
        stale[i], reason[i] = bool(r), r

    out["stale"] = stale
    out["stale_reason"] = reason
    counts = {k: int((reason == k).sum()) for k in STALE_REASONS}
    counts["trades_outside_bbo"] = outside
    return out, counts
