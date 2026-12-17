"""Tick-data I/O: Parquet storage, DuckDB queries, CSV ingestion, and the
labelled synthetic-data adapter.

Real exchange tick data is licensed and is never downloaded or shipped by
this project. ``from_csv`` maps a vendor/export file onto the standard
schema; ``synthetic_events`` converts the documented generator output and
marks every row ``synthetic=True``.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from fdsb.tick.schema import QUOTE, TRADE, level_columns
from fdsb.tick.validation import normalize_timestamps


# ------------------------------------------------------------------ parquet / duckdb
def write_parquet(events: pd.DataFrame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    events.to_parquet(path, index=False, engine="pyarrow", compression="zstd")
    return path


def read_parquet(path, instrument=None, start_ns=None, end_ns=None, columns=None):
    """Read events, pushing filters down to the Parquet reader."""
    filters = []
    if instrument is not None:
        filters.append(("instrument", "==", instrument))
    if start_ns is not None:
        filters.append(("ts_event", ">=", int(start_ns)))
    if end_ns is not None:
        filters.append(("ts_event", "<", int(end_ns)))
    return pd.read_parquet(path, engine="pyarrow", columns=columns, filters=filters or None)


def query(sql, **params):
    """Run SQL over Parquet files with DuckDB (optional dependency).

    Example: ``query("SELECT instrument, count(*) FROM read_parquet($p) GROUP BY 1", p="ticks/*.parquet")``
    """
    try:
        import duckdb
    except ImportError as exc:  # pragma: no cover
        raise ImportError("DuckDB is optional: pip install duckdb") from exc
    con = duckdb.connect()
    try:
        return con.execute(sql, params).df()
    finally:
        con.close()


# ------------------------------------------------------------------ CSV ingestion
def from_csv(path, instrument, mapping=None, source=None, depth=1):
    """Load a quote/trade CSV into the standard schema.

    ``mapping`` renames vendor columns to schema names, e.g.
    ``{"time": "ts_event", "bid": "bid_px_00", "bid_size": "bid_sz_00", ...}``.
    Rows with a trade price are TRADE events, rows with quotes are QUOTE
    events (a row with both becomes two events, quote first).
    """
    raw = pd.read_csv(path).rename(columns=mapping or {})
    raw["ts_event"] = normalize_timestamps(raw["ts_event"])
    has_q = raw.get("bid_px_00", pd.Series(np.nan, index=raw.index)).notna()
    has_t = raw.get("trade_px", pd.Series(np.nan, index=raw.index)).notna()

    cols = level_columns(depth)
    q = raw[has_q].copy()
    q["event_type"] = QUOTE
    t = raw[has_t].copy()
    t["event_type"] = TRADE
    for c in ("bid_px_00", "bid_sz_00", "ask_px_00", "ask_sz_00"):
        if c in t:
            t[c] = np.nan
    if "trade_px" in q:
        q[["trade_px", "trade_sz"]] = np.nan
    out = pd.concat([q, t]).sort_index(kind="stable")
    for c in cols + ["trade_px", "trade_sz", "aggressor"]:
        if c not in out:
            out[c] = np.nan
    out["aggressor"] = out["aggressor"].fillna(0)
    out["instrument"] = instrument
    out["ts_recv"] = out.get("ts_recv", out["ts_event"])
    out["sequence"] = np.arange(len(out), dtype=np.int64)
    out["source"] = source or Path(path).name
    out["synthetic"] = False
    return out.reset_index(drop=True)


# ------------------------------------------------------------------ synthetic adapter
def synthetic_events(ticks: pd.DataFrame, instrument="ES-SYNTH", depth=5, tick=0.25,
                     level_depth=40, seed=7) -> pd.DataFrame:
    """Convert ``microstructure.ticks.generate_ticks`` output to standard events.

    Each generator row becomes a QUOTE (MBP-``depth``) and, when it carries
    a trade, a TRADE at the same timestamp (quote first: the trade executes
    against that quote). Deeper levels sit one tick apart with Poisson
    sizes. Every row is labelled ``synthetic=True``.
    """
    rng = np.random.default_rng(seed)
    n = len(ticks)
    ts = ticks["timestamp"].to_numpy().astype("datetime64[ns]").astype(np.int64)

    q = {"ts_event": ts, "event_type": np.full(n, QUOTE, dtype=object)}
    bid0, ask0 = ticks["bid"].to_numpy(float), ticks["ask"].to_numpy(float)
    for k in range(depth):
        q[f"bid_px_{k:02d}"] = bid0 - k * tick
        q[f"ask_px_{k:02d}"] = ask0 + k * tick
        if k == 0:
            q["bid_sz_00"] = ticks["bid_size"].to_numpy(float)
            q["ask_sz_00"] = ticks["ask_size"].to_numpy(float)
        else:
            q[f"bid_sz_{k:02d}"] = np.maximum(1, rng.poisson(level_depth * (1 + 0.3 * k), n)).astype(float)
            q[f"ask_sz_{k:02d}"] = np.maximum(1, rng.poisson(level_depth * (1 + 0.3 * k), n)).astype(float)
    quotes = pd.DataFrame(q)
    quotes["order"] = 2 * np.arange(n)

    is_t = ticks["trade_size"].to_numpy() > 0
    trades = pd.DataFrame({
        "ts_event": ts[is_t],
        "event_type": TRADE,
        "trade_px": ticks["trade_price"].to_numpy(float)[is_t],
        "trade_sz": ticks["trade_size"].to_numpy(float)[is_t],
        "aggressor": ticks["trade_side"].to_numpy()[is_t].astype(np.int8),
        "order": 2 * np.arange(n)[is_t] + 1,
    })
    out = pd.concat([quotes, trades], ignore_index=True).sort_values("order", kind="stable")
    out = out.drop(columns="order").reset_index(drop=True)
    for c in level_columns(depth) + ["trade_px", "trade_sz"]:
        if c not in out:
            out[c] = np.nan
    out["aggressor"] = out["aggressor"].fillna(0).astype(np.int8)
    out["instrument"] = instrument
    out["ts_recv"] = out["ts_event"]
    out["sequence"] = np.arange(len(out), dtype=np.int64)
    out["source"] = "synthetic:fdsb.microstructure.generate_ticks"
    out["synthetic"] = True
    return out
