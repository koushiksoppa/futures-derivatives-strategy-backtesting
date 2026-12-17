"""Databento DBN loader: CME Globex MDP 3.0 (GLBX.MDP3) -> fdsb tick schema.

Reads DBN files that the user has obtained under their own Databento
licence. This module never contacts the Databento API, never needs an API
key and never downloads data (see ``scripts/quote_databento_cost.py`` for
the free cost-quotation procedure).

Supported schemas -> outputs
---------------------------
mbp-10      events: QUOTE (A/C/M book updates, 10 levels + order counts),
            TRADE (action T), CLEAR (action R)       -> the engine stream
trades      events: TRADE (stream="trades")            -> reconciliation only;
            MBP-10 already contains every trade, merging both would duplicate them
mbo         L3 messages -> ``book.mbo_to_mbp``          -> queue research
definition  instrument table (tick, multiplier, expiry, activation, class)
statistics  statistics table (settlement, volume, open interest, ...)
status      events: STATUS (is_trading / is_quoting, action, reason)

Conventions
-----------
* Prices: int64 x 1e-9, ``UNDEF_PRICE`` (INT64_MAX) -> NaN.
* Timestamps: uint64 ns -> int64 ns; ``UNDEF_TIMESTAMP`` (UINT64_MAX) -> NA.
* Flags: ``is_last`` (F_LAST), ``is_snapshot``, ``bad_ts_recv``,
  ``maybe_bad_book`` are decoded into boolean columns.
* ``venue_sequence`` is the CME channel sequence: gaps within one
  instrument are expected (other instruments share the channel); real
  channel gaps are signalled by ``F_MAYBE_BAD_BOOK``.
* Rows keep the vendor's file order (``sequence`` = file order), which is
  ``ts_recv`` order; identical timestamps are never re-ordered.
* Every row is labelled ``synthetic=False`` with its file in ``source``.
* pandas collision: DBN columns ``flags`` and ``size`` shadow DataFrame
  attributes, so they are always accessed as ``df["flags"]``/``df["size"]``.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fdsb.tick.instruments import SymbologyMap
from fdsb.tick.schema import (
    QUOTE, TRADE, CLEAR, STATUS, F_LAST, F_SNAPSHOT, F_BAD_TS_RECV, F_MAYBE_BAD_BOOK,
)

UNDEF_PRICE = np.iinfo(np.int64).max
UNDEF_QUANTITY = np.iinfo(np.int64).max
UNDEF_TIMESTAMP = np.iinfo(np.uint64).max
UNDEF_INT32 = np.iinfo(np.int32).max
PRICE_DIVISOR = 1e9   # divide (not multiply by 1e-9): keeps tick prices exact, e.g. 3702.25
DEPTH = 10

STAT_TYPES = {1: "opening_price", 2: "indicative_opening_price", 3: "settlement_price",
              4: "session_low", 5: "session_high", 6: "cleared_volume", 7: "lowest_offer",
              8: "highest_bid", 9: "open_interest", 10: "fixing_price", 11: "close_price",
              12: "net_change", 13: "vwap", 14: "volatility", 15: "delta", 16: "uncrossing_price",
              17: "upper_price_limit", 18: "lower_price_limit", 19: "block_volume",
              20: "indicative_close_price"}
STATUS_ACTIONS = {0: "NONE", 1: "PRE_OPEN", 2: "PRE_CROSS", 3: "QUOTING", 4: "CROSS", 5: "ROTATION",
                  6: "NEW_PRICE_INDICATION", 7: "TRADING", 8: "HALT", 9: "PAUSE", 10: "SUSPEND",
                  11: "PRE_CLOSE", 12: "CLOSE", 13: "POST_CLOSE", 14: "SSR_CHANGE",
                  15: "NOT_AVAILABLE_FOR_TRADING"}

LICENSE_NOTE = ("Licensed market data (Databento / CME Group). Internal research use under the "
                "user's own licence; do not redistribute raw or normalised records.")


def _client():
    try:
        import databento
    except ImportError as exc:  # pragma: no cover
        raise ImportError("reading DBN files needs the free client: pip install databento") from exc
    return databento


# ------------------------------------------------------------------ primitives
def price(values) -> np.ndarray:
    v = np.asarray(values, dtype=np.int64)
    out = v.astype(np.float64) / PRICE_DIVISOR
    out[v == UNDEF_PRICE] = np.nan
    return out


def timestamp(values) -> pd.Series:
    v = np.asarray(values, dtype=np.uint64)
    s = pd.Series(v.astype(np.int64), dtype="Int64")
    s[v == UNDEF_TIMESTAMP] = pd.NA
    return s


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_dbn(path):
    """Decode a DBN file -> (raw DataFrame in file order, metadata, provenance dict)."""
    db = _client()
    with open(path, "rb") as f:            # from_file() leaves the handle open
        store = db.DBNStore.from_bytes(f.read())
    raw = store.to_df(price_type="fixed", pretty_ts=False, map_symbols=False).reset_index()
    m = store.metadata
    prov = {
        "vendor": "databento", "dataset": m.dataset, "schema": str(m.schema),
        "stype_in": str(m.stype_in), "stype_out": str(m.stype_out),
        "start_ns": int(m.start), "end_ns": int(m.end) if m.end is not None else None,
        "symbols": list(m.symbols or []), "dbn_version": int(m.version),
        "file": Path(path).name, "sha256": file_sha256(path), "records": int(len(raw)),
        "license": LICENSE_NOTE,
    }
    return raw, m, prov


def _header(df, symbology: SymbologyMap, source):
    # statistics / status records carry no `flags`; status has no ts_in_delta or sequence
    n = len(df)
    fl = df["flags"].to_numpy(np.int64) if "flags" in df.columns else np.zeros(n, np.int64)
    ts_recv = df["ts_recv"].to_numpy(np.uint64).astype(np.int64)
    send = (ts_recv - df["ts_in_delta"].to_numpy(np.int64)) if "ts_in_delta" in df.columns         else np.full(n, -1, np.int64)
    seq = df["sequence"].to_numpy(np.int64) if "sequence" in df.columns else np.full(n, -1, np.int64)
    out = pd.DataFrame({
        "ts_event": df["ts_event"].to_numpy(np.uint64).astype(np.int64),
        "ts_recv": ts_recv,
        "ts_exch_send": send,            # -1 = not provided by this schema
        "venue_sequence": seq,           # -1 = not provided by this schema
        "instrument_id": df["instrument_id"].to_numpy(np.int64),
        "publisher_id": df["publisher_id"].to_numpy(np.int64),
        "rtype": df["rtype"].to_numpy(np.int64),
        "flags": fl,
        "is_last": (fl & F_LAST) > 0,
        "is_snapshot": (fl & F_SNAPSHOT) > 0,
        "bad_ts_recv": (fl & F_BAD_TS_RECV) > 0,
        "maybe_bad_book": (fl & F_MAYBE_BAD_BOOK) > 0,
    })
    out["instrument"] = symbology.resolve(out["instrument_id"], ts_recv)
    out["source"] = f"databento:{source}"
    out["synthetic"] = False
    return out


def _aggressor(side):
    return pd.Series(side).map({"B": 1, "A": -1}).fillna(0).astype(np.int8).to_numpy()


# ------------------------------------------------------------------ schema normalisers
def normalize_mbp(raw, symbology, source, depth=DEPTH):
    """MBP-N records -> QUOTE / TRADE / CLEAR events (book after each update)."""
    ev = _header(raw, symbology, source)
    action = raw["action"].astype(str).to_numpy()
    ev["event_type"] = np.where(action == "T", TRADE, np.where(action == "R", CLEAR, QUOTE))
    ev["book_action"] = action
    ev["book_side"] = raw["side"].astype(str).to_numpy()
    ev["book_depth"] = raw["depth"].to_numpy(np.int64)
    is_q = ev["event_type"].to_numpy() == QUOTE
    for k in range(depth):
        for s in ("bid", "ask"):
            px = price(raw[f"{s}_px_{k:02d}"])
            sz = raw[f"{s}_sz_{k:02d}"].to_numpy(np.float64)
            ct = raw[f"{s}_ct_{k:02d}"].to_numpy(np.float64)
            empty = np.isnan(px)
            sz[empty] = np.nan
            ct[empty] = np.nan
            ev[f"{s}_px_{k:02d}"] = np.where(is_q, px, np.nan)
            ev[f"{s}_sz_{k:02d}"] = np.where(is_q, sz, np.nan)
            ev[f"{s}_ct_{k:02d}"] = np.where(is_q, ct, np.nan)
    is_t = ~is_q & (action == "T")
    ev["trade_px"] = np.where(is_t, price(raw["price"]), np.nan)
    ev["trade_sz"] = np.where(is_t, raw["size"].to_numpy(np.float64), np.nan)
    ev["aggressor"] = np.where(is_t, _aggressor(raw["side"]), 0).astype(np.int8)
    ev["sequence"] = np.arange(len(ev), dtype=np.int64)
    return ev


def normalize_trades(raw, symbology, source):
    ev = _header(raw, symbology, source)
    ev["event_type"] = TRADE
    ev["trade_px"] = price(raw["price"])
    ev["trade_sz"] = raw["size"].to_numpy(np.float64)
    ev["aggressor"] = _aggressor(raw["side"])
    ev["stream"] = "trades"
    ev["sequence"] = np.arange(len(ev), dtype=np.int64)
    return ev


def normalize_mbo(raw, symbology, source):
    ev = _header(raw, symbology, source)
    ev["event_type"] = "MBO"
    ev["action"] = raw["action"].astype(str).to_numpy()
    ev["side"] = raw["side"].astype(str).to_numpy()
    ev["price"] = price(raw["price"])
    ev["size"] = raw["size"].to_numpy(np.float64)
    ev["order_id"] = raw["order_id"].to_numpy(np.uint64)
    ev["channel_id"] = raw["channel_id"].to_numpy(np.int64)
    ev["sequence"] = np.arange(len(ev), dtype=np.int64)
    return ev


def normalize_definitions(raw, source):
    def col(name, conv=None):
        return raw[name].to_numpy() if conv is None else conv(raw[name])
    um = raw["unit_of_measure_qty"].to_numpy(np.int64)
    out = pd.DataFrame({
        "valid_from_ns": raw["ts_recv"].to_numpy(np.uint64).astype(np.int64),
        "instrument_id": raw["instrument_id"].to_numpy(np.int64),
        "raw_symbol": raw["raw_symbol"].astype(str).to_numpy(),
        "security_update_action": raw["security_update_action"].astype(str).to_numpy(),
        "instrument_class": raw["instrument_class"].astype(str).to_numpy(),
        "security_type": raw["security_type"].astype(str).to_numpy(),
        "asset": raw["asset"].astype(str).to_numpy(),
        "exchange": raw["exchange"].astype(str).to_numpy(),
        "group": raw["group"].astype(str).to_numpy(),
        "currency": raw["currency"].astype(str).to_numpy(),
        "tick_size": price(raw["min_price_increment"]),
        "multiplier": np.where(um == UNDEF_QUANTITY, np.nan, um / PRICE_DIVISOR),
        "display_factor": price(raw["display_factor"]),
        "high_limit_price": price(raw["high_limit_price"]),
        "low_limit_price": price(raw["low_limit_price"]),
        "expiration_ns": col("expiration", timestamp),
        "activation_ns": col("activation", timestamp),
        "maturity_year": raw["maturity_year"].to_numpy(np.int64),
        "maturity_month": raw["maturity_month"].to_numpy(np.int64),
        "underlying": raw["underlying"].astype(str).to_numpy(),
        "source": f"databento:{source}",
    })
    cm = raw["contract_multiplier"].to_numpy(np.int64)
    out["contract_multiplier_raw"] = pd.array(np.where(cm == UNDEF_INT32, 0, cm), dtype="Int64")
    out.loc[cm == UNDEF_INT32, "contract_multiplier_raw"] = pd.NA
    return out


def normalize_statistics(raw, symbology, source):
    h = _header(raw, symbology, source)
    q = raw["quantity"].to_numpy(np.int64)
    st = raw["stat_type"].to_numpy(np.int64)
    out = h[["ts_event", "ts_recv", "venue_sequence", "instrument_id", "instrument", "source"]].copy()
    out["ts_ref"] = timestamp(raw["ts_ref"]).to_numpy()
    out["stat_type"] = st
    out["stat_name"] = [STAT_TYPES.get(int(x), f"other_{int(x)}") for x in st]
    out["price"] = price(raw["price"])
    out["quantity"] = pd.array(np.where(q == UNDEF_QUANTITY, 0, q), dtype="Int64")
    out.loc[q == UNDEF_QUANTITY, "quantity"] = pd.NA
    out["update_action"] = raw["update_action"].to_numpy(np.int64)
    out["is_deletion"] = out["update_action"] == 2
    out["stat_flags"] = raw["stat_flags"].to_numpy(np.int64)
    return out


def normalize_status(raw, symbology, source):
    ev = _header(raw, symbology, source)
    ev["event_type"] = STATUS
    ev["is_last"] = True                    # standalone messages; never hold a packet open
    yn = {"Y": True, "N": False}
    ev["is_trading"] = raw["is_trading"].astype(str).map(yn).astype("boolean").to_numpy()
    ev["is_quoting"] = raw["is_quoting"].astype(str).map(yn).astype("boolean").to_numpy()
    act = raw["action"].to_numpy(np.int64)
    ev["status_action"] = act
    ev["status_action_name"] = [STATUS_ACTIONS.get(int(a), str(int(a))) for a in act]
    ev["status_reason"] = raw["reason"].to_numpy(np.int64)
    ev["trading_event"] = raw["trading_event"].to_numpy(np.int64)
    ev["sequence"] = np.arange(len(ev), dtype=np.int64)
    return ev


NORMALIZERS = {"mbp-10": normalize_mbp, "mbp-1": normalize_mbp, "trades": normalize_trades,
               "mbo": normalize_mbo, "statistics": normalize_statistics, "status": normalize_status}


def load(path):
    """Decode + normalise one DBN file. Returns (frame, provenance)."""
    raw, meta, prov = read_dbn(path)
    schema = prov["schema"]
    if schema == "definition":
        return normalize_definitions(raw, prov["file"]), prov
    if schema not in NORMALIZERS:
        raise ValueError(f"unsupported schema {schema!r}")
    sym = SymbologyMap.from_dbn_metadata(meta)
    kw = {"depth": int(schema.split("-")[1])} if schema.startswith("mbp-") else {}
    return NORMALIZERS[schema](raw, sym, prov["file"], **kw), prov


# ------------------------------------------------------------------ merging & reconciliation
def merge_status(book_events: pd.DataFrame, status_events: pd.DataFrame) -> pd.DataFrame:
    """Interleave STATUS rows into an MBP stream by ts_recv (stable; status first on ties)."""
    a = status_events.assign(_src=0)
    b = book_events.assign(_src=1)
    out = pd.concat([a, b], ignore_index=True, sort=False)
    out["_ord"] = np.concatenate([a["sequence"].to_numpy(), b["sequence"].to_numpy()])
    out = out.sort_values(["ts_recv", "_src", "_ord"], kind="stable").drop(columns=["_src", "_ord"])
    out["sequence"] = np.arange(len(out), dtype=np.int64)
    return out.reset_index(drop=True)


def reconcile_trades(mbp_events: pd.DataFrame, trades: pd.DataFrame) -> dict:
    """Compare trades embedded in MBP-10 with the trades schema (counts, volume, sequences)."""
    m = mbp_events[mbp_events["event_type"] == TRADE]
    key = ["instrument_id", "venue_sequence", "trade_px", "trade_sz"]
    mk = set(map(tuple, m[key].to_numpy().tolist()))
    tk = set(map(tuple, trades[key].to_numpy().tolist()))
    return {"mbp_trades": len(m), "trades_schema": len(trades),
            "mbp_volume": float(m["trade_sz"].sum()), "trades_volume": float(trades["trade_sz"].sum()),
            "only_in_mbp": len(mk - tk), "only_in_trades": len(tk - mk),
            "aggressor_mismatch": int(pd.merge(m[key + ["aggressor"]], trades[key + ["aggressor"]],
                                               on=key, suffixes=("_m", "_t"))
                                      .pipe(lambda d: (d["aggressor_m"] != d["aggressor_t"]).sum()))}


def write_manifest(prov: dict, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(prov, indent=2, default=str), encoding="utf-8")
    return path


# ------------------------------------------------------------------ ingestion
def ingest_file(path, store=None, dataset_name="glbx_mdp3"):
    """Normalise one licensed DBN file into the *real* data store.

    The raw file itself is left untouched where it is (place it under
    ``data/raw/databento/GLBX.MDP3/<schema>/``). Returns (frame, provenance).
    """
    from fdsb.tick.storage import TickDataStore, REAL

    store = store or TickDataStore()
    frame, prov = load(path)
    kind = prov["schema"]
    if kind == "definition":
        frame = frame.assign(synthetic=False)
        frame["trade_date"] = pd.to_datetime(frame["valid_from_ns"], utc=True).dt.strftime("%Y-%m-%d")
        frame["instrument"] = frame["raw_symbol"]
    if kind == "statistics":
        frame = frame.assign(synthetic=False)
    store.write(frame, REAL, dataset_name, kind, provenance=prov, name=Path(path).name)
    return frame, prov
