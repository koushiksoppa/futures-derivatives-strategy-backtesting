"""Unified candle (bar) format shared by the CME and NSE adapters.

Columns
-------
ts_event    int64   bar *start* time, ns since epoch (UTC)
instrument  str     contract symbol (e.g. NIFTY26JANFUT) or proxy symbol (^NSEI)
exchange    str
expiry      str     YYYY-MM-DD of the contract, "" for proxies without expiry
interval    str     "day", "5minute", ...
open, high, low, close, volume   float
oi          float   open interest (NaN when the source has none)
bid_px, bid_sz, ask_px, ask_sz   float, top of book at bar close when available, else NaN
trade_px, trade_sz               float, last trade when available, else NaN
source      str     provenance (vendor + request / file)
data_quality str    "" when clean, else ";"-joined flags set by ``validate_candles``
synthetic   bool

Missing values stay NaN: nothing is forward-filled or invented here.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

CANDLE_COLUMNS = ["ts_event", "instrument", "exchange", "expiry", "interval", "open", "high", "low",
                  "close", "volume", "oi", "bid_px", "bid_sz", "ask_px", "ask_sz", "trade_px",
                  "trade_sz", "source", "data_quality", "synthetic"]


def make_candles(df: pd.DataFrame, **constants) -> pd.DataFrame:
    """Fill absent optional columns with NaN / constants and order the columns."""
    out = df.copy()
    for k, v in constants.items():
        out[k] = v
    for c in CANDLE_COLUMNS:
        if c not in out:
            out[c] = "" if c in ("expiry", "data_quality", "source") else np.nan
    out["ts_event"] = out["ts_event"].astype(np.int64)
    out["synthetic"] = out["synthetic"].astype(bool)
    return out[CANDLE_COLUMNS + [c for c in out.columns if c not in CANDLE_COLUMNS]]


@dataclass
class CandleReport:
    rows_in: int = 0
    rows_out: int = 0
    duplicates: int = 0
    out_of_order: int = 0
    invalid_timestamps: int = 0
    ohlc_inconsistent: int = 0
    nonpositive_prices: int = 0
    negative_volume: int = 0
    negative_oi: int = 0
    outside_session: int = 0
    missing_bars: int = 0

    def to_series(self):
        return pd.Series(asdict(self))


def validate_candles(df: pd.DataFrame, session=None, expected_freq: str | None = None,
                     drop_invalid=True) -> tuple[pd.DataFrame, CandleReport]:
    """Sort, de-duplicate and check candles; flag rather than repair.

    ``session``      optional callable(ts_ns array) -> bool array (inside trading hours)
    ``expected_freq`` e.g. "5min": counts missing intraday bars within each
                      session day (reported, never filled)
    """
    rep = CandleReport(rows_in=len(df))
    out = df.copy()
    ts = pd.to_numeric(out["ts_event"], errors="coerce")
    bad_ts = ts.isna() | (ts <= 0)
    rep.invalid_timestamps = int(bad_ts.sum())
    out = out[~bad_ts].copy()
    out["ts_event"] = ts[~bad_ts].astype(np.int64)

    rep.out_of_order = int((np.diff(out["ts_event"].to_numpy()) < 0).sum()) if len(out) > 1 else 0
    out = out.sort_values(["instrument", "ts_event"], kind="stable")
    dup = out.duplicated(subset=["instrument", "ts_event"], keep="first")
    rep.duplicates = int(dup.sum())
    out = out[~dup]

    flags = pd.Series("", index=out.index)

    def flag(mask, name):
        nonlocal flags
        flags = flags.where(~mask, flags + np.where(flags == "", "", ";") + name)

    o, h, l, c = (out[k] for k in ("open", "high", "low", "close"))
    incons = (h < np.maximum(o, c)) | (l > np.minimum(o, c)) | (h < l)
    rep.ohlc_inconsistent = int(incons.sum())
    flag(incons, "ohlc_inconsistent")
    nonpos = (out[["open", "high", "low", "close"]] <= 0).any(axis=1)
    rep.nonpositive_prices = int(nonpos.sum())
    flag(nonpos, "nonpositive_price")
    negv = out["volume"] < 0
    rep.negative_volume = int(negv.sum())
    flag(negv, "negative_volume")
    if "oi" in out:
        nego = out["oi"] < 0
        rep.negative_oi = int(nego.sum())
        flag(nego, "negative_oi")
    if session is not None:
        outside = ~pd.Series(session(out["ts_event"].to_numpy()), index=out.index)
        rep.outside_session = int(outside.sum())
        flag(outside, "outside_session")

    if "data_quality" in out:
        prior = out["data_quality"].fillna("")
        flags = np.where(prior == "", flags, np.where(flags == "", prior, prior + ";" + flags))
    out["data_quality"] = flags
    invalid = out["data_quality"].str.contains("ohlc_inconsistent|nonpositive_price|negative_volume")
    if drop_invalid:
        out = out[~invalid]

    if expected_freq and len(out):
        step = pd.Timedelta(expected_freq).value
        for _, g in out.groupby(["instrument", pd.to_datetime(out["ts_event"]).dt.date]):
            t = g["ts_event"].to_numpy()
            if len(t) > 1:
                rep.missing_bars += int(((np.diff(t) // step) - 1).clip(min=0).sum())

    rep.rows_out = len(out)
    return out.reset_index(drop=True), rep
