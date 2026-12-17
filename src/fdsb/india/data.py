"""NSE candle data: Kite historical responses, per-contract futures series,
and clearly labelled public proxies.

Sources (in order of preference)
--------------------------------
1. Kite Connect historical API (``GET /instruments/historical/:token/:interval``
   with ``oi=1``) for individual NIFTY / BANKNIFTY futures contracts.
   Requires the user's own Kite Connect subscription and session.
2. NSE historical F&O data obtained legally by the user (CSV via
   ``fdsb.trading.candles.make_candles``).
3. Public *proxies* (Yahoo Finance ``^NSEI`` index, ``NIFTYBEES.NS`` ETF).
   Real market data, but **not futures prices**: no basis, no expiry, no
   roll, no open interest. Used only when (1)/(2) are unavailable and always
   labelled ``proxy`` in ``source``.

Continuous series: ``build_contract_series`` keeps the *traded* contract's
raw prices for execution and adds a back-adjusted ``signal_close`` for
indicators only, plus ``next_close`` on roll bars so the backtester can roll
at actual prices of both contracts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fdsb.trading.candles import make_candles
from fdsb.trading.instrument import FuturesContract


def kite_candles(records, instrument: str, interval: str, expiry=None, instrument_token=None,
                 source="kite:historical") -> pd.DataFrame:
    """Normalise Kite ``data.candles`` rows: [timestamp, open, high, low, close, volume(, oi)].

    Timestamps are ISO-8601 with offset (e.g. 2017-12-15T09:15:00+0530); they
    are converted to UTC nanoseconds. Missing OI stays NaN.
    """
    if not records:
        return make_candles(pd.DataFrame({"ts_event": pd.Series(dtype="int64")}), instrument=instrument,
                            exchange="NFO", interval=interval, synthetic=False, source=source)
    width = len(records[0])
    cols = ["ts", "open", "high", "low", "close", "volume", "oi"][:width]
    df = pd.DataFrame(records, columns=cols)
    # pandas >= 3 may infer second/microsecond resolution: force ns before taking int64
    df["ts_event"] = pd.to_datetime(df["ts"], utc=True, format="ISO8601").dt.as_unit("ns").astype("int64")
    df = df.drop(columns="ts")
    out = make_candles(df, instrument=instrument, exchange="NFO", interval=interval,
                       expiry=str(expiry) if expiry else "", synthetic=False, source=source)
    if instrument_token is not None:
        out["instrument_token"] = int(instrument_token)
    return out


def build_contract_series(per_contract: dict, schedule: pd.DataFrame, method="backadjust") -> pd.DataFrame:
    """Stitch per-contract candles by a dated schedule without hiding the roll.

    ``per_contract``: {symbol: candles}; ``schedule``: columns trade_date, contract.
    Output rows are the scheduled contract's own candles (``instrument`` =
    contract traded). ``signal_close`` is back-adjusted (``method="backadjust"``
    adds the roll gap to earlier prices; ``"ratio"`` scales them) and
    ``next_close`` holds the incoming contract's close on the last bar
    before each roll.
    """
    sched = dict(zip(pd.to_datetime(schedule["trade_date"]).dt.date, schedule["contract"]))
    parts = []
    for sym, df in per_contract.items():
        d = pd.to_datetime(df["ts_event"], utc=True).dt.tz_convert("Asia/Kolkata").dt.date
        keep = np.array([sched.get(x) == sym for x in d])
        parts.append(df[keep])
    bars = pd.concat(parts, ignore_index=True).sort_values("ts_event", kind="stable").reset_index(drop=True)
    if bars.empty:
        raise ValueError("no candles match the schedule")

    sig = bars["close"].astype(float).to_numpy().copy()
    next_close = np.full(len(bars), np.nan)
    syms = bars["instrument"].to_numpy()
    for k in np.flatnonzero(syms[1:] != syms[:-1]) + 1:            # first bar of a new contract
        old_ts = bars["ts_event"].iloc[k - 1]
        new = per_contract[syms[k]]
        match = new.loc[new["ts_event"] == old_ts, "close"]
        if match.empty:
            raise ValueError(f"roll {syms[k - 1]} -> {syms[k]}: {syms[k]} has no bar at the roll time")
        nc = float(match.iloc[0])
        next_close[k - 1] = nc
        if method == "backadjust":
            sig[:k] += nc - bars["close"].iloc[k - 1]
        elif method == "ratio":
            sig[:k] *= nc / bars["close"].iloc[k - 1]
        elif method != "none":
            raise ValueError(method)
    bars["signal_close"] = sig
    bars["next_close"] = next_close
    bars["roll_method"] = method
    return bars


# ------------------------------------------------------------------ public proxies
def download_yahoo_proxy(symbol: str, interval: str, root: Path, period=None, start=None, end=None) -> Path:
    """Snapshot a Yahoo Finance series to data/raw/yahoo/ (public data, network required)."""
    import yfinance as yf

    df = yf.download(symbol, interval=interval, period=period, start=start, end=end,
                     auto_adjust=False, progress=False, threads=False)
    if df.empty:
        raise RuntimeError(f"no data for {symbol} {interval}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index.name = "Date"
    path = Path(root) / f"{symbol.replace('^', 'IDX_')}_{interval}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df[["Open", "High", "Low", "Close", "Volume"]].to_csv(path)
    return path


def load_yahoo_proxy(path, instrument: str, interval: str, exchange="NSE", what="index proxy") -> pd.DataFrame:
    raw = pd.read_csv(path, index_col=0)
    ts = pd.to_datetime(raw.index, utc=True).as_unit("ns")
    df = pd.DataFrame({"ts_event": ts.asi8, "open": raw["Open"].to_numpy(float),
                       "high": raw["High"].to_numpy(float), "low": raw["Low"].to_numpy(float),
                       "close": raw["Close"].to_numpy(float), "volume": raw["Volume"].to_numpy(float)})
    df = df.dropna(subset=["open", "high", "low", "close"])
    return make_candles(df, instrument=instrument, exchange=exchange, interval=interval,
                        source=f"yahoo:{instrument} ({what} - real data, not a futures contract)",
                        synthetic=False)


def proxy_contract(underlying="NIFTY", lot_size=65, tick_size=0.05) -> FuturesContract:
    """Contract economics applied to a proxy series. Lot size 65 = NIFTY from the Jan-2026
    series (NSE circular); tick size is an assumption - check the Kite instrument dump."""
    return FuturesContract(symbol=f"{underlying}-PROXY", underlying=underlying, exchange="NFO",
                           expiry=None, lot_size=lot_size, tick_size=tick_size, multiplier=1.0,
                           currency="INR", source="configured assumption for proxy backtests")
