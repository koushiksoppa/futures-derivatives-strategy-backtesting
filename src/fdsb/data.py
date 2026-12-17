"""Daily futures data access (continuous front-month snapshot)."""

from pathlib import Path

import pandas as pd

from fdsb.config import DATA_DIR

FIELDS = ("open", "high", "low", "close", "volume")

DEFAULT_UNIVERSE = [
    "ES=F", "NQ=F", "YM=F", "RTY=F", "ZN=F", "ZB=F", "ZF=F", "CL=F", "NG=F",
    "HG=F", "GC=F", "SI=F", "ZC=F", "ZW=F", "ZS=F", "6E=F", "6J=F", "6B=F", "6A=F",
]


def load_field(field="close", symbols=None, start=None, end=None, data_dir=DATA_DIR):
    path = Path(data_dir) / f"futures_{field}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run `python -m fdsb download`")
    df = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
    if symbols is not None:
        df = df[list(symbols)]
    return df.loc[start:end]


def load_bars(symbols=None, start=None, end=None, data_dir=DATA_DIR) -> dict:
    """Return {field: DataFrame(date x symbol)} with clean, aligned OHLC."""
    bars = {f: load_field(f, symbols, start, end, data_dir) for f in FIELDS}
    close = bars["close"]
    # Yahoo occasionally misses a field for a day: fall back to the close
    for f in ("open", "high", "low"):
        bars[f] = bars[f].fillna(close)
    bars["high"] = pd.concat([bars["high"], bars["open"], close]).groupby(level=0).max()
    bars["low"] = pd.concat([bars["low"], bars["open"], close]).groupby(level=0).min()
    return bars


def load_vix_spx(data_dir=DATA_DIR):
    return pd.read_csv(Path(data_dir) / "vix_spx.csv", index_col=0, parse_dates=True).sort_index()


def download(symbols=None, start="2010-01-01", end=None, data_dir=DATA_DIR):
    import yfinance as yf

    symbols = list(symbols or DEFAULT_UNIVERSE)
    raw = yf.download(symbols, start=start, end=end, auto_adjust=False,
                      progress=False, threads=False)
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    for f in FIELDS:
        frame = raw[f.capitalize()]
        frame.index.name = "Date"
        frame.round(6).to_csv(Path(data_dir) / f"futures_{f}.csv")

    vix = yf.download(["^VIX", "^GSPC"], start=start, end=end, auto_adjust=True,
                      progress=False, threads=False)["Close"]
    vix.index.name = "Date"
    vix.round(4).to_csv(Path(data_dir) / "vix_spx.csv")
    return raw["Close"]
