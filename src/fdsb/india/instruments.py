"""NSE F&O instrument master built from the Kite Connect instrument dump.

``GET /instruments/NFO`` returns a CSV with the documented columns
instrument_token, exchange_token, tradingsymbol, name, last_price, expiry,
strike, tick_size, lot_size, instrument_type, segment, exchange.
The dump is regenerated daily, so each download is stored as a *dated
snapshot*: lot sizes and tick sizes change by exchange circular (e.g. NIFTY
lot size 75 -> 65 from the January-2026 series) and must be looked up as
of the trade date, never hard-coded.

Contract selection is explicit: ``select_contract`` returns the nearest
expiry that is at least ``roll_days_before_expiry`` calendar days away,
and ``roll_schedule`` turns that rule into a dated contract per trade
date. Different expiries are never silently merged.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from fdsb.trading.instrument import FuturesContract

KITE_COLUMNS = ["instrument_token", "exchange_token", "tradingsymbol", "name", "last_price", "expiry",
                "strike", "tick_size", "lot_size", "instrument_type", "segment", "exchange"]


def parse_kite_instruments(csv_text_or_path) -> pd.DataFrame:
    """Parse a Kite instrument dump (CSV text, bytes, gz or path) and validate columns."""
    src = csv_text_or_path
    if isinstance(src, (bytes, bytearray)):
        src = io.BytesIO(src)
    elif isinstance(src, str) and "\n" in src:
        src = io.StringIO(src)
    df = pd.read_csv(src, dtype={"tradingsymbol": str, "name": str, "segment": str, "exchange": str,
                                 "instrument_type": str})
    missing = [c for c in KITE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"instrument dump missing columns {missing}")
    df["expiry"] = pd.to_datetime(df["expiry"], errors="coerce").dt.date
    for c in ("instrument_token", "exchange_token", "lot_size"):
        df[c] = pd.to_numeric(df[c], errors="raise").astype("int64")
    df["tick_size"] = pd.to_numeric(df["tick_size"], errors="raise").astype(float)
    return df


@dataclass
class InstrumentMaster:
    """Dated snapshots of the instrument dump: {snapshot_date: DataFrame}."""
    snapshots: dict

    @classmethod
    def from_dump(cls, dump, snapshot_date):
        return cls({pd.Timestamp(snapshot_date).date(): parse_kite_instruments(dump)})

    def add_snapshot(self, dump, snapshot_date):
        self.snapshots[pd.Timestamp(snapshot_date).date()] = parse_kite_instruments(dump)

    def as_of(self, on) -> pd.DataFrame:
        """Latest snapshot taken on or before ``on`` (no look-ahead into future dumps)."""
        on = pd.Timestamp(on).date()
        dates = sorted(d for d in self.snapshots if d <= on)
        if not dates:
            raise KeyError(f"no instrument snapshot on or before {on}")
        return self.snapshots[dates[-1]]

    def futures(self, underlying: str, on, exchange="NFO") -> pd.DataFrame:
        df = self.as_of(on)
        f = df[(df["name"] == underlying) & (df["instrument_type"] == "FUT") & (df["exchange"] == exchange)]
        on_d = pd.Timestamp(on).date()
        f = f[f["expiry"].notna() & (f["expiry"] >= on_d)]
        return f.sort_values("expiry").reset_index(drop=True)


    def options(self, underlying: str, on, exchange="NFO", option_type=None) -> pd.DataFrame:
        """Return dated CE/PE contracts; token is metadata, not permanent identity."""
        df = self.as_of(on)
        mask = ((df["name"] == underlying) & df["instrument_type"].isin(["CE", "PE"])
                & (df["exchange"] == exchange) & df["expiry"].notna()
                & (df["expiry"] >= pd.Timestamp(on).date()))
        if option_type is not None:
            option_type = option_type.upper()
            if option_type not in ("CE", "PE"):
                raise ValueError("option_type must be CE or PE")
            mask &= df["instrument_type"].eq(option_type)
        return df.loc[mask].sort_values(
            ["expiry", "strike", "instrument_type", "tradingsymbol"]
        ).reset_index(drop=True)

    def option_contract(self, underlying: str, expiry, strike: float, option_type: str, on,
                        exchange="NFO") -> dict:
        """Resolve an option by its stable contract tuple within a dated snapshot."""
        option_type = option_type.upper()
        if option_type not in ("CE", "PE"):
            raise ValueError("option_type must be CE or PE")
        expiry = pd.Timestamp(expiry).date()
        chain = self.options(underlying, on, exchange, option_type)
        row = chain[(chain["expiry"] == expiry) & (chain["strike"].astype(float) == float(strike))]
        if len(row) != 1:
            raise KeyError(f"expected one {underlying} {expiry} {strike:g} {option_type}; found {len(row)}")
        r = row.iloc[0]
        return {
            "underlying": str(r["name"]), "expiry": r["expiry"], "strike": float(r["strike"]),
            "option_type": str(r["instrument_type"]), "tradingsymbol": str(r["tradingsymbol"]),
            "instrument_token": int(r["instrument_token"]), "lot_size": int(r["lot_size"]),
            "tick_size": float(r["tick_size"]), "exchange": str(r["exchange"]),
            "snapshot_date": max(d for d in self.snapshots if d <= pd.Timestamp(on).date()),
        }

    def contract(self, tradingsymbol: str, on) -> FuturesContract:
        df = self.as_of(on)
        row = df[df["tradingsymbol"] == tradingsymbol]
        if row.empty:
            raise KeyError(f"{tradingsymbol} not in the snapshot for {on}")
        r = row.iloc[0]
        return FuturesContract(
            symbol=r["tradingsymbol"], underlying=r["name"], exchange=r["exchange"],
            expiry=r["expiry"], lot_size=int(r["lot_size"]), tick_size=float(r["tick_size"]),
            multiplier=1.0, currency="INR", instrument_id=int(r["instrument_token"]),
            source=f"kite instrument dump as of {max(d for d in self.snapshots if d <= pd.Timestamp(on).date())}")


def select_contract(master: InstrumentMaster, underlying: str, on, roll_days_before_expiry=3) -> tuple[str, str]:
    """Nearest expiry at least ``roll_days_before_expiry`` days away. Returns (symbol, reason)."""
    f = master.futures(underlying, on)
    if f.empty:
        raise KeyError(f"no live {underlying} futures on {on}")
    on_d = pd.Timestamp(on).date()
    days = f["expiry"].map(lambda e: (e - on_d).days)
    eligible = f[days >= roll_days_before_expiry]
    if eligible.empty:
        return f.iloc[-1]["tradingsymbol"], "only contracts inside the roll window remain"
    row = eligible.iloc[0]
    reason = "front month" if row.name == 0 else f"rolled: front expires in {int(days.iloc[0])}d"
    return row["tradingsymbol"], reason


def roll_schedule(master: InstrumentMaster, underlying: str, trade_dates, roll_days_before_expiry=3) -> pd.DataFrame:
    rows = []
    for d in trade_dates:
        sym, why = select_contract(master, underlying, d, roll_days_before_expiry)
        rows.append({"trade_date": pd.Timestamp(d).date(), "contract": sym, "reason": why})
    return pd.DataFrame(rows)


def save_snapshot(dump_bytes: bytes, snapshot_date, root: Path) -> Path:
    """Store the raw dump immutably: data/raw/kite/instruments/NFO_<date>.csv"""
    p = Path(root) / f"NFO_{pd.Timestamp(snapshot_date).date()}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        raise FileExistsError(f"{p} already exists (raw snapshots are immutable)")
    p.write_bytes(dump_bytes)
    return p
