"""Generic vendor CSV adapter driven by an explicit schema configuration.

Nothing is guessed from headers: a ``CsvSchema`` (Python dict or JSON file)
states which source column feeds which standard event column, how
timestamps are encoded, how instruments map to contracts and which
granularity the export is. Every configured source column must exist, every
value must parse, and every row must resolve to a contract; otherwise the
file is rejected (``errors="raise"``) or the bad rows are dropped *and
listed* (``errors="report"``).

Example (a TrueData-style trade export; the column names are the vendor's)::

    {
      "provider": "truedata", "dataset": "nfo_ticks", "granularity": "trade_tick",
      "timestamp": {"column": "timestamp", "format": "%Y-%m-%d %H:%M:%S.%f", "timezone": "Asia/Kolkata"},
      "timestamp_source": "vendor", "timestamp_resolution_ns": 1000000,
      "instrument": {"column": "symbol"},
      "contracts": {"NIFTY26DEC26000CE": "NSE:NFO:NIFTY:OPT:2026-12-29:26000:CE"},
      "event_type": {"value": "TRADE"},
      "columns": {"trade_px": "ltp", "trade_sz": "ltq"}
    }

Instruments resolve through either ``contracts`` (native symbol -> contract
key) or ``registry_source`` (a dated ``ContractRegistry`` id space such as
``kite_instrument_token``, resolved on the exchange trade date of each row).

Candle exports are refused: ``open/high/low/close`` are not event columns,
so a schema that maps them is invalid. Vendor *snapshot* exports must use
``depth_snapshot``; data from Kite can only ever be ``depth_snapshot``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from fdsb.events.adapters import ProviderAdapter
from fdsb.events.calendar import get_calendar
from fdsb.events.classification import (
    CANDLE_COLUMNS, CandleDataError, Granularity, LabelError, check_provider_granularity,
)
from fdsb.events.contracts import ContractId, ContractRegistry
from fdsb.events.provenance import TIMESTAMP_SOURCES
from fdsb.tick.schema import EVENT_TYPES

_LEVEL_RE = re.compile(r"^(bid|ask)_(px|sz|ct)_\d{2}$")
NUMERIC_TARGETS = {"trade_px", "trade_sz", "price", "size", "order_id", "sequence"}
TEXT_TARGETS = {"side", "action"}
EPOCH_UNITS = {"epoch_ns": 1, "epoch_us": 1_000, "epoch_ms": 1_000_000, "epoch_s": 1_000_000_000}
REQUIRED = {
    Granularity.ORDER_LEVEL: {"order_id", "side", "action", "price", "size"},
    Granularity.TRADE_TICK: {"trade_px", "trade_sz"},
    Granularity.L1_TICK: {"bid_px_00", "ask_px_00", "bid_sz_00", "ask_sz_00"},
    Granularity.DEPTH_SNAPSHOT: {"bid_px_00", "ask_px_00", "bid_sz_00", "ask_sz_00"},
}


class CsvSchemaError(ValueError):
    """The schema configuration itself is invalid."""


@dataclass(frozen=True)
class CsvSchema:
    provider: str
    dataset: str
    granularity: Granularity
    timestamp: dict                               # {"column", "format", "timezone"}
    instrument: dict                              # {"column"}
    columns: dict                                 # target -> source column
    exchange: str = "NSE"                         # calendar used to date rows for registry lookups
    event_type: dict = field(default_factory=lambda: {"value": "TRADE"})   # {"value"} or {"column", "map"}
    recv_timestamp: dict | None = None
    timestamp_source: str = "vendor"
    timestamp_resolution_ns: int = 1_000_000
    contracts: dict | None = None                 # native symbol -> contract key
    registry_source: str | None = None
    aggressor: dict | None = None                 # {"column", "map": {"B": 1, "S": -1}}
    price_divisor: float = 1.0                    # e.g. 100 for prices in paise
    delimiter: str = ","
    encoding: str = "utf-8"
    licence: str = ""

    def __post_init__(self):
        set_ = object.__setattr__
        set_(self, "provider", str(self.provider).lower())
        set_(self, "granularity", check_provider_granularity(self.provider, self.granularity))
        targets = set(self.columns)
        candle = {t for t in targets if t.lower() in CANDLE_COLUMNS | {"volume"}}
        if candle:
            raise CandleDataError(f"schema maps candle columns {sorted(candle)} - candles are not events")
        allowed = NUMERIC_TARGETS | TEXT_TARGETS
        unknown = sorted(t for t in targets if t not in allowed and not _LEVEL_RE.match(t))
        if unknown:
            raise CsvSchemaError(f"unknown target columns {unknown}")
        missing = sorted(REQUIRED[self.granularity] - targets)
        if missing:
            raise CsvSchemaError(f"{self.granularity.value} needs target columns {missing}")
        for name, ts in (("timestamp", self.timestamp), ("recv_timestamp", self.recv_timestamp)):
            if ts is None:
                continue
            if "column" not in ts or "format" not in ts:
                raise CsvSchemaError(f"{name} needs 'column' and 'format'")
            if ts["format"] not in EPOCH_UNITS and "timezone" not in ts:
                raise CsvSchemaError(f"{name}: text timestamps need an explicit 'timezone'")
        if "column" not in self.instrument:
            raise CsvSchemaError("instrument needs a 'column'")
        if (self.contracts is None) == (self.registry_source is None):
            raise CsvSchemaError("give exactly one of 'contracts' or 'registry_source'")
        if "value" in self.event_type:
            if self.event_type["value"] not in EVENT_TYPES:
                raise CsvSchemaError(f"event type must be one of {EVENT_TYPES}")
        elif not ("column" in self.event_type and "map" in self.event_type):
            raise CsvSchemaError("event_type needs 'value' or 'column' + 'map'")
        elif set(self.event_type["map"].values()) - set(EVENT_TYPES):
            raise CsvSchemaError(f"event_type map values must be in {EVENT_TYPES}")
        if self.timestamp_source not in TIMESTAMP_SOURCES:
            raise CsvSchemaError(f"timestamp_source must be one of {TIMESTAMP_SOURCES}")
        if not self.price_divisor > 0:
            raise CsvSchemaError("price_divisor must be positive")

    @classmethod
    def from_dict(cls, d: dict) -> "CsvSchema":
        known = set(cls.__dataclass_fields__)
        extra = sorted(set(d) - known)
        if extra:
            raise CsvSchemaError(f"unknown schema keys {extra}")
        return cls(**d)

    @classmethod
    def from_json(cls, path) -> "CsvSchema":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def source_columns(self) -> set:
        cols = set(self.columns.values()) | {self.timestamp["column"], self.instrument["column"]}
        if self.recv_timestamp:
            cols.add(self.recv_timestamp["column"])
        if "column" in self.event_type:
            cols.add(self.event_type["column"])
        if self.aggressor:
            cols.add(self.aggressor["column"])
        return cols


def _parse_ts(series: pd.Series, spec: dict) -> tuple[np.ndarray, np.ndarray]:
    """(ns int64, ok mask)."""
    fmt = spec["format"]
    if fmt in EPOCH_UNITS:
        v = pd.to_numeric(series, errors="coerce")
        ok = (v.notna() & (v.fillna(-1) >= 0) & (v.fillna(0) % 1 == 0)).to_numpy()
        return np.where(ok, v.fillna(0), 0).astype("int64") * EPOCH_UNITS[fmt], ok
    t = pd.to_datetime(series, format=None if fmt == "iso" else fmt, errors="coerce")
    ok = t.notna().to_numpy()
    if t.dt.tz is None:
        t = t.dt.tz_localize(spec["timezone"], ambiguous="NaT", nonexistent="NaT")
        ok = ok & t.notna().to_numpy()
    # pandas 3 may parse at microsecond resolution: convert explicitly to nanoseconds
    t = t.dt.tz_convert("UTC").fillna(pd.Timestamp(0, tz="UTC")).dt.as_unit("ns")
    return t.astype("int64").to_numpy(), ok


class VendorCsvAdapter(ProviderAdapter):
    """Adapter for one ``CsvSchema``; its provider / dataset / granularity come from the schema."""

    version = "1"

    def __init__(self, schema: CsvSchema, errors="raise", chunk_rows=500_000):
        if errors not in ("raise", "report"):
            raise ValueError("errors must be 'raise' or 'report'")
        self.schema, self.errors, self.chunk_rows = schema, errors, int(chunk_rows)
        self.provider, self.dataset = schema.provider, schema.dataset
        self.granularities = frozenset({schema.granularity})
        self.timestamp_source = schema.timestamp_source
        self.timestamp_resolution_ns = schema.timestamp_resolution_ns
        self.licence = schema.licence
        self.report = {"rows": 0, "accepted": 0, "errors": {}}
        self._row0 = 0

    def read_raw(self, path):
        header = pd.read_csv(path, nrows=0, sep=self.schema.delimiter, encoding=self.schema.encoding)
        missing = sorted(self.schema.source_columns() - set(header.columns))
        if missing:
            raise CsvSchemaError(f"{Path(path).name} lacks configured columns {missing}")
        yield from pd.read_csv(path, sep=self.schema.delimiter, encoding=self.schema.encoding, dtype=str,
                               keep_default_na=False, chunksize=self.chunk_rows)

    def _fail(self, rule, mask, rows):
        if mask.any():
            e = self.report["errors"].setdefault(rule, [0, []])
            e[0] += int(mask.sum())
            e[1] = (e[1] + rows[mask][:5].tolist())[:5]
        return mask

    def normalize(self, chunk: pd.DataFrame, registry: ContractRegistry | None = None):
        s = self.schema
        n = len(chunk)
        rows = np.arange(self._row0 + 1, self._row0 + n + 1)        # 1-based data row numbers
        self._row0 += n
        self.report["rows"] += n
        bad = np.zeros(n, bool)

        ts, ok = _parse_ts(chunk[s.timestamp["column"]], s.timestamp)
        bad |= self._fail(f"{s.timestamp['column']}: unparseable timestamp", ~ok, rows)
        ev = pd.DataFrame({"ts_event": ts})
        if s.recv_timestamp:
            rts, rok = _parse_ts(chunk[s.recv_timestamp["column"]], s.recv_timestamp)
            bad |= self._fail(f"{s.recv_timestamp['column']}: unparseable timestamp", ~rok, rows)
            ev["ts_recv"] = rts
        else:
            ev["ts_recv"] = ts
        ev["sequence"] = rows

        if "value" in s.event_type:
            ev["event_type"] = s.event_type["value"]
        else:
            et = chunk[s.event_type["column"]].map(s.event_type["map"])
            bad |= self._fail(f"{s.event_type['column']}: unmapped event type", et.isna().to_numpy(), rows)
            ev["event_type"] = et.fillna("").to_numpy()

        for target, src in s.columns.items():
            raw = chunk[src]
            if target in TEXT_TARGETS:
                ev[target] = raw.to_numpy()
                continue
            v = pd.to_numeric(raw.replace("", np.nan), errors="coerce")
            bad |= self._fail(f"{src}: not a number", (v.isna() & raw.ne("")).to_numpy(), rows)
            if "_px_" in target or target in ("trade_px", "price"):
                v = v / s.price_divisor
            ev[target] = v.to_numpy(float) if target != "order_id" else v.fillna(0).astype("int64").to_numpy()
        if s.aggressor:
            ag = chunk[s.aggressor["column"]].map(s.aggressor["map"])
            bad |= self._fail(f"{s.aggressor['column']}: unmapped aggressor", ag.isna().to_numpy(), rows)
            ev["aggressor"] = ag.fillna(0).astype("int8").to_numpy()
        elif "trade_px" in ev:
            ev["aggressor"] = np.int8(0)

        native = chunk[s.instrument["column"]].astype(str).str.strip().to_numpy()
        ev["instrument"] = native
        contracts, unresolved = {}, np.zeros(n, bool)
        if s.contracts is not None:
            for sym in pd.unique(native):
                if sym in s.contracts:
                    contracts[sym] = ContractId.from_key(s.contracts[sym])
            unresolved = ~np.isin(native, list(contracts))
        else:
            if registry is None:
                raise CsvSchemaError("registry_source is configured but no ContractRegistry was given")
            day = get_calendar(s.exchange).trade_date(np.where(bad, 0, ts))
            keyed = pd.Series([f"{x}@{d}" for x, d in zip(native, day.astype(str))])
            for kd in keyed.unique():
                sym, d = kd.rsplit("@", 1)
                try:
                    contracts[kd] = registry.resolve(s.registry_source, sym, d)
                except KeyError:
                    pass
            ev["instrument"] = keyed.to_numpy()
            unresolved = ~keyed.isin(list(contracts)).to_numpy()
        bad |= self._fail(f"{s.instrument['column']}: no contract for this symbol / date", unresolved, rows)

        if bad.any() and self.errors == "raise":
            raise LabelError("invalid vendor rows:\n  " + "\n  ".join(
                f"{rule}: {c} row(s), e.g. data row {', '.join(map(str, first))}"
                for rule, (c, first) in sorted(self.report["errors"].items())))
        ev = ev[~bad].reset_index(drop=True)
        self.report["accepted"] += len(ev)
        used = set(ev["instrument"].unique())
        return ev, {k: v for k, v in contracts.items() if k in used}
