"""Exchange-aware Parquet store for labelled event frames, queryable with DuckDB.

Layout (git-ignored)::

    data/events/<data_class>/exchange=<EX>/dataset=<dataset>/trade_date=YYYY-MM-DD/
        underlying=<UNDERLYING>/part-<provenance id>.parquet
        underlying=<UNDERLYING>/part-<provenance id>.provenance.json

* The trade date comes from the calendar of each row's exchange
  (``fdsb.events.calendar``): CME rows roll at 17:00 CT, NSE rows use the IST
  date. CME's own ``fdsb.tick.storage.TickDataStore`` is unchanged.
* One directory per data class: actual, synthetic, fixture and
  reconstructed rows can never share a file, and reads re-check the labels.
* Partitioning stops at the underlying: a whole option chain of a day is one
  file, sorted by contract and time, so per-contract reads use Parquet
  row-group statistics instead of thousands of tiny files.
* Every file carries all columns (including ``trade_date``), so files are
  self-describing and DuckDB reads them with ``hive_partitioning = false``.
* Part files are named after their provenance, so re-ingesting the same raw
  file maps to the same name; ``mode`` decides between error, skip and
  overwrite. Writes are atomic (temporary file + rename).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from fdsb.config import PROJECT_ROOT
from fdsb.events.calendar import get_calendar
from fdsb.events.classification import DataClass, LabelError
from fdsb.events.provenance import Provenance
from fdsb.events.schema import check_labels, data_class_of

DEFAULT_EVENTS_ROOT = PROJECT_ROOT / "data" / "events"
WRITE_MODES = ("error", "skip", "overwrite")


def provenance_id(provenance: Provenance) -> str:
    return hashlib.sha256(provenance.to_json().encode()).hexdigest()[:16]


def _safe(value: str) -> str:
    v = str(value)
    if not v or any(c in v for c in '/\\:*?"<>|') or v in (".", ".."):
        raise ValueError(f"{v!r} cannot be used as a partition value")
    return v


class EventStore:
    def __init__(self, root=DEFAULT_EVENTS_ROOT):
        self.root = Path(root)

    # ------------------------------------------------------------------ paths
    def class_dir(self, data_class) -> Path:
        return self.root / DataClass(data_class).value

    def partition_dir(self, data_class, exchange, dataset, trade_date, underlying) -> Path:
        return (self.class_dir(data_class) / f"exchange={_safe(exchange.upper())}" / f"dataset={_safe(dataset)}"
                / f"trade_date={pd.Timestamp(trade_date).date().isoformat()}" / f"underlying={_safe(underlying)}")

    # ------------------------------------------------------------------ write
    def write(self, events: pd.DataFrame, provenance: Provenance, clock="ts_event", mode="error") -> list[Path]:
        """Partition and write a labelled frame. Returns the files written (or kept with ``skip``)."""
        if mode not in WRITE_MODES:
            raise ValueError(f"mode must be one of {WRITE_MODES}")
        check_labels(events)
        dc = data_class_of(events)
        if dc is not provenance.data_class:
            raise LabelError(f"frame is {dc.value} but provenance says {provenance.data_class.value}")
        for col, want in (("granularity", provenance.granularity.value), ("provider", provenance.provider),
                          ("dataset", provenance.dataset)):
            if set(events[col].unique()) != {want}:
                raise LabelError(f"{col} of the rows does not match the provenance ({want})")

        out = events.copy()
        out["trade_date"] = ""
        for ex, idx in out.groupby("exchange").groups.items():
            ts = out.loc[idx, clock].to_numpy(np.int64)
            out.loc[idx, "trade_date"] = pd.to_datetime(get_calendar(ex).trade_date(ts)).strftime("%Y-%m-%d")
        sort_cols = ["contract_key", clock] + (["sequence"] if "sequence" in out else [])

        pid = provenance_id(provenance)
        written = []
        for (ex, td, und), part in out.groupby(["exchange", "trade_date", "underlying"], sort=True):
            target = self.partition_dir(dc, ex, provenance.dataset, td, und) / f"part-{pid}.parquet"
            if target.exists():
                if mode == "error":
                    raise FileExistsError(f"{target} exists (use mode='skip' or 'overwrite')")
                if mode == "skip":
                    written.append(target)
                    continue
            target.parent.mkdir(parents=True, exist_ok=True)
            part = part.sort_values(sort_cols, kind="stable").reset_index(drop=True)
            tmp = target.with_name(target.name + ".partial")
            part.to_parquet(tmp, engine="pyarrow", index=False, compression="zstd", row_group_size=250_000)
            os.replace(tmp, target)
            meta = {"provenance": provenance.to_dict(), "rows": len(part), "clock": clock,
                    "contracts": sorted(part["contract_key"].unique())}
            target.with_name(f"part-{pid}.provenance.json").write_text(
                json.dumps(meta, indent=2, sort_keys=True, default=str), encoding="utf-8")
            written.append(target)
        return written

    # ------------------------------------------------------------------ discover
    def files(self, data_class, exchange=None, dataset=None, start=None, end=None, underlying=None) -> list[Path]:
        base = self.class_dir(data_class)
        if not base.exists():
            return []
        pat = (f"exchange={exchange.upper() if exchange else '*'}/dataset={dataset or '*'}/trade_date=*/"
               f"underlying={underlying.upper() if underlying else '*'}/part-*.parquet")
        lo = pd.Timestamp(start).date().isoformat() if start is not None else None
        hi = pd.Timestamp(end).date().isoformat() if end is not None else None
        out = []
        for f in sorted(base.glob(pat)):
            td = f.parent.parent.name.split("=", 1)[1]
            if (lo is None or td >= lo) and (hi is None or td <= hi):
                out.append(f)
        return out

    def trade_dates(self, data_class, exchange=None, dataset=None) -> list[str]:
        return sorted({f.parent.parent.name.split("=", 1)[1] for f in self.files(data_class, exchange, dataset)})

    def provenance(self, path) -> dict:
        p = Path(path)
        return json.loads(p.with_name(p.name.replace(".parquet", ".provenance.json")).read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ read
    def read(self, data_class, exchange=None, dataset=None, start=None, end=None, underlying=None,
             contracts=None, columns=None, clock="ts_event") -> pd.DataFrame:
        """Events of one data class, merged chronologically across contracts.

        Rows are ordered by ``clock``, then ``sequence`` (within-contract
        order of simultaneous events) and ``contract_key`` (a deterministic
        tie-break across contracts)."""
        files = self.files(data_class, exchange, dataset, start, end, underlying)
        if not files:
            raise FileNotFoundError(f"no {DataClass(data_class).value} event files match")
        keys = None if contracts is None else [c.key if hasattr(c, "key") else str(c) for c in contracts]
        filters = [("contract_key", "in", keys)] if keys else None
        frames = [pd.read_parquet(f, engine="pyarrow", columns=columns, filters=filters) for f in files]
        df = pd.concat([f for f in frames if len(f)], ignore_index=True) if any(len(f) for f in frames) \
            else frames[0].iloc[0:0]
        if columns is None and len(df):
            check_labels(df)
        if "data_class" in df and len(df) and data_class_of(df) is not DataClass(data_class):
            raise LabelError("stored rows do not belong to the requested data class")
        order = [c for c in (clock, "sequence", "contract_key") if c in df]
        return df.sort_values(order, kind="stable").reset_index(drop=True) if order else df

    # ------------------------------------------------------------------ DuckDB
    def query(self, sql: str, data_class, exchange=None, dataset=None, **params) -> pd.DataFrame:
        """Run ``sql`` against a view ``events`` over the matching files (needs ``duckdb``)."""
        import duckdb

        files = self.files(data_class, exchange, dataset)
        if not files:
            raise FileNotFoundError(f"no {DataClass(data_class).value} event files match")
        con = duckdb.connect()
        try:
            listing = ", ".join("'" + f.as_posix().replace("'", "''") + "'" for f in files)
            con.execute(f"CREATE VIEW events AS SELECT * FROM read_parquet([{listing}], "
                        f"hive_partitioning = false, union_by_name = true)")
            return con.execute(sql, params or None).df()
        finally:
            con.close()
