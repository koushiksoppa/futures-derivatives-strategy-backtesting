"""Tick-data storage with strict separation of data classes.

Layout (under ``data/``; every path below is git-ignored - licensed market
data and anything derived from it at tick level is never committed)::

    raw/<vendor>/<dataset>/<schema>/<file>.dbn.zst        vendor files, never modified
    normalized/real/<dataset>/<kind>/trade_date=YYYY-MM-DD/instrument=<raw_symbol>/*.parquet
    normalized/synthetic/<name>/<kind>/...                 generated data only
    manifests/<data_class>/<dataset>/<kind>/<file>.json    provenance, sha256, licence

* A frame is written to the ``real`` root only if every row has
  ``synthetic == False``, and to the ``synthetic`` root only if every row
  has ``synthetic == True``; mixed frames are rejected.
* Reads verify the label again, so a mis-filed file cannot leak into a
  study of the other class.
* Hive partitions (``trade_date``, ``instrument``) let DuckDB / pyarrow
  prune months of data without reading it.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fdsb.config import PROJECT_ROOT
from fdsb.tick.sessions import trade_date as cme_trade_date

REAL, SYNTHETIC = "real", "synthetic"
DATA_CLASSES = (REAL, SYNTHETIC)


def assert_single_class(df: pd.DataFrame, expected: str):
    if expected not in DATA_CLASSES:
        raise ValueError(f"data_class must be one of {DATA_CLASSES}")
    if "synthetic" not in df.columns:
        raise ValueError("frame has no 'synthetic' label column")
    vals = set(df["synthetic"].astype(bool).unique())
    want = {expected == SYNTHETIC}
    if vals and vals != want:
        raise ValueError(f"refusing to treat {sorted(vals)} synthetic-labelled rows as '{expected}' data")


class TickDataStore:
    def __init__(self, root=None):
        self.root = Path(root) if root else PROJECT_ROOT / "data"

    # ------------------------------------------------------------------ paths
    def raw_dir(self, vendor, dataset, schema):
        return self.root / "raw" / vendor / dataset / schema

    def normalized_dir(self, data_class, dataset, kind):
        if data_class not in DATA_CLASSES:
            raise ValueError(f"data_class must be one of {DATA_CLASSES}")
        return self.root / "normalized" / data_class / dataset / kind

    def manifest_path(self, data_class, dataset, kind, name):
        return self.root / "manifests" / data_class / dataset / kind / f"{name}.json"

    # ------------------------------------------------------------------ write / read
    def write(self, df: pd.DataFrame, data_class, dataset, kind, provenance=None, name=None,
              clock="ts_recv"):
        """Write a normalised frame as hive-partitioned Parquet (+ manifest)."""
        assert_single_class(df, data_class)
        out = df.copy()
        if clock in out.columns and "trade_date" not in out.columns:
            out["trade_date"] = cme_trade_date(out[clock].to_numpy(np.int64)).astype(str)
        if "instrument" in out.columns:
            out["instrument"] = out["instrument"].fillna("UNMAPPED").astype(str)
        parts = [c for c in ("trade_date", "instrument") if c in out.columns]
        target = self.normalized_dir(data_class, dataset, kind)
        target.mkdir(parents=True, exist_ok=True)
        out.to_parquet(target, engine="pyarrow", index=False, partition_cols=parts or None,
                       compression="zstd")
        if provenance is not None:
            m = self.manifest_path(data_class, dataset, kind, name or provenance.get("file", kind))
            m.parent.mkdir(parents=True, exist_ok=True)
            m.write_text(json.dumps({**provenance, "data_class": data_class, "rows": len(out),
                                     "partitions": parts}, indent=2, default=str), encoding="utf-8")
        return target

    def read(self, data_class, dataset, kind, trade_dates=None, instrument=None, columns=None):
        path = self.normalized_dir(data_class, dataset, kind)
        if not path.exists():
            raise FileNotFoundError(path)
        filters = []
        if trade_dates is not None:
            filters.append(("trade_date", "in", [str(d) for d in trade_dates]))
        if instrument is not None:
            filters.append(("instrument", "==", instrument))
        df = pd.read_parquet(path, engine="pyarrow", columns=columns, filters=filters or None)
        for c in ("trade_date", "instrument"):
            if c in df.columns and isinstance(df[c].dtype, pd.CategoricalDtype):
                df[c] = df[c].astype(str)
        if "synthetic" in df.columns:
            assert_single_class(df, data_class)
        sort = [c for c in ("ts_recv", "sequence") if c in df.columns]
        return df.sort_values(sort, kind="stable").reset_index(drop=True) if sort else df

    def glob(self, data_class, dataset, kind):
        """Parquet glob for DuckDB, e.g. ``read_parquet(glob, hive_partitioning=true)``."""
        return str(self.normalized_dir(data_class, dataset, kind) / "**" / "*.parquet")
