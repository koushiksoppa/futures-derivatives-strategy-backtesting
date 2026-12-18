"""Labelled, multi-contract event frames.

The row layout is the existing tick schema (``fdsb.tick.schema``: QUOTE /
TRADE / MBO / CLEAR / STATUS rows with ``bid_px_00`` ... columns), so every
existing consumer - validation, features, ``TickBacktester`` - reads labelled
frames unchanged. This module adds:

label columns      ``data_class``, ``granularity``, ``provider``, ``dataset``
contract columns   ``contract_key``, ``exchange``, ``segment``, ``underlying``,
                   ``contract_kind``, ``expiry``, ``strike``, ``option_type``

``instrument`` is set to ``contract_key`` so one frame can hold many
contracts (e.g. a whole option chain) and still be split, partitioned and
validated per contract. The original boolean ``synthetic`` column is kept and
derived from ``data_class``.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from fdsb.events.classification import (
    DataClass, Granularity, LabelError, check_provider_granularity, from_legacy_flag,
    legacy_synthetic_flag, reject_candles,
)
from fdsb.events.contracts import ContractId
from fdsb.events.provenance import Provenance

LABEL_COLUMNS = ["data_class", "granularity", "provider", "dataset"]
CONTRACT_COLUMNS = ["contract_key", "exchange", "segment", "underlying", "contract_kind",
                    "expiry", "strike", "option_type"]


def annotate(events: pd.DataFrame, provenance: Provenance,
             contracts: ContractId | Mapping[str, ContractId]) -> pd.DataFrame:
    """Return a copy of ``events`` with label and contract columns.

    ``contracts`` is one ``ContractId`` for a single-contract frame, or a
    mapping from the frame's ``instrument`` values (native symbols) to
    ``ContractId``. Every instrument must be mapped. The original native
    symbol is kept in ``native_symbol``.
    """
    reject_candles(events.columns)
    out = events.copy()
    if isinstance(contracts, ContractId):
        if "instrument" not in out:
            out["instrument"] = contracts.key
        symbols = out["instrument"].unique()
        if len(symbols) > 1:
            raise LabelError(f"frame holds {len(symbols)} instruments - pass a mapping per instrument")
        mapping = {sym: contracts for sym in symbols}
    else:
        mapping = dict(contracts)
    missing = sorted(set(out["instrument"].unique()) - set(mapping))
    if missing:
        raise LabelError(f"no contract identity for instruments {missing[:5]}")

    native = out["instrument"].astype(object).to_numpy()
    out["native_symbol"] = native
    rows = {sym: c.columns() for sym, c in mapping.items()}
    for col in CONTRACT_COLUMNS:
        values = [rows[s][col] for s in native]
        out[col] = np.asarray(values, dtype=float) if col == "strike" else pd.array(values, dtype=object)
    out["instrument"] = out["contract_key"]

    legacy = legacy_synthetic_flag(provenance.data_class)
    if "synthetic" in out and len(out) and (out["synthetic"].astype(bool) != legacy).any():
        raise LabelError(f"rows already carry synthetic={not legacy}, which contradicts "
                         f"data_class={provenance.data_class.value}")
    out["synthetic"] = legacy
    out["data_class"] = provenance.data_class.value
    out["granularity"] = provenance.granularity.value
    out["provider"] = provenance.provider
    out["dataset"] = provenance.dataset
    if "source" not in out or out["source"].isna().all():
        out["source"] = provenance.source_label
    return out


def data_class_of(events: pd.DataFrame) -> DataClass:
    """The single data class of a frame (labelled or legacy ``synthetic`` column)."""
    if "data_class" in events:
        values = events["data_class"].dropna().unique()
        if len(values) != 1:
            raise LabelError(f"frame must have exactly one data_class, found {list(values)}")
        return DataClass(values[0])
    if "synthetic" in events and len(events):
        flags = events["synthetic"].astype(bool).unique()
        if len(flags) != 1:
            raise LabelError("frame mixes synthetic and recorded rows")
        return from_legacy_flag(flags[0])
    raise LabelError("frame has neither data_class nor synthetic labels")


def check_labels(events: pd.DataFrame) -> None:
    """Raise ``LabelError`` unless a labelled frame is internally consistent."""
    reject_candles(events.columns)
    missing = [c for c in LABEL_COLUMNS + CONTRACT_COLUMNS + ["instrument", "synthetic"]
               if c not in events]
    if missing:
        raise LabelError(f"missing label columns {missing}")
    dc = data_class_of(events)
    grans = events["granularity"].dropna().unique()
    if len(grans) != 1:
        raise LabelError(f"frame must have exactly one granularity, found {list(grans)}")
    g = Granularity(grans[0])
    for provider in events["provider"].dropna().unique():
        check_provider_granularity(provider, g)
    if (events["synthetic"].astype(bool) != legacy_synthetic_flag(dc)).any():
        raise LabelError("synthetic column disagrees with data_class")
    if events["contract_key"].isna().any():
        raise LabelError("rows without a contract_key")
    if (events["instrument"] != events["contract_key"]).any():
        raise LabelError("instrument must equal contract_key in labelled frames")
    # one row per distinct (contract, identity columns): a contract whose rows disagree appears twice
    ident_cols = ["exchange", "underlying", "contract_kind", "expiry", "option_type"]
    ident = events[["contract_key"] + ident_cols].astype(object).where(events[["contract_key"] + ident_cols].notna(),
                                                                       None).drop_duplicates()
    for row in ident.itertuples(index=False):
        cols = ContractId.from_key(row.contract_key).columns()
        for c in ident_cols:
            if getattr(row, c) != cols[c]:
                raise LabelError(f"{c} of {row.contract_key} does not match its contract key")


def contracts_in(events: pd.DataFrame) -> list[ContractId]:
    return [ContractId.from_key(k) for k in sorted(events["contract_key"].unique())]


def split_by_contract(events: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Per-contract frames, each keeping the original row order."""
    return {k: g for k, g in events.groupby("contract_key", sort=True)}
