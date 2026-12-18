"""Databento (CME Globex MDP 3.0) as a provider adapter of the event layer.

A thin wrapper: decoding and normalisation are exactly ``fdsb.tick.databento``
(``load``), unchanged, so CME results stay bit-for-bit what they were. The
wrapper only adds what the event layer needs - raw-file preservation,
contract identity, labels and provenance - through ``fdsb.events.adapters``.

Schema -> granularity
---------------------
``mbo``     -> ``order_level``  (every order add / modify / cancel / fill)
``mbp-10``  -> ``l1_tick``      (every book update, 10 price levels; not conflated)
``mbp-1``   -> ``l1_tick``
``trades``  -> ``trade_tick``

``definition``, ``statistics`` and ``status`` are reference / control data,
not event streams; they stay available through ``fdsb.tick.databento.load``.

Contract identity comes from the vendor's own definition records
(``contracts_from_definitions``): outright futures map to
``CME:GLBX:<asset>:FUT:<expiry date in Chicago time>``. Other instrument
classes (options, spreads) are listed as unsupported rather than guessed.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from fdsb.events.adapters import ProviderAdapter
from fdsb.events.classification import Granularity, LabelError
from fdsb.events.contracts import ContractId
from fdsb.tick import databento

SCHEMA_GRANULARITY = {
    "mbo": Granularity.ORDER_LEVEL,
    "mbp-10": Granularity.L1_TICK,
    "mbp-1": Granularity.L1_TICK,
    "trades": Granularity.TRADE_TICK,
}
CME_TZ = "America/Chicago"


def contracts_from_definitions(definitions: pd.DataFrame, exchange="CME", segment="GLBX"):
    """``{raw_symbol: ContractId}`` for outright futures, plus the symbols left unmapped."""
    out, unsupported = {}, []
    for r in definitions.to_dict("records"):
        sym = r["raw_symbol"]
        if r["instrument_class"] != "F" or pd.isna(r["expiration_ns"]):
            unsupported.append(sym)
            continue
        expiry = pd.Timestamp(int(r["expiration_ns"]), tz="UTC").tz_convert(CME_TZ).date()
        c = ContractId.future(exchange, segment, r["asset"], expiry)
        if sym in out and out[sym] != c:
            raise ValueError(f"definitions disagree for {sym}: {out[sym].key} vs {c.key}")
        out[sym] = c
    return out, sorted(set(unsupported) - set(out))


class DatabentoAdapter(ProviderAdapter):
    provider = "databento"
    dataset = "glbx_mdp3"
    granularities = frozenset(SCHEMA_GRANULARITY.values())
    version = "1"
    timestamp_source = "exchange"
    timestamp_resolution_ns = 1
    licence = databento.LICENSE_NOTE

    def __init__(self, contracts: Mapping[str, ContractId]):
        self.contracts = dict(contracts)
        self._requested: Granularity | None = None
        self.vendor_provenance: dict | None = None

    def provenance(self, data_class, granularity, source_files=(), derived_from=(), notes=""):
        self._requested = Granularity(granularity)
        return super().provenance(data_class, granularity, source_files, derived_from, notes)

    def read_raw(self, path):
        frame, prov = databento.load(path)          # the existing decoder, unchanged
        schema = prov["schema"]
        if schema not in SCHEMA_GRANULARITY:
            raise LabelError(f"Databento schema {schema!r} is reference / control data, not an event stream")
        if self._requested is not None and SCHEMA_GRANULARITY[schema] is not self._requested:
            raise LabelError(f"{schema} files are {SCHEMA_GRANULARITY[schema].value}, "
                             f"not {self._requested.value}")
        self.vendor_provenance = prov
        yield frame

    def normalize(self, chunk, registry=None):
        events = chunk.drop(columns=["synthetic"])          # the label is re-derived from the data class
        missing = sorted(set(events["instrument"].unique()) - set(self.contracts))
        if missing:
            raise LabelError(f"no contract identity for {missing[:5]} (pass contracts_from_definitions output)")
        return events, {s: self.contracts[s] for s in events["instrument"].unique()}
