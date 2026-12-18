"""Provider-independent ingestion interface.

A provider adapter (NSE Data & Analytics, a vendor export, Databento, a
Kite capture, ...) only has to say what it can deliver and how to turn its
raw chunks into standard event rows. Preservation of the raw file, contract
identity, labels and label checks are done here, the same way for every
provider, so the core engine never changes when a source is added.

Flow of ``ingest``::

    raw file --RawStore.preserve--> immutable copy (sha256)
             --adapter.read_raw---> chunks (bytes / records, untouched)
             --adapter.normalize--> events + {native symbol: ContractId}
             --annotate / check---> labelled multi-contract frame
"""

from __future__ import annotations

import abc
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Callable, ClassVar

import pandas as pd

from fdsb.events.classification import DataClass, Granularity, LabelError, reject_candles
from fdsb.events.contracts import ContractId, ContractRegistry
from fdsb.events.provenance import Provenance
from fdsb.events.raw import RawStore
from fdsb.events.schema import annotate, check_labels


class ProviderAdapter(abc.ABC):
    provider: ClassVar[str]
    dataset: ClassVar[str]
    granularities: ClassVar[frozenset[Granularity]]   # what this source can deliver
    version: ClassVar[str] = "1"
    timestamp_source: ClassVar[str] = "exchange"
    timestamp_resolution_ns: ClassVar[int] = 1
    licence: ClassVar[str] = ""

    @abc.abstractmethod
    def read_raw(self, path) -> Iterator[Any]:
        """Yield raw chunks of the preserved file without altering it."""

    @abc.abstractmethod
    def normalize(self, chunk, registry: ContractRegistry) -> tuple[pd.DataFrame, Mapping[str, ContractId]]:
        """Standard event rows for one chunk, plus the identity of each ``instrument`` value."""

    def provenance(self, data_class, granularity, source_files=(), derived_from=(), notes="") -> Provenance:
        g = Granularity(granularity)
        if g not in self.granularities:
            raise LabelError(f"{type(self).__name__} cannot deliver {g.value} data "
                             f"(declared: {sorted(x.value for x in self.granularities)})")
        return Provenance(
            provider=self.provider, dataset=self.dataset, data_class=data_class, granularity=g,
            adapter=f"{type(self).__module__}.{type(self).__name__}", adapter_version=self.version,
            timestamp_source=self.timestamp_source, timestamp_resolution_ns=self.timestamp_resolution_ns,
            source_files=tuple(source_files), derived_from=tuple(derived_from), licence=self.licence,
            notes=notes)


@dataclass
class IngestResult:
    provenance: Provenance
    raw_path: str
    rows: int
    chunks: int
    contracts: list[str]
    events: pd.DataFrame | None       # None when a sink consumed the chunks


def ingest(adapter: ProviderAdapter, path, granularity, data_class=DataClass.ACTUAL,
           raw_store: RawStore | None = None, registry: ContractRegistry | None = None,
           sink: Callable[[pd.DataFrame], None] | None = None, notes="") -> IngestResult:
    """Preserve ``path``, normalize it chunk by chunk and label every row.

    With ``sink`` each labelled chunk is handed over and not kept in memory
    (large files); otherwise the concatenated frame is returned.
    """
    dc = DataClass(data_class)
    if dc not in (DataClass.ACTUAL, DataClass.FIXTURE):
        raise LabelError("only delivered files (actual or fixture) are ingested; synthetic and "
                         "reconstructed events are produced by code, not adapters")
    store = raw_store or RawStore()
    rec = store.preserve(path, adapter.provider, adapter.dataset, dc, licence=adapter.licence)
    prov = adapter.provenance(dc, granularity, source_files=[rec.source_file()], notes=notes)
    registry = registry or ContractRegistry()

    frames, rows, n_chunks, keys = [], 0, 0, set()
    for chunk in adapter.read_raw(rec.path):
        events, contracts = adapter.normalize(chunk, registry)
        n_chunks += 1
        if not len(events):                     # e.g. a block of heartbeats or of rejected records
            continue
        reject_candles(events.columns)
        labelled = annotate(events, prov, contracts)
        check_labels(labelled)
        rows += len(labelled)
        keys.update(labelled["contract_key"].unique())
        if sink is not None:
            sink(labelled)
        else:
            frames.append(labelled)
    events = None if sink is not None else (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame())
    return IngestResult(prov, rec.path, rows, n_chunks, sorted(keys), events)
