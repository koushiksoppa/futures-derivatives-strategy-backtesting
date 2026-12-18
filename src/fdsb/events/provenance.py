"""Provenance carried by every normalized event dataset.

A ``Provenance`` record answers: who supplied the data, what class and
granularity it is, which raw files (by sha256) it came from, which adapter
normalized it, and what the timestamps mean. It is written next to the
normalized Parquet files and printed in report headers.

Rules enforced on construction:

* ``actual`` data must name at least one preserved raw source file;
* ``reconstructed`` data must name what it was derived from;
* broker snapshot feeds (Kite) can only be ``depth_snapshot``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from fdsb.events.classification import DataClass, Granularity, LabelError, check_provider_granularity

TIMESTAMP_SOURCES = ("exchange", "vendor", "capture", "generated")


@dataclass(frozen=True)
class SourceFile:
    path: str                  # path inside the raw store
    sha256: str
    size_bytes: int


@dataclass(frozen=True)
class Provenance:
    provider: str                          # nse, databento, truedata, kite, fdsb (generator), ...
    dataset: str                           # provider dataset / product name
    data_class: DataClass
    granularity: Granularity
    adapter: str                           # module or class that produced the events
    adapter_version: str = "1"
    timestamp_source: str = "exchange"     # what ts_event means
    timestamp_resolution_ns: int = 1
    source_files: tuple[SourceFile, ...] = ()
    derived_from: tuple[str, ...] = ()     # dataset ids / sha256 of parent data (reconstructed)
    licence: str = ""
    notes: str = ""
    extra: dict = field(default_factory=dict, compare=False)

    def __post_init__(self):
        set_ = object.__setattr__
        set_(self, "provider", str(self.provider).lower())
        set_(self, "data_class", DataClass(self.data_class))
        set_(self, "granularity", check_provider_granularity(self.provider, self.granularity))
        set_(self, "source_files", tuple(s if isinstance(s, SourceFile) else SourceFile(**s)
                                         for s in self.source_files))
        set_(self, "derived_from", tuple(self.derived_from))
        if not self.provider or not self.dataset or not self.adapter:
            raise LabelError("provider, dataset and adapter are required")
        if self.timestamp_source not in TIMESTAMP_SOURCES:
            raise LabelError(f"timestamp_source must be one of {TIMESTAMP_SOURCES}")
        if int(self.timestamp_resolution_ns) <= 0:
            raise LabelError("timestamp_resolution_ns must be positive")
        if self.data_class is DataClass.ACTUAL and not self.source_files:
            raise LabelError("actual data must reference its preserved raw source files")
        if self.data_class is DataClass.RECONSTRUCTED and not self.derived_from:
            raise LabelError("reconstructed data must say what it was derived from")
        if self.data_class is DataClass.SYNTHETIC and self.timestamp_source != "generated":
            raise LabelError("synthetic data has generated timestamps (timestamp_source='generated')")

    @property
    def source_label(self) -> str:
        """Short value for the per-row ``source`` column."""
        return f"{self.data_class.value}:{self.provider}:{self.dataset}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["data_class"] = self.data_class.value
        d["granularity"] = self.granularity.value
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Provenance":
        d = dict(d)
        d["source_files"] = tuple(SourceFile(**s) for s in d.get("source_files", ()))
        d["derived_from"] = tuple(d.get("derived_from", ()))
        return cls(**d)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    def header(self) -> str:
        """One-line provenance header for reports."""
        files = ", ".join(s.sha256[:12] for s in self.source_files) or "none"
        return (f"data: {self.data_class.value} | granularity: {self.granularity.value} | "
                f"provider: {self.provider} | dataset: {self.dataset} | "
                f"timestamps: {self.timestamp_source} ({self.timestamp_resolution_ns} ns) | "
                f"adapter: {self.adapter} v{self.adapter_version} | raw sha256: {files}")
