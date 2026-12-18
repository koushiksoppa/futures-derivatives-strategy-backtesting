"""Immutable raw-file store.

Vendor / exchange files are copied in once, byte-for-byte, and never
modified. Everything downstream (normalized Parquet, quality reports,
backtests) refers back to them by sha256.

Layout (git-ignored)::

    data/raw_events/<provider>/<dataset>/<original file name>
    data/raw_events/<provider>/<dataset>/<original file name>.manifest.json

* ``preserve`` hashes the source, copies to a temporary name, re-hashes the
  copy, then atomically renames it and marks it read-only.
* Preserving the same bytes again is a no-op; a *different* file with the
  same name is refused (a vendor re-delivery must get a new name).
* ``verify`` re-hashes a stored file against its manifest.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from fdsb.config import PROJECT_ROOT
from fdsb.events.classification import DataClass
from fdsb.events.provenance import SourceFile

DEFAULT_RAW_ROOT = PROJECT_ROOT / "data" / "raw_events"


class RawConflictError(FileExistsError):
    """A different file with the same name is already preserved."""


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class RawRecord:
    path: str                  # absolute path of the preserved copy
    relative_path: str         # path inside the store
    sha256: str
    size_bytes: int
    provider: str
    dataset: str
    data_class: str
    original_name: str
    preserved_utc: str
    licence: str = ""
    notes: str = ""

    def source_file(self) -> SourceFile:
        return SourceFile(self.relative_path, self.sha256, self.size_bytes)


def _check_part(name, value):
    if not value or any(c in value for c in '/\\:') or value in (".", ".."):
        raise ValueError(f"{name} must be a simple directory name (got {value!r})")


class RawStore:
    def __init__(self, root=DEFAULT_RAW_ROOT):
        self.root = Path(root)

    def _dest(self, provider, dataset, name) -> Path:
        _check_part("provider", provider)
        _check_part("dataset", dataset)
        return self.root / provider / dataset / name

    @staticmethod
    def _manifest_path(dest: Path) -> Path:
        return dest.with_name(dest.name + ".manifest.json")

    def preserve(self, src, provider: str, dataset: str, data_class, licence="", notes="") -> RawRecord:
        src = Path(src)
        dc = DataClass(data_class)
        if dc in (DataClass.SYNTHETIC, DataClass.RECONSTRUCTED):
            raise ValueError(f"{dc.value} data is generated, not delivered - it has no raw file")
        sha = file_sha256(src)
        dest = self._dest(provider.lower(), dataset, src.name)
        if dest.exists():
            existing = self.record(dest)
            if existing.sha256 != sha:
                raise RawConflictError(f"{dest} already holds different bytes "
                                       f"({existing.sha256[:12]} != {sha[:12]})")
            return existing

        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".partial")
        shutil.copyfile(src, tmp)
        if file_sha256(tmp) != sha:
            tmp.unlink()
            raise OSError(f"copy of {src} does not match its source hash")
        os.replace(tmp, dest)
        os.chmod(dest, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)

        rec = RawRecord(
            path=str(dest), relative_path=dest.relative_to(self.root).as_posix(), sha256=sha,
            size_bytes=dest.stat().st_size, provider=provider.lower(), dataset=dataset,
            data_class=dc.value, original_name=src.name,
            preserved_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            licence=licence, notes=notes)
        manifest = asdict(rec)
        manifest.pop("path")
        self._manifest_path(dest).write_text(json.dumps(manifest, indent=2, sort_keys=True))
        return rec

    def record(self, dest) -> RawRecord:
        dest = Path(dest)
        meta = json.loads(self._manifest_path(dest).read_text())
        return RawRecord(path=str(dest), **meta)

    def verify(self, dest) -> bool:
        rec = self.record(dest)
        return Path(dest).exists() and file_sha256(dest) == rec.sha256

    def list(self, provider=None, dataset=None) -> list[RawRecord]:
        base = self.root / provider if provider else self.root
        if dataset:
            base = base / dataset
        return [self.record(m.with_name(m.name[: -len(".manifest.json")]))
                for m in sorted(base.rglob("*.manifest.json"))]
