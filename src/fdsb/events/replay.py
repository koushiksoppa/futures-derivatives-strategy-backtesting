"""Chronological replay of many event sources (contracts, streams, files) at once.

``replay(sources)`` merges any number of sources - each an iterable of
DataFrame chunks that is already in time order (one contract's events, one
NSE stream file, one Databento file) - into one chronological stream of
chunks, without loading every source into memory:

* Watermark merge: chunks are pulled per source; rows up to the smallest
  "last timestamp seen" among the sources that are still open are emitted,
  the rest wait for the next chunk. Memory is bounded by one chunk per
  source plus the rows waiting behind the watermark.
* Deterministic order: (clock, source priority, source id, position in
  source). Sources with equal timestamps never interleave arbitrarily; e.g.
  NSE order messages (priority 0) come before the trades they cause
  (priority 1) at the same jiffy.
* Integrity checks while replaying: each source must be non-decreasing in
  ``clock`` (``ReplayOrderError`` names the source and row), timestamps must
  be positive, and - if ``sequence_col`` is given - per-contract sequence
  numbers must increase. ``on_error="report"`` collects the problems in
  ``ReplayReport`` instead of raising; the stream then continues, an
  out-of-order row is merged at its own timestamp, and if it arrives after
  the merge has already passed that time it is emitted late - so a
  replay with ``ReplayReport.clean == False`` is not guaranteed to be
  globally chronological. Research runs should use the default ``"raise"``.

Every emitted row gets ``source_id`` (the key of its source) and
``replay_seq`` (global position), so downstream consumers keep provenance.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


class ReplayOrderError(ValueError):
    """A source is not in chronological order or has invalid timestamps."""


@dataclass
class Source:
    chunks: Iterable[pd.DataFrame]
    priority: int = 0                 # tie-break at equal timestamps (lower first)


@dataclass
class ReplayReport:
    rows: int = 0
    chunks: int = 0
    out_of_order: dict = field(default_factory=dict)        # source -> count
    bad_timestamps: dict = field(default_factory=dict)
    sequence_regressions: dict = field(default_factory=dict)
    per_source_rows: dict = field(default_factory=dict)

    @property
    def clean(self) -> bool:
        return not (self.out_of_order or self.bad_timestamps or self.sequence_regressions)


def frame_source(df: pd.DataFrame, chunk_rows=250_000, priority=0) -> Source:
    """An in-memory frame as a chunked source (kept in its row order)."""
    return Source((df.iloc[i:i + chunk_rows] for i in range(0, max(len(df), 1), chunk_rows) if len(df)), priority)


def contract_sources(df: pd.DataFrame, key="contract_key", chunk_rows=250_000, priority=0) -> dict:
    """One source per contract of a labelled frame (each keeps its own order)."""
    return {k: frame_source(g, chunk_rows, priority) for k, g in df.groupby(key, sort=True)}


def store_sources(store, data_class, exchange=None, dataset=None, start=None, end=None, underlying=None,
                  contracts=None, clock="ts_event", priority=0) -> dict:
    """Sources over an ``EventStore``: one per (file, contract), files opened lazily."""
    keys = None if contracts is None else {c.key if hasattr(c, "key") else str(c) for c in contracts}
    out = {}
    for f in store.files(data_class, exchange, dataset, start, end, underlying):
        import pyarrow.parquet as pq
        names = pq.read_table(f, columns=["contract_key"]).column(0).unique().to_pylist()
        for k in sorted(names):
            if keys is not None and k not in keys:
                continue

            def chunks(f=f, k=k):
                df = pd.read_parquet(f, filters=[("contract_key", "==", k)])
                yield df.sort_values([clock] + (["sequence"] if "sequence" in df else []), kind="stable")
            out[f"{f.parent.parent.name}/{f.parent.name}/{k}"] = Source(chunks(), priority)
    return out


def replay(sources: Mapping[str, Source | Iterable[pd.DataFrame]], clock="ts_event", sequence_col=None,
           contract_col="contract_key", on_error="raise", report: ReplayReport | None = None) -> Iterator[pd.DataFrame]:
    """Yield chronologically merged chunks from ``sources`` (see module docstring)."""
    if on_error not in ("raise", "report"):
        raise ValueError("on_error must be 'raise' or 'report'")
    rep = report if report is not None else ReplayReport()
    srcs = {k: (s if isinstance(s, Source) else Source(s)) for k, s in sources.items()}
    order = {k: i for i, k in enumerate(sorted(srcs))}
    iters = {k: iter(s.chunks) for k, s in srcs.items()}
    last_ts = {k: None for k in srcs}            # last timestamp pulled per open source
    pos = {k: 0 for k in srcs}
    last_seq: dict = {}
    pending: list[pd.DataFrame] = []
    open_ = set(srcs)
    global_seq = 0

    def problem(kind: dict, src, n, msg):
        kind[src] = kind.get(src, 0) + int(n)
        if on_error == "raise":
            raise ReplayOrderError(msg)

    def pull(k) -> bool:
        while True:
            try:
                df = next(iters[k])
            except StopIteration:
                open_.discard(k)
                return False
            if len(df):
                break
        rep.chunks += 1
        ts = df[clock].to_numpy(np.int64)
        bad = ts <= 0
        if bad.any():
            problem(rep.bad_timestamps, k, bad.sum(), f"{k}: {int(bad.sum())} non-positive timestamps")
        prev = last_ts[k]
        inv = int((np.diff(ts) < 0).sum()) + int(prev is not None and ts[0] < prev)
        if inv:
            i = int(np.argmax(np.diff(ts) < 0)) + 1 if (np.diff(ts) < 0).any() else 0
            problem(rep.out_of_order, k, inv, f"{k}: timestamps go backwards at source row {pos[k] + i}")
        if sequence_col and sequence_col in df:
            for c, g in df.groupby(contract_col, sort=False):
                s = g[sequence_col].to_numpy(np.int64)
                p = last_seq.get((k, c))
                reg = int((np.diff(s) <= 0).sum()) + int(p is not None and s[0] <= p)
                if reg:
                    problem(rep.sequence_regressions, (k, c), reg, f"{k}/{c}: sequence does not increase")
                last_seq[(k, c)] = int(s[-1])
        chunk = df.assign(source_id=k, _prio=srcs[k].priority, _src=order[k],
                          _pos=np.arange(pos[k], pos[k] + len(df), dtype=np.int64))
        pos[k] += len(df)
        rep.per_source_rows[k] = rep.per_source_rows.get(k, 0) + len(df)
        last_ts[k] = int(ts.max()) if prev is None else max(prev, int(ts.max()))
        pending.append(chunk)
        return True

    for k in list(srcs):
        pull(k)
    while pending:
        # pull until every open source has data beyond what can be emitted safely
        watermark = min((last_ts[k] for k in open_), default=None)
        buf = pd.concat(pending, ignore_index=True)
        buf = buf.sort_values([clock, "_prio", "_src", "_pos"], kind="stable")
        if watermark is None:
            ready, rest = buf, buf.iloc[0:0]
        else:
            # rows strictly before the watermark are final; rows at it may still get ties from other sources
            cut = buf[clock].to_numpy(np.int64) < watermark
            ready, rest = buf[cut], buf[~cut]
        if len(ready):
            out = ready.drop(columns=["_prio", "_src", "_pos"]).reset_index(drop=True)
            out["replay_seq"] = np.arange(global_seq, global_seq + len(out), dtype=np.int64)
            global_seq += len(out)
            rep.rows += len(out)
            yield out
        pending = [rest] if len(rest) else []
        if not open_:
            if pending and len(ready) == 0:
                out = rest.drop(columns=["_prio", "_src", "_pos"]).reset_index(drop=True)
                out["replay_seq"] = np.arange(global_seq, global_seq + len(out), dtype=np.int64)
                global_seq += len(out)
                rep.rows += len(out)
                yield out
                pending = []
            continue
        # advance the source(s) holding the watermark back
        lagging = [k for k in open_ if last_ts[k] == watermark]
        for k in lagging:
            pull(k)
        if not pending and open_:
            for k in list(open_):
                pull(k)
