"""Chronological multi-source replay. All inputs are hand-built / seeded SYNTHETIC fixtures."""

import numpy as np
import pandas as pd
import pytest

from fdsb.events import ContractId, Provenance, annotate
from fdsb.events.replay import (
    ReplayOrderError, ReplayReport, Source, contract_sources, frame_source, replay, store_sources,
)
from fdsb.events.store import EventStore


def frame(ts, name, **extra):
    return pd.DataFrame({"ts_event": np.asarray(ts, dtype=np.int64), "name": name,
                         "pos_in_src": np.arange(len(ts)), **extra})


def collect(it):
    return pd.concat(list(it), ignore_index=True)


def test_merge_is_chronological_with_deterministic_ties():
    a = frame([1, 3, 3, 7, 9], "a")
    b = frame([2, 3, 8], "b")
    c = frame([3, 3, 10], "c")
    out = collect(replay({"a": frame_source(a, 2), "b": frame_source(b, 1, priority=1),
                          "c": frame_source(c, 2, priority=0)}))
    assert out["ts_event"].is_monotonic_increasing and len(out) == 11
    at3 = out[out["ts_event"] == 3]
    # priority 0 sources (a, c) before priority 1 (b); then source key; then position
    assert list(zip(at3["source_id"], at3["pos_in_src"])) == [("a", 1), ("a", 2), ("c", 0), ("c", 1), ("b", 1)]
    assert list(out["replay_seq"]) == list(range(11))


@pytest.mark.parametrize("chunk", [1, 3, 50])
def test_result_does_not_depend_on_chunking(chunk):
    rng = np.random.default_rng(7)
    srcs = {f"s{i}": frame(np.sort(rng.integers(1, 200, 60)), f"s{i}") for i in range(5)}
    out = collect(replay({k: frame_source(v, chunk) for k, v in srcs.items()}))
    ref = pd.concat([v.assign(source_id=k) for k, v in srcs.items()]).sort_values(
        ["ts_event", "source_id", "pos_in_src"], kind="stable").reset_index(drop=True)
    pd.testing.assert_frame_equal(out.drop(columns=["replay_seq"]), ref[out.columns.drop("replay_seq")])


def test_replay_is_lazy():
    pulled = []

    def chunks(name, n):
        for i in range(n):
            pulled.append((name, i))
            yield frame([10 * i + 1, 10 * i + 2], name)

    it = replay({"x": Source(chunks("x", 100)), "y": Source(chunks("y", 100))})
    first = next(it)
    assert len(first) >= 1 and len(pulled) < 10                      # far from loading 200 chunks


def test_integrity_errors_raise_or_are_reported():
    bad = frame([1, 5, 4, 6], "bad")
    with pytest.raises(ReplayOrderError, match="bad: timestamps go backwards at source row 2"):
        collect(replay({"bad": frame_source(bad)}))
    rep = ReplayReport()
    out = collect(replay({"bad": frame_source(bad)}, on_error="report", report=rep))
    assert len(out) == 4 and rep.out_of_order == {"bad": 1} and not rep.clean
    with pytest.raises(ReplayOrderError, match="non-positive"):
        collect(replay({"z": frame_source(frame([0, 1], "z"))}))
    # backwards across chunk boundaries is caught too
    with pytest.raises(ReplayOrderError):
        collect(replay({"b": frame_source(frame([5, 6, 2, 3], "b"), 2)}))


def test_sequence_regressions_per_contract():
    df = frame([1, 2, 3, 4], "s", contract_key=["A", "B", "A", "B"], sequence=[1, 1, 2, 1])
    with pytest.raises(ReplayOrderError, match="s/B: sequence does not increase"):
        collect(replay({"s": frame_source(df)}, sequence_col="sequence"))
    rep = ReplayReport()
    collect(replay({"s": frame_source(df)}, sequence_col="sequence", on_error="report", report=rep))
    assert rep.sequence_regressions == {("s", "B"): 1}


def test_empty_sources_and_chunks():
    empty = Source([pd.DataFrame({"ts_event": pd.Series([], dtype=np.int64)}), frame([2], "e")])
    out = collect(replay({"e": empty, "n": Source([]), "a": frame_source(frame([1, 3], "a"))}))
    assert list(out["ts_event"]) == [1, 2, 3]


def test_option_chain_replay_from_the_store(tmp_path):
    prov = Provenance("testvendor", "unit", "fixture", "trade_tick", "tests")
    ist = lambda s: pd.Timestamp(s, tz="Asia/Kolkata").value                    # noqa: E731
    rows = []
    OFFSET = {"N_CE": 311, "N_PE": 17, "BN_F": 503}                  # fixed interleaving
    for i in range(6):
        for sym, und in (("N_CE", "NIFTY"), ("N_PE", "NIFTY"), ("BN_F", "BANKNIFTY")):
            rows.append({"ts_event": ist("2026-12-28 09:15") + i * 10**9 + OFFSET[sym], "ts_recv": 0,
                         "sequence": i, "instrument": sym, "event_type": "TRADE", "trade_px": 1.0 + i,
                         "trade_sz": 1.0, "aggressor": 0})
    ev = pd.DataFrame(rows)
    ev["ts_recv"] = ev["ts_event"]
    contracts = {"N_CE": ContractId.option("NSE", "NFO", "NIFTY", "2026-12-29", 26000, "CE"),
                 "N_PE": ContractId.option("NSE", "NFO", "NIFTY", "2026-12-29", 26000, "PE"),
                 "BN_F": ContractId.future("NSE", "NFO", "BANKNIFTY", "2026-12-29")}
    store = EventStore(tmp_path)
    store.write(annotate(ev, prov, contracts), prov)
    srcs = store_sources(store, "fixture", "NSE", "unit")
    assert len(srcs) == 3                                              # one per contract across two files
    out = collect(replay(srcs, sequence_col="sequence"))
    assert len(out) == 18 and out["ts_event"].is_monotonic_increasing
    assert set(out["contract_key"]) == {c.key for c in contracts.values()}
    only = collect(replay(store_sources(store, "fixture", "NSE", "unit", contracts=[contracts["N_PE"]])))
    assert set(only["contract_key"]) == {contracts["N_PE"].key}
    by_contract = contract_sources(annotate(ev, prov, contracts))
    assert set(by_contract) == {c.key for c in contracts.values()}
