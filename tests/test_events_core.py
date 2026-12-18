"""Market-independent event core: labels, contract identity, provenance, raw store,
adapters and calendars.

Every input here is a hand-built FIXTURE (values chosen for the test, not market
data); nothing is downloaded and no candle data is turned into events.
"""

import os
import stat
from datetime import date
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from fdsb.events import (
    CandleDataError, ContractId, ContractKind, ContractRegistry, DataClass, Granularity, LabelError,
    OptionType, Provenance, SourceFile, annotate, check_labels, data_class_of, is_exchange_tick,
    split_by_contract,
)
from fdsb.events.adapters import ProviderAdapter, ingest
from fdsb.events.calendar import CMEGlobexCalendar, get_calendar, register_calendar
from fdsb.events.classification import derived_class, legacy_synthetic_flag
from fdsb.events.raw import RawConflictError, RawStore, file_sha256
from fdsb.tick import sessions as cme_sessions
from fdsb.tick import validate_events

NIFTY_CE = ContractId.option("NSE", "NFO", "NIFTY", "2026-12-29", 26000, "CE")
NIFTY_PE = ContractId.option("NSE", "NFO", "NIFTY", "2026-12-29", "26000", "P")
NIFTY_FUT = ContractId.future("NSE", "NFO", "NIFTY", "2026-12-29")
SHA = "0" * 64


def fixture_prov(granularity=Granularity.L1_TICK, provider="testvendor", **kw):
    return Provenance(provider=provider, dataset="unit", data_class=DataClass.FIXTURE,
                      granularity=granularity, adapter="tests", **kw)


def quotes(symbols, n=3, t0=pd.Timestamp("2026-12-29 09:15", tz="Asia/Kolkata").value):
    rows = []
    for i in range(n):
        for j, s in enumerate(symbols):
            px = 100.0 + j * 10 + i * 0.05
            rows.append({"ts_event": t0 + i * 1_000_000 + j, "ts_recv": t0 + i * 1_000_000 + j,
                         "sequence": i, "instrument": s, "event_type": "QUOTE",
                         "bid_px_00": px, "bid_sz_00": 75.0, "ask_px_00": px + 0.05, "ask_sz_00": 150.0,
                         "trade_px": np.nan, "trade_sz": np.nan, "aggressor": 0})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ labels
def test_label_vocabulary_has_no_candles():
    assert {d.value for d in DataClass} == {"actual", "synthetic", "fixture", "reconstructed"}
    assert {g.value for g in Granularity} == {"order_level", "trade_tick", "l1_tick", "depth_snapshot"}
    with pytest.raises(ValueError):
        Granularity("candle")
    assert is_exchange_tick("order_level") and not is_exchange_tick("depth_snapshot")


def test_legacy_flag_and_derivation():
    assert [legacy_synthetic_flag(d) for d in DataClass] == [False, True, True, False]
    assert derived_class("actual") is DataClass.RECONSTRUCTED
    assert derived_class("fixture") is DataClass.FIXTURE           # rebuilt from a fixture stays a fixture
    assert derived_class("synthetic") is DataClass.SYNTHETIC


def test_kite_can_only_be_depth_snapshot():
    for g in ("order_level", "trade_tick", "l1_tick"):
        with pytest.raises(LabelError, match="snapshot"):
            fixture_prov(g, provider="kite")
    assert fixture_prov("depth_snapshot", provider="Kite").granularity is Granularity.DEPTH_SNAPSHOT


# ------------------------------------------------------------------ provenance
def test_provenance_rules_and_round_trip():
    with pytest.raises(LabelError, match="raw source"):
        Provenance("nse", "tbt", "actual", "order_level", "x")
    with pytest.raises(LabelError, match="derived"):
        Provenance("fdsb", "book", "reconstructed", "l1_tick", "x")
    with pytest.raises(LabelError, match="generated"):
        Provenance("fdsb", "sim", "synthetic", "l1_tick", "x")
    p = Provenance("NSE", "hist_order_trade", "actual", "order_level", "a.B", timestamp_resolution_ns=15_259,
                   source_files=[SourceFile("nse/x/f.dat", SHA, 10)])
    assert p.provider == "nse" and p.source_label == "actual:nse:hist_order_trade"
    assert Provenance.from_dict(p.to_dict()) == p
    h = p.header()
    assert "actual" in h and "order_level" in h and SHA[:12] in h


# ------------------------------------------------------------------ contract identity
def test_option_identity_and_keys():
    assert NIFTY_CE.key == "NSE:NFO:NIFTY:OPT:2026-12-29:26000:CE"
    assert NIFTY_PE.option_type is OptionType.PUT and NIFTY_PE.key.endswith(":26000:PE")
    assert ContractId.option("NSE", "NFO", "NIFTY", "2026-12-29", 26000.0, "CALL") == NIFTY_CE
    half = ContractId.option("NSE", "NFO", "USDINR", "2026-12-29", "82.25", "C")
    assert half.key.endswith(":82.25:CE") and half.strike == Decimal("82.25")
    assert NIFTY_FUT.key == "NSE:NFO:NIFTY:FUT:2026-12-29"
    for c in (NIFTY_CE, NIFTY_PE, NIFTY_FUT, ContractId.index("NSE", "NIFTY"),
              ContractId.future("CME", "GLBX", "ES", date(2027, 3, 19))):
        assert ContractId.from_key(c.key) == c


@pytest.mark.parametrize("bad", [
    lambda: ContractId("NSE", "NFO", "NIFTY", "OPT", "2026-12-29", None, "CE"),      # no strike
    lambda: ContractId("NSE", "NFO", "NIFTY", "OPT", "2026-12-29", -5, "CE"),        # negative strike
    lambda: ContractId("NSE", "NFO", "NIFTY", "FUT", "2026-12-29", 26000),           # future with strike
    lambda: ContractId("NSE", "NFO", "NIFTY", "FUT"),                                # future, no expiry
    lambda: ContractId("NSE", "IDX", "NIFTY", "IDX", "2026-12-29"),                  # index with expiry
    lambda: ContractId("NSE", "NFO", "NI:FTY", "FUT", "2026-12-29"),                 # separator in name
    lambda: ContractId.option("NSE", "NFO", "NIFTY", "2026-12-29", 100, "XX"),       # unknown type
])
def test_invalid_contracts_rejected(bad):
    with pytest.raises(ValueError):
        bad()


def test_registry_handles_token_reuse_by_date():
    reg = ContractRegistry()
    old = ContractId.option("NSE", "NFO", "NIFTY", "2026-12-01", 25000, "CE")
    reg.register("nse_token", 43210, old, "2026-11-01", "2026-12-01")
    reg.register("nse_token", "43210", NIFTY_CE, "2026-12-02")                   # token reused after expiry
    assert reg.resolve("nse_token", 43210, "2026-11-15") == old
    assert reg.resolve("nse_token", 43210, "2026-12-15") == NIFTY_CE
    with pytest.raises(KeyError):
        reg.resolve("nse_token", 43210, "2026-10-01")
    with pytest.raises(ValueError, match="already maps"):
        reg.register("nse_token", 43210, NIFTY_PE, "2026-12-10")
    reg.register("nse_token", 43210, NIFTY_CE, "2026-12-02")                     # same mapping again is fine
    assert reg.contracts() == sorted([old, NIFTY_CE], key=lambda c: c.key)


# ------------------------------------------------------------------ labelled frames
def test_annotate_multi_contract_chain():
    ev = quotes(["FUT1", "CE1", "PE1"])
    out = annotate(ev, fixture_prov(), {"FUT1": NIFTY_FUT, "CE1": NIFTY_CE, "PE1": NIFTY_PE})
    check_labels(out)
    assert (out["instrument"] == out["contract_key"]).all()
    assert list(out["native_symbol"].unique()) == ["FUT1", "CE1", "PE1"]
    ce = out[out["native_symbol"] == "CE1"].iloc[0]
    assert (ce["contract_kind"], ce["expiry"], ce["strike"], ce["option_type"]) == ("OPT", "2026-12-29", 26000.0, "CE")
    fut = out[out["native_symbol"] == "FUT1"].iloc[0]
    assert np.isnan(fut["strike"]) and pd.isna(fut["option_type"])
    assert out["synthetic"].all() and data_class_of(out) is DataClass.FIXTURE
    parts = split_by_contract(out)
    assert set(parts) == {NIFTY_FUT.key, NIFTY_CE.key, NIFTY_PE.key}
    assert all(p["ts_event"].is_monotonic_increasing for p in parts.values())
    clean, rep = validate_events(out, gap_threshold_s=60)        # existing validation reads labelled frames
    assert rep.rows_out == len(out)


def test_annotate_refuses_bad_input():
    ev = quotes(["A", "B"])
    with pytest.raises(LabelError, match="no contract identity"):
        annotate(ev, fixture_prov(), {"A": NIFTY_CE})
    with pytest.raises(LabelError, match="mapping per instrument"):
        annotate(ev, fixture_prov(), NIFTY_CE)
    with pytest.raises(LabelError, match="contradicts"):
        annotate(ev.assign(synthetic=False), fixture_prov(), {"A": NIFTY_CE, "B": NIFTY_PE})
    candles = pd.DataFrame({"ts_event": [1], "instrument": ["A"], "open": [1.0], "high": [1.0],
                            "low": [1.0], "close": [1.0], "volume": [10]})
    with pytest.raises(CandleDataError):
        annotate(candles, fixture_prov(), NIFTY_CE)


def test_check_labels_detects_tampering_and_mixing():
    out = annotate(quotes(["CE1", "PE1"]), fixture_prov(), {"CE1": NIFTY_CE, "PE1": NIFTY_PE})
    bad = out.copy()
    bad.loc[bad["native_symbol"] == "CE1", "expiry"] = "2027-01-26"
    with pytest.raises(LabelError, match="expiry"):
        check_labels(bad)
    mixed = out.copy()
    mixed.loc[0, "data_class"] = "actual"
    with pytest.raises(LabelError, match="exactly one data_class"):
        check_labels(mixed)
    kite = out.assign(provider="kite")                    # l1_tick rows claiming to be Kite
    with pytest.raises(LabelError, match="snapshot"):
        check_labels(kite)


def test_labelled_frame_runs_unchanged_in_tick_engine():
    """Labels are extra columns only: the existing engine gives identical results."""
    from fdsb.microstructure.ticks import generate_ticks
    from fdsb.tick import TickBacktester, synthetic_events
    from fdsb.tick.strategies import ImbalanceStrategy

    ev = validate_events(synthetic_events(generate_ticks(n_days=1, session_hours=0.1, seed=5), seed=5),
                         gap_threshold_s=60)[0].reset_index(drop=True)
    prov = Provenance("fdsb", "generate_ticks", "synthetic", "l1_tick", "fdsb.tick.io.synthetic_events",
                      timestamp_source="generated")
    labelled = annotate(ev, prov, ContractId.future("CME", "GLBX", "ES", "2026-03-20"))
    a = TickBacktester(ev, ImbalanceStrategy(), "ES=F").run()
    b = TickBacktester(labelled, ImbalanceStrategy(), "ES=F").run()
    assert a.stats == b.stats and a.fills.equals(b.fills) and len(a.fills) > 0


def test_data_class_of_legacy_frames():
    assert data_class_of(pd.DataFrame({"synthetic": [True, True]})) is DataClass.SYNTHETIC
    assert data_class_of(pd.DataFrame({"synthetic": [False]})) is DataClass.ACTUAL
    with pytest.raises(LabelError):
        data_class_of(pd.DataFrame({"synthetic": [True, False]}))


# ------------------------------------------------------------------ raw store
def test_raw_store_preserves_bytes_immutably(tmp_path):
    src = tmp_path / "in" / "orders_20261229.dat"
    src.parent.mkdir()
    payload = bytes(range(256)) * 10
    src.write_bytes(payload)
    store = RawStore(tmp_path / "raw")
    rec = store.preserve(src, "nse", "hist_order_trade", "fixture", licence="test")
    dest = tmp_path / "raw" / "nse" / "hist_order_trade" / "orders_20261229.dat"
    assert dest.read_bytes() == payload and rec.sha256 == file_sha256(src)
    assert rec.relative_path == "nse/hist_order_trade/orders_20261229.dat"
    assert not os.stat(dest).st_mode & stat.S_IWRITE                  # read-only
    assert store.verify(dest) and store.list("nse")[0].sha256 == rec.sha256
    assert store.preserve(src, "nse", "hist_order_trade", "fixture").sha256 == rec.sha256   # idempotent

    src.write_bytes(payload + b"x")                                  # re-delivery with the same name
    with pytest.raises(RawConflictError):
        store.preserve(src, "nse", "hist_order_trade", "fixture")
    os.chmod(dest, stat.S_IWRITE | stat.S_IREAD)
    dest.write_bytes(b"tampered")
    assert not store.verify(dest)


def test_raw_store_refuses_generated_data_and_bad_paths(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("a\n")
    store = RawStore(tmp_path / "raw")
    for dc in ("synthetic", "reconstructed"):
        with pytest.raises(ValueError):
            store.preserve(f, "fdsb", "sim", dc)
    with pytest.raises(ValueError):
        store.preserve(f, "../evil", "x", "fixture")


# ------------------------------------------------------------------ adapters
class TokenCsvAdapter(ProviderAdapter):
    """Minimal fixture adapter: CSV rows keyed by an exchange token."""
    provider, dataset = "testvendor", "l1"
    granularities = frozenset({Granularity.L1_TICK, Granularity.TRADE_TICK})
    timestamp_resolution_ns = 1_000

    def read_raw(self, path):
        yield from pd.read_csv(path, chunksize=4)

    def normalize(self, chunk, registry):
        day = pd.to_datetime(chunk["ts_event"].iloc[0], utc=True).tz_convert("Asia/Kolkata").date()
        ev = chunk.rename(columns={"token": "instrument"}).assign(instrument=lambda d: d["instrument"].astype(str))
        contracts = {t: registry.resolve("tok", t, day) for t in ev["instrument"].unique()}
        return ev, contracts


class CandleAdapter(TokenCsvAdapter):
    def normalize(self, chunk, registry):
        ev, contracts = super().normalize(chunk, registry)
        return ev.assign(open=1.0, high=1.0, low=1.0, close=1.0), contracts


def _token_csv(tmp_path):
    ev = quotes(["101", "102"], n=4).rename(columns={"instrument": "token"})
    path = tmp_path / "vendor_l1.csv"
    ev.to_csv(path, index=False)
    reg = ContractRegistry()
    reg.register("tok", 101, NIFTY_CE, "2026-12-01")
    reg.register("tok", 102, NIFTY_PE, "2026-12-01")
    return path, reg


def test_ingest_preserves_raw_and_labels_every_chunk(tmp_path):
    path, reg = _token_csv(tmp_path)
    store = RawStore(tmp_path / "raw")
    res = ingest(TokenCsvAdapter(), path, "l1_tick", "fixture", store, reg)
    assert res.rows == 8 and res.chunks == 2 and res.contracts == sorted([NIFTY_CE.key, NIFTY_PE.key])
    check_labels(res.events)
    assert res.provenance.source_files[0].sha256 == file_sha256(path)
    assert store.verify(res.raw_path)

    seen = []
    res2 = ingest(TokenCsvAdapter(), path, "l1_tick", "fixture", store, reg, sink=seen.append)
    assert res2.events is None and sum(map(len, seen)) == 8


def test_ingest_rejects_undeclared_granularity_candles_and_generated_classes(tmp_path):
    path, reg = _token_csv(tmp_path)
    store = RawStore(tmp_path / "raw")
    with pytest.raises(LabelError, match="cannot deliver"):
        ingest(TokenCsvAdapter(), path, "order_level", "fixture", store, reg)
    with pytest.raises(CandleDataError):
        ingest(CandleAdapter(), path, "l1_tick", "fixture", store, reg)
    with pytest.raises(LabelError, match="only delivered files"):
        ingest(TokenCsvAdapter(), path, "l1_tick", "synthetic", store, reg)


# ------------------------------------------------------------------ calendars
def test_cme_calendar_is_the_existing_session_logic():
    ts = pd.to_datetime(["2026-03-01 23:30", "2026-03-02 14:00", "2026-03-02 21:30", "2026-03-02 23:30"],
                        utc=True).as_unit("ns").asi8
    cal = get_calendar("cme")
    assert isinstance(cal, CMEGlobexCalendar)
    assert np.array_equal(cal.trade_date(ts), cme_sessions.trade_date(ts))
    assert np.array_equal(cal.session_phase(ts), cme_sessions.session_phase(ts))
    assert str(cal.trade_date(ts)[-1]) == "2026-03-03"                 # 17:30 CT -> next trade date


def test_calendar_registry():
    with pytest.raises(KeyError, match="LSE"):
        get_calendar("LSE")
    assert get_calendar("NSE").exchange == "NSE"                         # default from the India module
    with pytest.raises(ValueError):
        register_calendar(CMEGlobexCalendar())
    with pytest.raises(TypeError):
        register_calendar(object())
