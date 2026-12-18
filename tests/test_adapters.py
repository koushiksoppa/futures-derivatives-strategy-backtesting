"""Provider adapters: Databento regression wrapper, generic vendor CSV, Kite snapshots.

Databento tests use the vendor's public Apache-2.0 sample records (git-ignored,
``scripts/fetch_databento_samples.py``) and are skipped without them. CSV and
Kite inputs are hand-built FIXTURES (values chosen for the test).
"""

import json
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fdsb.events import CandleDataError, ContractId, LabelError, check_labels
from fdsb.events.adapters import ingest
from fdsb.events.raw import RawStore
from fdsb.events.schema import CONTRACT_COLUMNS, LABEL_COLUMNS
from fdsb.events.vendor_csv import CsvSchema, CsvSchemaError, VendorCsvAdapter
from fdsb.india.contracts import NSEContractMaster

DBN = Path(__file__).parent / "fixtures" / "databento" / "GLBX.MDP3"


def _have_databento():
    try:
        import databento  # noqa: F401
    except ImportError:
        return False
    return (DBN / "test_data.mbo.dbn.zst").exists()


dbn = pytest.mark.skipif(not _have_databento(), reason="Databento samples or client not installed")


# ===================================================================== Databento
@pytest.fixture(scope="module")
def es_contracts():
    from fdsb.tick import databento
    from fdsb.tick.databento_adapter import contracts_from_definitions
    defs, _ = databento.load(DBN / "test_data.definition.dbn.zst")
    return contracts_from_definitions(defs)


@dbn
def test_definitions_give_contract_identity(es_contracts):
    contracts, unsupported = es_contracts
    assert contracts == {"ESH1": ContractId.future("CME", "GLBX", "ES", "2021-03-19")} and unsupported == []


@dbn
@pytest.mark.parametrize("schema, granularity", [("mbo", "order_level"), ("mbp-10", "l1_tick"),
                                                 ("trades", "trade_tick")])
def test_databento_wrapper_reproduces_the_legacy_loader(tmp_path, es_contracts, schema, granularity):
    from fdsb.tick import databento
    from fdsb.tick.databento_adapter import DatabentoAdapter

    path = DBN / f"test_data.{schema}.dbn.zst"
    legacy, _ = databento.load(path)
    res = ingest(DatabentoAdapter(es_contracts[0]), path, granularity, "fixture", RawStore(tmp_path))
    ev = res.events
    check_labels(ev)
    assert set(ev["contract_key"]) == {"CME:GLBX:ES:FUT:2021-03-19"} and set(ev["native_symbol"]) == {"ESH1"}
    back = ev.drop(columns=LABEL_COLUMNS + CONTRACT_COLUMNS + ["synthetic"]).assign(instrument=ev["native_symbol"])
    back = back.drop(columns=["native_symbol"])
    pd.testing.assert_frame_equal(back, legacy.drop(columns=["synthetic"])[back.columns])   # bit-for-bit


@dbn
def test_databento_wrapper_refuses_mismatches(tmp_path, es_contracts):
    from fdsb.tick.databento_adapter import DatabentoAdapter
    with pytest.raises(LabelError, match="order_level, not trade_tick"):
        ingest(DatabentoAdapter(es_contracts[0]), DBN / "test_data.mbo.dbn.zst", "trade_tick", "fixture",
               RawStore(tmp_path))
    with pytest.raises(LabelError, match="control data"):
        ingest(DatabentoAdapter(es_contracts[0]), DBN / "test_data.status.dbn.zst", "trade_tick", "fixture",
               RawStore(tmp_path))
    with pytest.raises(LabelError, match="no contract identity"):
        ingest(DatabentoAdapter({}), DBN / "test_data.trades.dbn.zst", "trade_tick", "fixture", RawStore(tmp_path))
    with pytest.raises(LabelError, match="cannot deliver depth_snapshot"):
        ingest(DatabentoAdapter(es_contracts[0]), DBN / "test_data.trades.dbn.zst", "depth_snapshot", "fixture",
               RawStore(tmp_path))


# ===================================================================== vendor CSV
CE = "NSE:NFO:NIFTY:OPT:2026-12-29:26000:CE"
BASE = {"provider": "testvendor", "dataset": "nfo_trades", "granularity": "trade_tick",
        "timestamp": {"column": "time", "format": "%Y-%m-%d %H:%M:%S.%f", "timezone": "Asia/Kolkata"},
        "instrument": {"column": "symbol"}, "contracts": {"NIFTY26DEC26000CE": CE},
        "columns": {"trade_px": "ltp", "trade_sz": "ltq"}}


def csv(tmp_path, text, name="vendor.csv"):
    p = tmp_path / name
    p.write_text(text)
    return p


def run_csv(tmp_path, path, schema, registry=None, **kw):
    a = VendorCsvAdapter(CsvSchema.from_dict(schema), **kw)
    return ingest(a, path, schema["granularity"], "fixture", RawStore(tmp_path / "raw"), registry), a


def test_csv_trade_export_with_explicit_schema(tmp_path):
    p = csv(tmp_path, "time,symbol,ltp,ltq,extra\n"
                      "2026-12-28 09:15:00.250,NIFTY26DEC26000CE,120.5,65,x\n"
                      "2026-12-28 09:15:01.000,NIFTY26DEC26000CE,121.0,130,y\n")
    res, a = run_csv(tmp_path, p, BASE)
    ev = res.events
    check_labels(ev)
    assert list(ev["trade_px"]) == [120.5, 121.0] and list(ev["trade_sz"]) == [65.0, 130.0]
    assert ev["ts_event"].iloc[0] == pd.Timestamp("2026-12-28 09:15:00.250", tz="Asia/Kolkata").value
    assert set(ev["contract_key"]) == {CE} and (ev["aggressor"] == 0).all() and "extra" not in ev
    assert res.provenance.timestamp_source == "vendor" and a.report["accepted"] == 2


def test_csv_quotes_with_event_map_aggressor_divisor_and_epoch(tmp_path):
    schema = {**BASE, "granularity": "l1_tick",
              "timestamp": {"column": "t", "format": "epoch_ms"},
              "event_type": {"column": "kind", "map": {"Q": "QUOTE", "T": "TRADE"}},
              "aggressor": {"column": "side", "map": {"B": 1, "S": -1, "": 0}},
              "price_divisor": 100,
              "columns": {"bid_px_00": "bid", "ask_px_00": "ask", "bid_sz_00": "bq", "ask_sz_00": "aq",
                          "trade_px": "px", "trade_sz": "qty"}}
    p = csv(tmp_path, "t,symbol,kind,bid,ask,bq,aq,px,qty,side\n"
                      "1766893500000,NIFTY26DEC26000CE,Q,12000,12010,65,130,,,\n"
                      "1766893500005,NIFTY26DEC26000CE,T,,,,,12010,65,B\n")
    ev = run_csv(tmp_path, p, schema)[0].events
    assert list(ev["event_type"]) == ["QUOTE", "TRADE"] and ev["bid_px_00"].iloc[0] == 120.0
    assert ev["trade_px"].iloc[1] == 120.1 and list(ev["aggressor"]) == [0, 1]
    assert ev["ts_event"].iloc[1] == 1_766_893_500_005_000_000


def test_csv_registry_resolution_by_date(tmp_path):
    reg = NSEContractMaster.from_dumps({"2026-12-01": KITE_DUMP}).registry()
    schema = {**BASE, "contracts": None, "registry_source": "kite_instrument_token",
              "instrument": {"column": "token"}}
    p = csv(tmp_path, f"time,token,ltp,ltq\n2026-12-28 10:00:00.000,{TOKEN},120,65\n")
    ev = run_csv(tmp_path, p, schema, registry=reg)[0].events
    assert set(ev["contract_key"]) == {CE} and ev["native_symbol"].iloc[0] == f"{TOKEN}@2026-12-28"
    late = csv(tmp_path, f"time,token,ltp,ltq\n2027-01-05 10:00:00.000,{TOKEN},1,1\n", "late.csv")
    with pytest.raises(LabelError, match="no contract for this symbol / date"):
        run_csv(tmp_path, late, schema, registry=reg)                      # token expired by then


@pytest.mark.parametrize("change, err, match", [
    ({"columns": {"close": "c", "trade_px": "p", "trade_sz": "q"}}, CandleDataError, "candle"),
    ({"columns": {"trade_px": "p", "trade_sz": "q", "vwap": "v"}}, CsvSchemaError, "unknown target"),
    ({"columns": {"trade_px": "p"}}, CsvSchemaError, "needs target columns"),
    ({"registry_source": "x"}, CsvSchemaError, "exactly one"),
    ({"timestamp": {"column": "t", "format": "%H:%M"}}, CsvSchemaError, "timezone"),
    ({"provider": "kite"}, LabelError, "snapshot"),
    ({"event_type": {"value": "CANDLE"}}, CsvSchemaError, "event type"),
    ({"price_divisor": 0}, CsvSchemaError, "positive"),
])
def test_csv_schema_validation(change, err, match):
    with pytest.raises(err, match=match):
        CsvSchema.from_dict({**BASE, **change})
    with pytest.raises(CsvSchemaError, match="unknown schema keys"):
        CsvSchema.from_dict({**BASE, "guess_columns": True})


def test_csv_bad_values_raise_or_are_reported(tmp_path):
    p = csv(tmp_path, "time,symbol,ltp,ltq\n"
                      "2026-12-28 09:15:00.000,NIFTY26DEC26000CE,120,65\n"
                      "2026-12-28 09:15:01.000,NIFTY26DEC26000CE,12O,65\n"
                      "not a time,NIFTY26DEC26000CE,120,65\n"
                      "2026-12-28 09:15:03.000,UNKNOWN,120,65\n")
    with pytest.raises(LabelError, match="ltp: not a number"):
        run_csv(tmp_path, p, BASE)
    res, a = run_csv(tmp_path, p, BASE, errors="report")
    assert res.rows == 1
    assert {k: v[1] for k, v in a.report["errors"].items()} == {
        "ltp: not a number": [2], "time: unparseable timestamp": [3], "symbol: no contract for this symbol / date": [4]}
    missing = csv(tmp_path, "time,symbol,ltp\n2026-12-28 09:15:00.000,X,1\n", "m.csv")
    with pytest.raises(CsvSchemaError, match="lacks configured columns"):
        run_csv(tmp_path, missing, BASE)


def test_csv_schema_from_json(tmp_path):
    f = tmp_path / "schema.json"
    f.write_text(json.dumps(BASE))
    assert CsvSchema.from_json(f).granularity.value == "trade_tick"


# ===================================================================== Kite snapshots
TOKEN = (12345 << 8) | 2
HEADER = ("instrument_token,exchange_token,tradingsymbol,name,last_price,expiry,strike,tick_size,lot_size,"
          "instrument_type,segment,exchange\n")
KITE_DUMP = HEADER + f"{TOKEN},12345,NIFTY26DEC26000CE,NIFTY,0,2026-12-29,26000,0.05,65,CE,NFO-OPT,NFO\n"


def full_packet(token=TOKEN, exch_ts=1_766_893_501):
    body = struct.pack(">IIIIIIIIIIIIIIII", token, 12_050, 65, 12_000, 1_300, 1_000, 2_000,
                       11_900, 12_100, 11_800, 11_950, exch_ts - 1, 500_000, 510_000, 490_000, exch_ts)
    for q, p, o in [(130, 12_045 - 5 * k, 3) for k in range(5)] + [(65, 12_055 + 5 * k, 2) for k in range(4)] + [(0, 0, 0)]:
        body += struct.pack(">IIHxx", q, p, o)
    return body


def message(*packets):
    return struct.pack(">H", len(packets)) + b"".join(struct.pack(">H", len(p)) + p for p in packets)


def capture(tmp_path, frames, name="kite_capture.jsonl"):
    from fdsb.brokers.kite.snapshot_adapter import encode_capture_line
    t0 = pd.Timestamp("2026-12-28 09:15:02", tz="Asia/Kolkata").value
    p = tmp_path / name
    p.write_text("\n".join(encode_capture_line(t0 + i * 1_000_000, seq, f) for i, (seq, f) in enumerate(frames)) + "\n")
    return p


def run_kite(tmp_path, path, granularity="depth_snapshot", **kw):
    from fdsb.brokers.kite.snapshot_adapter import KiteSnapshotAdapter
    reg = NSEContractMaster.from_dumps({"2026-12-01": KITE_DUMP}).registry()
    a = KiteSnapshotAdapter(**kw)
    return ingest(a, path, granularity, "fixture", RawStore(tmp_path / "raw"), reg), a


def test_kite_snapshots_are_depth_snapshot_events(tmp_path):
    ltp = struct.pack(">II", TOKEN, 12_050)
    p = capture(tmp_path, [(1, message(full_packet())), (2, b"\x00"), (3, message(ltp, full_packet(exch_ts=1_766_893_502)))])
    res, a = run_kite(tmp_path, p)
    ev = res.events
    check_labels(ev)
    assert len(ev) == 2 and set(ev["granularity"]) == {"depth_snapshot"} and set(ev["provider"]) == {"kite"}
    r = ev.iloc[0]
    assert r["contract_key"] == CE and r["bid_px_00"] == 120.45 and r["ask_px_00"] == 120.55
    assert (r["bid_sz_00"], r["bid_ct_00"], r["ask_ct_03"]) == (130, 3, 2) and np.isnan(r["ask_px_04"])
    assert r["ts_event"] == 1_766_893_501 * 10**9 and r["ts_recv"] > r["ts_event"]
    assert (r["last_price"], r["oi"], r["capture_seq"]) == (120.5, 500_000, 1)
    assert a.report["heartbeats"] == 1 and a.report["packets_by_mode"] == {"full": 2, "ltp": 1}
    assert res.provenance.timestamp_resolution_ns == 10**9


def test_kite_can_never_be_labelled_as_ticks(tmp_path):
    p = capture(tmp_path, [(1, message(full_packet()))])
    for g in ("l1_tick", "trade_tick", "order_level"):
        with pytest.raises(LabelError):
            run_kite(tmp_path, p, granularity=g)


def test_kite_malformed_frames_raise_or_are_reported(tmp_path):
    good = message(full_packet())
    p = capture(tmp_path, [(1, good), (2, good + b"\x00\x01"), (2, good), (4, message(full_packet()[:100]))])
    with pytest.raises(LabelError, match="trailing bytes"):
        run_kite(tmp_path, p)
    res, a = run_kite(tmp_path, p, errors="report")
    assert res.rows == 1
    assert {k.split(":")[0] for k in a.report["errors"]} == {
        "malformed frame", "capture seq not strictly increasing"}
    other = capture(tmp_path, [(1, message(full_packet(token=(999 << 8) | 2)))], "other.jsonl")
    with pytest.raises(LabelError, match="not in the instrument master"):
        run_kite(tmp_path, other)
    (tmp_path / "junk.jsonl").write_text("not json\n")
    with pytest.raises(LabelError, match="undecodable"):
        run_kite(tmp_path, tmp_path / "junk.jsonl")
