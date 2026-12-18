"""NSE historical F&O order / trade adapter.

Two kinds of evidence:

* GENUINE records - NSE's official ``Sample_FOsegment.zip`` (300,000 order and
  300,000 trade records, full version), fetched with
  ``python scripts/fetch_nse_samples.py`` into the git-ignored
  ``tests/fixtures/nse/``. These tests are skipped when the sample is absent.
  The jiffy test uses the worked example printed in the specification (s4).
* SYNTHETIC fixtures - records encoded here to exercise every documented
  layout (including the trim and derived historical ones, for which no genuine
  sample exists) and every validation rule. They supplement, not replace, the
  genuine-sample tests.
"""

import gzip
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fdsb.events import LabelError, UnderlyingAliases, check_labels
from fdsb.events.adapters import ingest
from fdsb.events.quality import quality_report
from fdsb.events.raw import RawStore, file_sha256
from fdsb.events.store import EventStore
from fdsb.india.calendar import NSECalendar
from fdsb.india.nse_hist import (
    LAYOUTS, NSEFaoHistAdapter, NSEFormatError, find_layout, ingest_nse_file, jiffies_to_ns,
    parse_file_name, read_trigger,
)

SAMPLE = Path(__file__).parent / "fixtures" / "nse" / "FAO"
ORDERS = SAMPLE / "FAO_Orders_DDMMYYYY_XX.txt"
TRADES = SAMPLE / "FAO_Trades_DDMMYYYY_XX.txt"
genuine = pytest.mark.skipif(not ORDERS.exists(), reason="NSE sample not fetched (scripts/fetch_nse_samples.py)")
SAMPLE_DATE = "2024-04-10"


# ===================================================================== specification facts
def test_jiffy_conversion_reproduces_the_specification_example():
    # s4: 91200611817221 jiffies -> epoch 1707123898089920 us -> 05-02-2024 09:04:58.090 GMT / 14:34:58.090 IST
    ns = int(jiffies_to_ns([91_200_611_817_221])[0])
    assert abs(ns // 1000 - 1_707_123_898_089_920) <= 1
    t = pd.Timestamp(ns, tz="UTC")
    assert t.strftime("%d-%m-%Y %H:%M:%S") == "05-02-2024 09:04:58"
    assert t.tz_convert("Asia/Kolkata").strftime("%H:%M:%S.%f")[:12] == "14:34:58.089"
    assert jiffies_to_ns([65536])[0] - jiffies_to_ns([0])[0] == 1_000_000_000       # exact second


def test_layouts_match_the_specification_field_lists():
    """Field order and widths transcribed independently from v1.19 s2.1.3 / 2.1.4 / 3.1.3 / 3.1.4."""
    spec = {
        "fao_orders_full_112": [2, 4, 16, 14, 1, 1, 10, 6, 9, 8, 2, 8, 8, 8, 8, 1, 1, 1, 1, 1, 1, 1],
        "fao_trades_full_124": [2, 4, 17, 14, 10, 6, 9, 8, 2, 8, 8, 16, 1, 1, 16, 1, 1],
        "fao_orders_trim_91": [2, 4, 16, 14, 1, 1, 10, 6, 9, 8, 2, 8, 8, 1, 1],
        "fao_trades_trim_103": [2, 4, 14, 10, 6, 9, 8, 2, 8, 8, 16, 16],
    }
    by_key = {lay.key: lay for lay in LAYOUTS}
    for key, widths in spec.items():
        assert [f.width for f in by_key[key].fields] == widths, key
        assert by_key[key].basis == "documented"
    assert by_key["fao_orders_full_111"].basis == by_key["fao_trades_full_123"].basis == "derived"
    with pytest.raises(NSEFormatError, match="no documented FAO orders layout has 100-byte"):
        find_layout("orders", None, 100)


def test_file_names():
    i = parse_file_name("FAO_Orders_T_20112020_02.DAT.gz")
    assert (i.file_kind, i.variant, str(i.trade_date), i.stream, i.compressed) == ("orders", "trim", "2020-11-20", 2, True)
    i = parse_file_name("FAO_Trades_05022019.DAT")                    # before the 02-Nov-2020 split
    assert (i.file_kind, i.variant, i.stream, i.compressed) == ("trades", "full", None, False)
    assert parse_file_name("FAO_Orders_DDMMYYYY_XX.txt") is None
    with pytest.raises(NSEFormatError):
        parse_file_name("FAO_Orders_31022024_01.DAT.gz")              # 31 Feb


# ===================================================================== genuine NSE sample
@pytest.fixture(scope="module")
def sample_events(tmp_path_factory):
    store = RawStore(tmp_path_factory.mktemp("raw"))
    out = {}
    for kind, path in (("orders", ORDERS), ("trades", TRADES)):
        res, rep = ingest_nse_file(path, data_class="fixture", raw_store=store, trade_date=SAMPLE_DATE,
                                   file_kind=kind, variant="full")
        out[kind] = (res, rep)
    return out


@genuine
def test_genuine_sample_parses_completely_with_documented_layouts(sample_events):
    for kind, layout, n_contracts in (("orders", "fao_orders_full_112", 2210), ("trades", "fao_trades_full_124", 1361)):
        res, rep = sample_events[kind]
        assert res.rows == rep.records == rep.accepted == 300_000 and rep.errors == {}
        assert rep.layouts == {layout}
        assert rep.segment_forms == {"FAOb": 300_000}                     # literal 'b', as printed in the spec
        assert rep.record_indicators == {"RM": 300_000}
        assert set(rep.padding_forms) == {"b", "none"}
        assert len(res.contracts) == n_contracts
        assert res.provenance.source_files[0].sha256 == file_sha256(ORDERS if kind == "orders" else TRADES)
        check_labels(res.events)


@genuine
def test_genuine_orders_field_values(sample_events):
    ev = sample_events["orders"][0].events
    assert ev["action"].value_counts().to_dict() == {"M": 141_493, "A": 98_997, "C": 59_510}
    assert ev["side"].value_counts().to_dict() == {"S": 155_859, "B": 144_141}
    assert ev["nse_option_type"].value_counts().to_dict() == {"FF": 128_280, "CE": 111_679, "PE": 60_041}
    assert ev["spread_type"].value_counts().to_dict() == {"*": 276_039, "2": 11_470, "3": 11_031, "S": 1_460}
    neg = ev[ev["limit_price_indicator_raw"] == "N"]
    assert len(neg) == 182 and set(neg["spread_type"]) == {"S"} and (neg["price"] <= 0).all()
    assert (ev.loc[ev["is_stop"], "trigger_px"] > 0).all() and ev["is_stop"].sum() == 246
    assert (ev.loc[ev["is_market"], "price"] == 0).all() and ev["is_market"].sum() == 48
    assert ev.groupby("order_id")["action"].first().eq("A").all()          # every order starts with an entry
    assert ev["ts_event"].is_monotonic_increasing
    fut = ev[ev["contract_kind"] == "FUT"]
    assert fut["strike"].isna().all() and fut["option_type"].isna().all()
    last = ev.iloc[-1]                     # ...SBICARD OPTSTK 25Apr2024 00080000 PE 00000800 00000800 00004995...
    assert last["contract_key"] == "NSE:NFO:SBICARD:OPT:2024-04-25:800:PE" and last["price"] == 49.95
    assert last["native_symbol"] == "OPTSTK|SBICARD|2024-04-25|80000|PE"
    assert (last["size"], last["disclosed_size"], last["action"]) == (800, 800, "A")


@genuine
def test_genuine_trades_field_values(sample_events):
    ev = sample_events["trades"][0].events
    assert ev["trade_id"].is_unique and ev["trade_id"].is_monotonic_increasing
    assert ev["trade_id"].iloc[0] == 20240410906000001
    assert (ev["trade_px"] > 0).all() and (ev["trade_sz"] > 0).all() and (ev["aggressor"] == 0).all()
    assert ev["ts_event"].is_monotonic_increasing
    orders = sample_events["orders"][0].events
    linked = ev["buy_order_id"].isin(orders["order_id"]) | ev["sell_order_id"].isin(orders["order_id"])
    # the orders sample covers less time than the trades sample, so only early trades link back
    assert linked.iloc[:1000].all() and 0 < linked.mean() < 1


@genuine
def test_genuine_sample_dates_and_time_window_finding(sample_events):
    """All records decode to 10-Apr-2024 IST; with the documented epoch the sample spans 03:00-10:31 IST,
    i.e. it is time-shifted or from a test environment (symbol 151NSETEST, 2036 expiry). Reported, not fixed."""
    for kind in ("orders", "trades"):
        t = pd.to_datetime(sample_events[kind][0].events["ts_event"], utc=True).dt.tz_convert("Asia/Kolkata")
        assert set(t.dt.date.astype(str)) == {SAMPLE_DATE}
        assert t.min().strftime("%H:%M") == "03:00"
    rep = quality_report(sample_events["trades"][0].events, calendars={"NSE": NSECalendar(holidays=[])})
    assert rep.per_contract["out_of_session"].sum() > 0


@genuine
def test_genuine_duplicates_are_reported_not_dropped(sample_events):
    ev = sample_events["orders"][0].events
    core = ev.drop(columns=["sequence", "file_record_no"])
    assert core.duplicated().sum() == 19                                   # exact repeated records in NSE's sample
    rep = quality_report(ev, calendars={"NSE": NSECalendar(holidays=[])})
    assert rep.per_contract["duplicates"].sum() == 0                       # sequence differs -> distinct rows
    assert len(ev) == 300_000


@genuine
def test_genuine_sample_round_trips_through_the_event_store(sample_events, tmp_path):
    res, _ = sample_events["trades"]
    store = EventStore(tmp_path)
    store.write(res.events, res.provenance)
    back = store.read("fixture", "NSE", "fao_hist_order_trade")
    assert len(back) == 300_000 and back["trade_date"].eq(SAMPLE_DATE).all()
    assert set(back["underlying"]) >= {"SBICARD", "HDFCBANK", "151NSETEST"}


# ===================================================================== synthetic records
def _j(ts_ist: str) -> int:
    """Jiffies for an IST time, inverse of the s4 conversion (test helper)."""
    ns = pd.Timestamp(ts_ist, tz="Asia/Kolkata").value - 315_513_000 * 10**9
    return ns * 65536 // 10**9


def order(layout="fao_orders_full_112", **over):
    v = dict(record_indicator="RM", segment="FAOb", order_number="1000000000000001",
             jiffies=_j("2026-06-01 10:00:00"), buy_sell="B", activity_type="1", symbol="bbbbbNIFTY",
             instrument="OPTIDX", expiry="25JUN2026", strike_paise=2500000, option_type="CE",
             volume_disclosed=0, volume_original=2, limit_price_paise=12345, trigger_price_paise=0,
             mkt_flag="N", on_stop_flag="N", io_flag="N", spread_type="*", algo_indicator="1",
             client_flag="3", limit_price_indicator="Y")
    v.update(over)
    return encode(layout, v)


def trade(layout="fao_trades_full_124", **over):
    v = dict(record_indicator="RM", segment="FAOb", trade_number="20260601000000001",
             jiffies=_j("2026-06-01 10:00:01"), symbol="bbbbbNIFTY", instrument="FUTIDX", expiry="25JUN2026",
             strike_paise=0, option_type="FF", trade_price_paise=2500005, trade_quantity=3,
             buy_order_number="1000000000000001", buy_algo_indicator="1", buy_client_flag="3",
             sell_order_number="1000000000000002", sell_algo_indicator="0", sell_client_flag="2")
    v.update(over)
    return encode(layout, v)


def encode(layout_key, values):
    lay = {x.key: x for x in LAYOUTS}[layout_key]
    out = ""
    for f in lay.fields:
        val = values[f.name]
        s = str(val).zfill(f.width) if f.kind == "num" else str(val)
        assert len(s) == f.width, (f.name, s)
        out += s
    return (out + "\n").encode("ascii")


def write(tmp_path, name, records, gz=None):
    p = tmp_path / name
    data = b"".join(records)
    if gz if gz is not None else name.endswith(".gz"):
        p.write_bytes(gzip.compress(data))
    else:
        p.write_bytes(data)
    return p


def run(path, granularity=None, **kw):
    a = NSEFaoHistAdapter(**kw)
    g = granularity or ("order_level" if "Orders" in Path(path).name or kw.get("file_kind") == "orders" else "trade_tick")
    return ingest(a, path, g, "fixture", RawStore(Path(path).parent / "raw")), a


def test_full_and_trim_layouts_parse(tmp_path):
    p = write(tmp_path, "FAO_Orders_01062026_01.DAT.gz",
              [order(), order(order_number="1000000000000002", activity_type="3"),
               order(order_number="1000000000000003", option_type="PE", buy_sell="S",
                     spread_type="S", limit_price_indicator="N", limit_price_paise=500)])
    res, a = run(p)
    ev = res.events
    assert list(ev["action"]) == ["A", "C", "A"] and list(ev["price"]) == [123.45, 123.45, -5.0]
    assert ev["contract_key"].iloc[0] == "NSE:NFO:NIFTY:OPT:2026-06-25:25000:CE"
    assert ev["contract_key"].iloc[2].endswith(":25000:PE") and ev["stream"].iloc[0] == 1
    assert a.report.layouts == {"fao_orders_full_112"}

    t = write(tmp_path, "FAO_Orders_T_01062026_01.DAT.gz",
              [order("fao_orders_trim_91"), order("fao_orders_trim_91", order_number="1000000000000002")])
    res, a = run(t)
    assert a.report.layouts == {"fao_orders_trim_91"} and res.rows == 2 and "is_market" not in res.events

    tt = write(tmp_path, "FAO_Trades_T_01062026_01.DAT", [trade("fao_trades_trim_103")])
    res, a = run(tt)
    assert res.events["contract_key"].iloc[0] == "NSE:NFO:NIFTY:FUT:2026-06-25" and "trade_id" not in res.events
    assert res.events["trade_px"].iloc[0] == 25000.05


def test_derived_layouts_need_explicit_opt_in_and_dates_must_match(tmp_path):
    old = write(tmp_path, "FAO_Orders_03012022_01.DAT",
                [order("fao_orders_full_111", jiffies=_j("2022-01-03 10:00"), expiry="27JAN2022")])
    with pytest.raises(NSEFormatError, match="derived"):
        run(old)
    res, a = run(old, allow_derived_layouts=True)
    assert res.rows == 1 and a.report.layouts == {"fao_orders_full_111"}
    old_t = write(tmp_path, "FAO_Trades_04092020.DAT",
                  [trade("fao_trades_full_123", trade_number="2020090400000001", jiffies=_j("2020-09-04 11:00"),
                         expiry="24SEP2020")])
    assert run(old_t, allow_derived_layouts=True)[0].rows == 1
    wrong = write(tmp_path, "FAO_Orders_03012021_01.DAT", [order(jiffies=_j("2021-01-03 10:00"), expiry="28JAN2021")])
    with pytest.raises(NSEFormatError, match="not valid on 2021-01-03"):
        run(wrong)                                                       # 112-byte layout before 01-Feb-2022
    trim_full = write(tmp_path, "FAO_Orders_01062026_02.DAT", [order("fao_orders_trim_91")])
    with pytest.raises(NSEFormatError, match="no documented FAO orders layout has 91-byte"):
        run(trim_full)                                                   # trim record in a full-version file


@pytest.mark.parametrize("bad_record, rule", [
    (lambda: order(volume_original="0000000x"), "volume_original: non-digit"),
    (lambda: order(activity_type="2"), "activity_type: value outside"),
    (lambda: order(segment="CASH"), "segment: value outside"),
    (lambda: order(record_indicator="CA"), "record_indicator: value outside"),
    (lambda: order(expiry="31FEB2026"), "expiry: not a DDMMMYYYY"),
    (lambda: order(instrument="FUTIDX"), "future with option type other than FF"),
    (lambda: order(option_type="FF"), "option with option type FF"),
    (lambda: order(strike_paise=0), "option with zero strike"),
    (lambda: order(mkt_flag="Y"), "market order with non-zero limit price"),
    (lambda: order(on_stop_flag="Y"), "stop-loss order without trigger price"),
    (lambda: order(trigger_price_paise=100), "trigger price on a non-stop-loss order"),
    (lambda: order(jiffies=_j("2026-06-02 10:00")), "timestamp not on trade date"),
    (lambda: order(symbol="bbbbni fty"), "symbol: invalid"),
    (lambda: order(algo_indicator="7"), "algo_indicator: value outside"),
])
def test_malformed_records_are_rejected(tmp_path, bad_record, rule):
    p = write(tmp_path, "FAO_Orders_01062026_01.DAT", [order(), bad_record()])
    with pytest.raises(NSEFormatError, match=rule):
        run(p)
    res, a = run(p, errors="report")                                     # explicit report mode
    assert res.rows == 1 and any(rule in k for k in a.report.errors)
    assert [v[1] for k, v in a.report.errors.items() if rule in k][0] == [2]   # record number 2


@pytest.mark.parametrize("bad_record, rule", [
    (lambda: trade(trade_quantity=0), "trade_quantity: zero"),
    (lambda: trade(trade_price_paise=0), "trade_price: zero"),
    (lambda: trade(strike_paise=100), "future with non-zero strike"),
    (lambda: trade(buy_order_number="0" * 16), "order number: zero"),
])
def test_malformed_trades_are_rejected(tmp_path, bad_record, rule):
    p = write(tmp_path, "FAO_Trades_01062026_01.DAT", [trade(), bad_record()])
    with pytest.raises(NSEFormatError, match=rule):
        run(p)


def test_framing_errors(tmp_path):
    good = order()
    for name, data, msg in [
        ("a", good + good[:-1], "partial record"),                       # last record not LF-terminated
        ("b", good.replace(b"\n", b"\r\n"), "CR LF"),
        ("c", good + good[:50] + b"\n", "wrong length|partial record"),
        ("d", b"", "empty"),
        ("e", good[:-10] + b"\n", "no documented FAO orders layout has 103-byte"),
    ]:
        p = tmp_path / f"FAO_Orders_01062026_0{ord(name) - 96}.DAT"
        p.write_bytes(data)
        with pytest.raises(NSEFormatError, match=msg):
            run(p)


def test_limit_price_indicator_blank_follows_the_faq(tmp_path):
    p = write(tmp_path, "FAO_Orders_01062026_01.DAT", [order(limit_price_indicator=" ")])
    res, a = run(p)
    assert res.events["price"].iloc[0] == 123.45 and res.events["limit_price_indicator_raw"].iloc[0] == " "
    assert a.report.lpi_treated_as_positive == 1


def test_american_options_aliases_and_padding_forms(tmp_path):
    p = write(tmp_path, "FAO_Orders_01062026_01.DAT",
              [order(option_type="CA", symbol="       ABC", instrument="OPTSTK"),
               order(order_number="1000000000000002", symbol="bbbbbbbABC", instrument="OPTSTK")])
    aliases = UnderlyingAliases([{"exchange": "NSE", "native": "ABC", "canonical": "ABCLTD"}])
    res, a = run(p, aliases=aliases)
    ev = res.events
    assert list(ev["exercise_style"]) == ["american", "european"]
    assert set(ev["option_type"]) == {"CE"} and set(ev["underlying"]) == {"ABCLTD"}
    assert ev["native_symbol"].iloc[0].split("|")[1] == "ABC"                # exchange spelling kept
    assert a.report.padding_forms == {"space": 1, "b": 1}


def test_file_metadata_checks_and_granularity(tmp_path):
    p = write(tmp_path, "FAO_Orders_01062026_01.DAT", [order()])
    with pytest.raises(NSEFormatError, match="not trades"):
        run(p, file_kind="trades")
    with pytest.raises(NSEFormatError, match="dated 2026-06-01"):
        run(p, trade_date="2026-06-02")
    with pytest.raises(LabelError, match="order_level, not trade_tick"):
        run(p, granularity="trade_tick")
    anon = write(tmp_path, "sample_orders.txt", [order()])
    with pytest.raises(NSEFormatError, match="file_kind"):
        run(anon, granularity="order_level")
    with pytest.raises(NSEFormatError, match="trade date unknown"):
        run(anon, file_kind="orders")
    assert run(anon, file_kind="orders", trade_date="2026-06-01")[0].rows == 1


def test_trigger_files(tmp_path):
    p = write(tmp_path, "FAO_Trades_01062026_01.DAT.gz", [trade(), trade(trade_number="20260601000000002")])
    md5 = hashlib.md5(p.read_bytes()).hexdigest()
    trg = tmp_path / (p.name + ".trg")
    trg.write_text(f"{md5}   {p.name}\n")
    assert read_trigger(trg) == {"md5": md5, "size": None}
    res, rep = ingest_nse_file(p, data_class="fixture", raw_store=RawStore(tmp_path / "raw"))
    assert rep.trigger["md5"] == md5 and res.rows == 2
    assert (tmp_path / "raw" / "nse" / "fao_hist_order_trade" / trg.name).exists()   # trigger preserved too

    fresh = iter(range(100))
    def again(**kw):                                                     # noqa: E306 - a new raw store each time
        return ingest_nse_file(p, data_class="fixture", raw_store=RawStore(tmp_path / f"raw{next(fresh)}"), **kw)

    trg.write_text(f"{p.stat().st_size}\n")
    assert again()[1].trigger["size"] == p.stat().st_size
    trg.write_text("0" * 32 + "\n")
    with pytest.raises(NSEFormatError, match="MD5"):
        again()
    trg.write_text(f"{p.stat().st_size + 1}\n")
    with pytest.raises(NSEFormatError, match="bytes, trigger says"):
        again()
    trg.unlink()
    with pytest.raises(NSEFormatError, match="required but missing"):
        again(require_trigger=True)


def test_quantities_stay_in_lots_and_timestamps_are_exact(tmp_path):
    p = write(tmp_path, "FAO_Trades_01062026_01.DAT", [trade(trade_quantity=7)])
    ev = run(p)[0].events
    assert ev["trade_sz"].iloc[0] == 7.0                                  # lots, s5.5
    j = _j("2026-06-01 10:00:01")
    assert ev["jiffies"].iloc[0] == j and ev["ts_event"].iloc[0] == jiffies_to_ns([j])[0]
    assert np.all(ev["ts_event"] == ev["ts_recv"])
