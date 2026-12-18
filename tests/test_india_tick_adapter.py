"""Milestone 2 fixture-only tests for NSE normalization and data quality."""
import numpy as np
import pandas as pd
import pytest

from fdsb.india.normalize import normalize_kite_batch, normalize_kite_snapshot
from fdsb.india.quality import validate_nse_quotes

def sample_tick(token=100005, exch=1767589201):
    return {
        "instrument_token": token, "mode": "full", "last_price": 25000.5,
        "last_traded_quantity": 25, "volume_traded": 10000, "oi": 500000,
        "last_trade_time": 1767589200, "exchange_timestamp": exch,
        "depth": {
            "buy": [{"price": 25000.4, "quantity": 100, "orders": 4},
                    {"price": 25000.3, "quantity": 90, "orders": 3}],
            "sell": [{"price": 25000.6, "quantity": 110, "orders": 5},
                     {"price": 25000.7, "quantity": 80, "orders": 2}],
        },
    }

def test_normalize_snapshot_preserves_clocks_sequence_and_depth():
    row = normalize_kite_snapshot(sample_tick(), "NIFTY26JAN25000CE", 1767589202123456789, 7)
    assert row["ts_recv"] == 1767589202123456789
    assert row["ts_event"] == 1767589201 * 10**9
    assert row["sequence"] == 7 and row["event_type"] == "QUOTE"
    assert row["bid_px_00"] == 25000.4 and row["ask_sz_00"] == 110
    assert row["bid_ct_00"] == 4 and row["last_trade_time"] == 1767589200
    assert row["aggressor"] == 0 and row["synthetic"] is False
    assert np.isnan(row["bid_px_02"])

def test_local_event_clock_is_explicitly_flagged():
    row = normalize_kite_snapshot(sample_tick(exch=None), "NIFTY26JAN25000CE", 123456789, 0)
    assert row["ts_event"] == 123456789 and row["ts_event_is_local"]
    assert row["timestamp_resolution"] == "local_receive"

def test_batch_requires_token_mapping_and_sequences_packets():
    frame = normalize_kite_batch([sample_tick(), sample_tick(100006)], {
        100005: "NIFTY26JAN25000CE", 100006: "NIFTY26JAN25000PE"
    }, 100, 40)
    assert list(frame.sequence) == [40, 41]
    with pytest.raises(KeyError):
        normalize_kite_batch([sample_tick(999)], {}, 100)

def test_quality_gate_reports_crossed_book_and_skew():
    good = normalize_kite_snapshot(sample_tick(), "NIFTY26JAN25000CE", 1767589201000000000, 1)
    bad = dict(good, ts_recv=1767589220000000000, ask_px_00=24999.0)
    _, report = validate_nse_quotes(pd.DataFrame([good, bad]))
    assert report.crossed_quotes == 1
    assert report.event_receive_skew_over_limit == 1
    assert not report.passed

def test_quality_gate_rejects_synthetic_and_duplicate_rows():
    row = normalize_kite_snapshot(sample_tick(), "NIFTY26JAN25000CE", 1767589201000000000, 1)
    frame = pd.DataFrame([row, row])
    _, report = validate_nse_quotes(frame)
    assert report.duplicate_events == 1
    frame.loc[0, "synthetic"] = True
    _, report = validate_nse_quotes(frame)
    assert report.synthetic_rows == 1 and not report.passed
