"""Normalize timestamped Kite quote snapshots into the shared tick-event schema.

Kite full-mode messages are broker-delivered quote snapshots, not a complete
exchange order/trade event stream. This adapter therefore emits QUOTE rows
only. It never manufactures TRADE events from last_traded_quantity or volume
changes. The caller must stamp ts_recv_ns as close as possible to socket
receipt and provide a monotonically increasing local sequence.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from fdsb.tick.schema import QUOTE, level_columns


def normalize_kite_snapshot(
    tick: dict,
    instrument: str,
    ts_recv_ns: int,
    sequence: int,
) -> dict:
    """Convert one parsed Kite full-mode snapshot to one normalized QUOTE row."""
    if not instrument:
        raise ValueError("instrument must be a resolved trading symbol")
    if ts_recv_ns <= 0 or sequence < 0:
        raise ValueError("ts_recv_ns must be positive and sequence non-negative")

    exchange_ts = tick.get("exchange_timestamp")
    ts_event_is_local = exchange_ts in (None, 0)
    ts_event = int(ts_recv_ns if ts_event_is_local else exchange_ts * 1_000_000_000)

    row = {
        "ts_event": ts_event,
        "ts_recv": int(ts_recv_ns),
        "sequence": int(sequence),
        "instrument": str(instrument),
        "event_type": QUOTE,
        "source": "kite:websocket:snapshot",
        "synthetic": False,
        "exchange": str(tick.get("exchange", "NFO")),
        "instrument_token": int(tick["instrument_token"]),
        "last_price": float(tick.get("last_price", np.nan)),
        "last_traded_quantity": float(tick.get("last_traded_quantity", np.nan)),
        "volume_traded": float(tick.get("volume_traded", np.nan)),
        "oi": float(tick.get("oi", np.nan)),
        "last_trade_time": tick.get("last_trade_time"),
        "ts_event_is_local": bool(ts_event_is_local),
        "timestamp_resolution": "1s" if not ts_event_is_local else "local_receive",
        "aggressor": 0,
    }

    depth = tick.get("depth") or {}
    for side, kite_side in (("bid", "buy"), ("ask", "sell")):
        levels = depth.get(kite_side, [])
        for level in range(5):
            item = levels[level] if level < len(levels) else None
            valid = item is not None and float(item.get("price", 0)) > 0
            row[f"{side}_px_{level:02d}"] = float(item["price"]) if valid else np.nan
            row[f"{side}_sz_{level:02d}"] = float(item.get("quantity", np.nan)) if valid else np.nan
            row[f"{side}_ct_{level:02d}"] = float(item.get("orders", np.nan)) if valid else np.nan
    return row


def normalize_kite_batch(
    ticks: Iterable[dict],
    symbols: dict[int, str],
    ts_recv_ns: int,
    first_sequence: int = 0,
) -> pd.DataFrame:
    """Normalize a single received WebSocket message; preserve packet order."""
    rows = []
    for offset, tick in enumerate(ticks):
        token = int(tick["instrument_token"])
        symbol = symbols.get(token)
        if symbol is None:
            raise KeyError(f"unmapped Kite instrument token {token}")
        rows.append(normalize_kite_snapshot(tick, symbol, ts_recv_ns, first_sequence + offset))
    return pd.DataFrame(rows)
