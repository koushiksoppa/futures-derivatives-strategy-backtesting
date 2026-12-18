"""Recorded Kite WebSocket frames -> ``depth_snapshot`` events.

Kite streams periodic, broker-conflated quote snapshots (5 levels with
order counts, last trade, volume, OI, exchange time to the second). They are
**not** exchange-level ticks: updates between snapshots are missing and the
aggressor of a trade is unknown. This adapter can only label them
``depth_snapshot`` (enforced by the event layer for the ``kite`` provider).

Capture format (one JSON object per line, written by a recorder as frames
arrive; the binary frame is kept byte-for-byte, base64-encoded)::

    {"recv_ns": 1766985301123456789, "seq": 17, "frame": "<base64 of the WebSocket binary message>"}

``recv_ns`` is the local receive time stamped when the frame arrived and
``seq`` a strictly increasing local sequence number. ``encode_capture_line``
writes this format.

Parsing is strict: a frame whose packet framing does not add up, a packet of
unknown length, an undecodable line or a non-increasing ``seq`` is an error
(``errors="raise"``) or a dropped, *reported* record (``errors="report"``).
Heartbeats (1-byte frames) are counted. Only ``full`` packets carry depth;
``ltp`` / ``quote`` packets are counted per mode and not turned into book
snapshots. Contract identity comes from a dated ``ContractRegistry``
(``NSEContractMaster.registry()``, id space ``kite_instrument_token``)
resolved on the IST trade date of ``recv_ns``.
"""

from __future__ import annotations

import base64
import json
import struct

import numpy as np
import pandas as pd

from fdsb.brokers.kite.ticker import parse_packet
from fdsb.events.adapters import ProviderAdapter
from fdsb.events.classification import Granularity, LabelError
from fdsb.events.contracts import ContractRegistry

TOKEN_SOURCE = "kite_instrument_token"
IST = "Asia/Kolkata"


def encode_capture_line(recv_ns: int, seq: int, frame: bytes) -> str:
    return json.dumps({"recv_ns": int(recv_ns), "seq": int(seq), "frame": base64.b64encode(frame).decode("ascii")})


def split_packets_strict(message: bytes) -> list[bytes]:
    """Packets of one binary message; the declared lengths must consume it exactly."""
    if len(message) < 4:
        raise ValueError(f"message of {len(message)} bytes is too short for a packet header")
    n = struct.unpack(">H", message[:2])[0]
    out, j = [], 2
    for _ in range(n):
        if j + 2 > len(message):
            raise ValueError("packet header beyond end of message")
        ln = struct.unpack(">H", message[j:j + 2])[0]
        if j + 2 + ln > len(message):
            raise ValueError("packet body beyond end of message")
        out.append(message[j + 2:j + 2 + ln])
        j += 2 + ln
    if j != len(message):
        raise ValueError(f"{len(message) - j} trailing bytes after {n} packets")
    return out


class KiteSnapshotAdapter(ProviderAdapter):
    provider = "kite"
    dataset = "websocket_full"
    granularities = frozenset({Granularity.DEPTH_SNAPSHOT})
    version = "1"
    timestamp_source = "exchange"                 # Kite exchange_timestamp (whole seconds)
    timestamp_resolution_ns = 1_000_000_000
    licence = "Kite Connect market data, licensed to the account holder; do not redistribute"

    def __init__(self, errors="raise", chunk_lines=100_000):
        if errors not in ("raise", "report"):
            raise ValueError("errors must be 'raise' or 'report'")
        self.errors, self.chunk_lines = errors, int(chunk_lines)
        self.report = {"frames": 0, "heartbeats": 0, "packets_by_mode": {}, "rows": 0, "errors": {}}
        self._last_seq = None

    def read_raw(self, path):
        with open(path, "r", encoding="ascii") as f:
            block, lineno = [], 0
            for line in f:
                lineno += 1
                block.append((lineno, line))
                if len(block) >= self.chunk_lines:
                    yield block
                    block = []
            if block:
                yield block

    def _error(self, rule, lineno):
        if self.errors == "raise":
            raise LabelError(f"capture line {lineno}: {rule}")
        e = self.report["errors"].setdefault(rule, [0, []])
        e[0] += 1
        e[1] = (e[1] + [lineno])[:5]

    def normalize(self, chunk, registry: ContractRegistry | None = None):
        if registry is None:
            raise LabelError("Kite tokens need a ContractRegistry (NSEContractMaster.registry())")
        rows = []
        for lineno, line in chunk:
            try:
                rec = json.loads(line)
                recv_ns, seq = int(rec["recv_ns"]), int(rec["seq"])
                frame = base64.b64decode(rec["frame"], validate=True)
            except (ValueError, KeyError, TypeError) as exc:
                self._error(f"undecodable capture record ({type(exc).__name__})", lineno)
                continue
            if self._last_seq is not None and seq <= self._last_seq:
                self._error("capture seq not strictly increasing", lineno)
                continue
            self._last_seq = seq
            self.report["frames"] += 1
            if len(frame) == 1:
                self.report["heartbeats"] += 1
                continue
            try:
                packets = [parse_packet(p) for p in split_packets_strict(frame)]
            except (ValueError, struct.error) as exc:
                self._error(f"malformed frame: {exc}", lineno)
                continue
            for k, t in enumerate(packets):
                mode = t["mode"]
                self.report["packets_by_mode"][mode] = self.report["packets_by_mode"].get(mode, 0) + 1
                if mode != "full" or "depth" not in t:
                    continue
                exch = t.get("exchange_timestamp") or 0
                if exch <= 0:
                    self._error("full packet without exchange timestamp", lineno)
                    continue
                r = {"ts_event": int(exch) * 1_000_000_000, "ts_recv": recv_ns, "capture_seq": seq,
                     "packet_index": k, "instrument": str(t["instrument_token"]), "event_type": "QUOTE",
                     "last_price": t["last_price"], "last_qty": float(t["last_traded_quantity"]),
                     "last_trade_time_ns": int(t["last_trade_time"]) * 1_000_000_000 if t.get("last_trade_time") else -1,
                     "volume": float(t["volume_traded"]), "oi": float(t["oi"]),
                     "avg_price": t["average_traded_price"], "total_buy_qty": float(t["total_buy_quantity"]),
                     "total_sell_qty": float(t["total_sell_quantity"]),
                     "trade_px": np.nan, "trade_sz": np.nan, "aggressor": 0}
                for side, key in (("bid", "buy"), ("ask", "sell")):
                    for lvl in range(5):
                        d = t["depth"][key][lvl]
                        live = d["price"] > 0 and d["quantity"] > 0
                        r[f"{side}_px_{lvl:02d}"] = d["price"] if live else np.nan
                        r[f"{side}_sz_{lvl:02d}"] = float(d["quantity"]) if live else np.nan
                        r[f"{side}_ct_{lvl:02d}"] = float(d["orders"]) if live else np.nan
                rows.append(r)
        ev = pd.DataFrame(rows)
        if ev.empty:
            return ev.assign(instrument=pd.Series(dtype=object)), {}
        ev["sequence"] = np.arange(len(ev), dtype=np.int64) + self.report["rows"]
        self.report["rows"] += len(ev)
        day = pd.to_datetime(ev["ts_recv"], utc=True).dt.tz_convert(IST).dt.date
        ev["instrument"] = ev["instrument"] + "@" + day.astype(str)
        contracts = {}
        for key in ev["instrument"].unique():
            token, d = key.split("@")
            try:
                contracts[key] = registry.resolve(TOKEN_SOURCE, token, d)
            except KeyError:
                pass
        unknown = ~ev["instrument"].isin(list(contracts))
        if unknown.any():
            for key in ev.loc[unknown, "instrument"].unique()[:5]:
                self._error(f"token {key} not in the instrument master for that date", -1)
            ev = ev[~unknown].reset_index(drop=True)
        return ev, contracts
