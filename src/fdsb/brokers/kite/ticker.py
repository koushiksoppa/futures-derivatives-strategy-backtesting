"""Kite Connect WebSocket ticker: binary parser + reconnecting asyncio client.

Protocol (https://kite.trade/docs/connect/v3/websocket/, byte order and
segment divisors confirmed against the official pykiteconnect ticker):

* URL ``wss://ws.kite.trade?api_key=...&access_token=...``
* client -> server JSON: ``{"a": "subscribe"|"unsubscribe", "v": [tokens]}``,
  ``{"a": "mode", "v": ["ltp"|"quote"|"full", [tokens]]}``
* server -> client binary: int16 packet count, then per packet int16 length +
  payload. Packet length identifies the mode: 8 (ltp), 28/32 (index quote/full),
  44 (quote), 184 (full with 5+5 depth entries of 12 bytes each).
  All integers are big-endian unsigned; prices are divided by 100 (by
  10,000,000 for CDS and 10,000 for BCD/NCO), segment = token & 0xff.
* a 1-byte binary message is a heartbeat; text messages carry
  order postbacks / errors / broker messages as JSON.
* <= 3000 instruments per connection, <= 3 connections per API key.

``KiteTicker`` reconnects with exponential backoff (capped, like the
official client), re-subscribes everything after a reconnect and forces a
reconnect if the feed goes silent (no data and no heartbeat) for
``stale_after`` seconds. The retry counter resets only after a connection
has delivered data, so a connection that opens and immediately dies counts
towards ``max_reconnect_tries``. Errors raised by the ``on_ticks`` /
``on_text`` callbacks are logged and counted, never treated as network
failures; a malformed packet is skipped without dropping the other packets
of the same message. ``on_status(connected: bool)`` reports connect /
disconnect transitions (the paper trader uses it to suspend decisions).
The access token in the URL is never logged.

Kite's ``exchange_timestamp`` has one-second resolution, so tick event
times are only accurate to the second.
"""

from __future__ import annotations

import asyncio
import json
import logging
import struct
import time

log = logging.getLogger(__name__)

WS_URL = "wss://ws.kite.trade?api_key={api_key}&access_token={access_token}"
SEGMENTS = {"nse": 1, "nfo": 2, "cds": 3, "bse": 4, "bfo": 5, "bcd": 6, "mcx": 7, "mcxsx": 8,
            "indices": 9, "nco": 10}
MODES = ("ltp", "quote", "full")
MAX_TOKENS_PER_CONNECTION = 3000


def _u(b, start, end, fmt="I"):
    return struct.unpack(">" + fmt, b[start:end])[0]


def divisor(token: int) -> float:
    seg = token & 0xFF
    if seg == SEGMENTS["cds"]:
        return 10_000_000.0
    if seg in (SEGMENTS["bcd"], SEGMENTS["nco"]):
        return 10_000.0
    return 100.0


def split_packets(message: bytes) -> list[bytes]:
    if len(message) < 2:                       # heartbeat
        return []
    n = _u(message, 0, 2, "H")
    out, j = [], 2
    for _ in range(n):
        ln = _u(message, j, j + 2, "H")
        out.append(message[j + 2: j + 2 + ln])
        j += 2 + ln
    return out


def parse_packet(p: bytes) -> dict:
    token = _u(p, 0, 4)
    div = divisor(token)
    d = {"instrument_token": token, "tradable": (token & 0xFF) != SEGMENTS["indices"],
         "last_price": _u(p, 4, 8) / div}
    if len(p) == 8:
        d["mode"] = "ltp"
    elif len(p) in (28, 32):
        d["mode"] = "quote" if len(p) == 28 else "full"
        d["ohlc"] = {"high": _u(p, 8, 12) / div, "low": _u(p, 12, 16) / div,
                     "open": _u(p, 16, 20) / div, "close": _u(p, 20, 24) / div}
        if len(p) == 32:
            d["exchange_timestamp"] = _u(p, 28, 32)
    elif len(p) in (44, 184):
        d["mode"] = "quote" if len(p) == 44 else "full"
        d.update(last_traded_quantity=_u(p, 8, 12), average_traded_price=_u(p, 12, 16) / div,
                 volume_traded=_u(p, 16, 20), total_buy_quantity=_u(p, 20, 24),
                 total_sell_quantity=_u(p, 24, 28),
                 ohlc={"open": _u(p, 28, 32) / div, "high": _u(p, 32, 36) / div,
                       "low": _u(p, 36, 40) / div, "close": _u(p, 40, 44) / div})
        if len(p) == 184:
            d.update(last_trade_time=_u(p, 44, 48), oi=_u(p, 48, 52), oi_day_high=_u(p, 52, 56),
                     oi_day_low=_u(p, 56, 60), exchange_timestamp=_u(p, 60, 64))
            depth = {"buy": [], "sell": []}
            for i, off in enumerate(range(64, 184, 12)):
                depth["sell" if i >= 5 else "buy"].append(
                    {"quantity": _u(p, off, off + 4), "price": _u(p, off + 4, off + 8) / div,
                     "orders": _u(p, off + 8, off + 10, "H")})
            d["depth"] = depth
    else:
        raise ValueError(f"unexpected Kite packet length {len(p)}")
    return d


def parse_binary(message: bytes, errors=None) -> list[dict]:
    """Parse every packet; a malformed packet is skipped (and counted in ``errors``)."""
    out = []
    for p in split_packets(message):
        try:
            out.append(parse_packet(p))
        except (ValueError, struct.error):
            if errors is not None:
                errors.append(len(p))
    return out


def normalize_tick(tick: dict, symbols: dict | None = None, ts_recv_ns: int | None = None) -> dict:
    """Kite tick -> flat event dict (MBP-5 depth when mode == full).

    ts_event = exchange timestamp (epoch seconds -> ns, UTC) when present,
    else the local receive time (flagged ``ts_event_is_local``). Kite ticks
    are periodic *snapshots*, not every trade: ``trade_sz`` is the volume
    change since the previous tick, computed by the consumer, and the
    aggressor side is unknown. Empty depth levels (price 0) become NaN.
    """
    ts_recv_ns = ts_recv_ns if ts_recv_ns is not None else time.time_ns()
    exch = tick.get("exchange_timestamp")
    ev = {"ts_event": int(exch) * 1_000_000_000 if exch else ts_recv_ns,
          "ts_event_is_local": not bool(exch), "ts_recv": ts_recv_ns,
          "instrument_token": tick["instrument_token"],
          "instrument": (symbols or {}).get(tick["instrument_token"], str(tick["instrument_token"])),
          "last_price": tick["last_price"], "last_qty": tick.get("last_traded_quantity", float("nan")),
          "volume": tick.get("volume_traded", float("nan")), "oi": tick.get("oi", float("nan")),
          "source": "kite:websocket", "synthetic": False, "mode": tick.get("mode")}
    depth = tick.get("depth")
    for side, key in (("bid", "buy"), ("ask", "sell")):
        levels = depth[key] if depth else []
        for k in range(5):
            lv = levels[k] if k < len(levels) else None
            ok = lv is not None and lv["price"] > 0 and lv["quantity"] > 0
            ev[f"{side}_px_{k:02d}"] = lv["price"] if ok else float("nan")
            ev[f"{side}_sz_{k:02d}"] = float(lv["quantity"]) if ok else float("nan")
            ev[f"{side}_ct_{k:02d}"] = float(lv["orders"]) if ok else float("nan")
    return ev


class KiteTicker:
    def __init__(self, credentials, on_ticks, on_text=None, connect=None, max_reconnect_delay=60.0,
                 max_reconnect_tries=50, stale_after=10.0, sleep=asyncio.sleep, on_status=None):
        if connect is None:
            from websockets.asyncio.client import connect as ws_connect
            connect = ws_connect
        self.creds = credentials
        self.on_ticks, self.on_text = on_ticks, on_text
        self._connect = connect
        self.max_reconnect_delay = max(5.0, max_reconnect_delay)
        self.max_reconnect_tries = min(300, max_reconnect_tries)
        self.stale_after, self.sleep = stale_after, sleep
        self.subscriptions: dict[int, str] = {}          # token -> mode
        self.conn = None
        self.connected = asyncio.Event()
        self._stop = False
        self.reconnects = 0
        self.heartbeats = 0
        self.callback_errors = 0
        self.bad_packets = 0
        self.on_status = on_status

    def _status(self, connected):
        if self.on_status is not None:
            try:
                self.on_status(connected)
            except Exception:                   # noqa: BLE001 - a status consumer must not kill the feed
                self.callback_errors += 1
                log.exception("on_status callback failed")

    def _deliver(self, fn, payload):
        try:
            fn(payload)
        except Exception:                       # noqa: BLE001 - consumer bug, not a network failure
            self.callback_errors += 1
            log.exception("tick consumer raised; feed kept running")

    def _url(self):
        return WS_URL.format(api_key=self.creds.api_key, access_token=self.creds.access_token)

    async def _send_subscriptions(self, tokens=None):
        tokens = list(self.subscriptions) if tokens is None else tokens
        if not tokens or self.conn is None:
            return
        await self.conn.send(json.dumps({"a": "subscribe", "v": tokens}))
        by_mode = {}
        for t in tokens:
            by_mode.setdefault(self.subscriptions[t], []).append(t)
        for mode, ts in by_mode.items():
            await self.conn.send(json.dumps({"a": "mode", "v": [mode, ts]}))

    async def subscribe(self, tokens, mode="full"):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if len(set(self.subscriptions) | set(tokens)) > MAX_TOKENS_PER_CONNECTION:
            raise ValueError("Kite allows at most 3000 instruments per WebSocket connection")
        for t in tokens:
            self.subscriptions[int(t)] = mode
        await self._send_subscriptions([int(t) for t in tokens])

    async def unsubscribe(self, tokens):
        for t in tokens:
            self.subscriptions.pop(int(t), None)
        if self.conn is not None:
            await self.conn.send(json.dumps({"a": "unsubscribe", "v": [int(t) for t in tokens]}))

    def stop(self):
        self._stop = True

    async def run(self):
        attempt = 0
        while not self._stop:
            try:
                self.conn = await self._connect(self._url())
                log.info("kite ticker connected (%d subscriptions)", len(self.subscriptions))
                self.connected.set()
                self._status(True)
                await self._send_subscriptions()
                while not self._stop:
                    msg = await asyncio.wait_for(self.conn.recv(), timeout=self.stale_after)
                    attempt = 0                         # healthy: this connection delivered data
                    if isinstance(msg, (bytes, bytearray)):
                        if len(msg) <= 1:
                            self.heartbeats += 1
                            continue
                        errs = []
                        ticks = parse_binary(bytes(msg), errs)
                        self.bad_packets += len(errs)
                        if ticks:
                            self._deliver(self.on_ticks, ticks)
                    elif self.on_text is not None:
                        try:
                            payload = json.loads(msg)
                        except ValueError:
                            self.bad_packets += 1
                            continue
                        self._deliver(self.on_text, payload)
            except asyncio.CancelledError:
                raise
            except Exception as exc:     # network drop, stale feed, protocol error
                if self.connected.is_set():
                    self._status(False)
                self.connected.clear()
                if self._stop:
                    break
                attempt += 1
                self.reconnects += 1
                if attempt > self.max_reconnect_tries:
                    log.error("kite ticker giving up after %d reconnect attempts", attempt - 1)
                    raise
                delay = min(2 ** (attempt - 1), self.max_reconnect_delay)
                log.warning("kite ticker disconnected (%s); reconnecting in %.0fs", type(exc).__name__, delay)
                await self.sleep(delay)
            finally:
                if self.conn is not None:
                    try:
                        await self.conn.close()
                    except Exception:
                        pass
                    self.conn = None
