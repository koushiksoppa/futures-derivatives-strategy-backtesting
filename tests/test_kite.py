"""Kite Connect adapter tests - all network traffic is mocked; no credentials are used."""

import asyncio
import gzip
import hashlib
import json
import struct
from datetime import datetime

import pytest

from fdsb.brokers.kite.credentials import KiteAuthError, KiteCredentials
from fdsb.brokers.kite.live_broker import (KiteLiveBroker, LiveTradingDisabled, live_trading_enabled,
                                           to_kite_params)
from fdsb.brokers.kite.rest import (InputException, KiteRestClient, RateLimiter, TokenException,
                                    NetworkException)
from fdsb.brokers.kite.ticker import KiteTicker, normalize_tick, parse_binary
from fdsb.trading.instrument import FuturesContract
from fdsb.trading.orders import Order, OrderType

CREDS = KiteCredentials("key123", "secret456", "token789")


# ===================================================================== credentials
def test_credentials_from_env_and_masking():
    with pytest.raises(KiteAuthError) as e:
        KiteCredentials.from_env(environ={"KITE_API_KEY": "k"})
    assert "KITE_ACCESS_TOKEN" in str(e.value)
    c = KiteCredentials.from_env(environ={"KITE_API_KEY": "k", "KITE_ACCESS_TOKEN": "supersecret"})
    assert "supersecret" not in repr(c) and "access_token=set" in repr(c)
    assert "secret456" not in str(CREDS)


# ===================================================================== REST (fake HTTP session)
class Resp:
    def __init__(self, status, body=None, content=None):
        self.status_code, self._body, self.content = status, body, content

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


class FakeHTTP:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def request(self, method, url, params=None, data=None, headers=None, timeout=None):
        self.calls.append(dict(method=method, url=url, params=params, data=data, headers=headers))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def client(responses):
    http = FakeHTTP(responses)
    clock = iter(range(0, 10_000))
    return KiteRestClient(CREDS, session=http, clock=lambda: next(clock) * 0.0, sleep=lambda s: None), http


def ok(data):
    return Resp(200, {"status": "success", "data": data})


def test_headers_and_historical_chunking_dedupe():
    c1 = ["2026-01-05T09:15:00+0530", 1, 2, 0.5, 1.5, 10, 100]
    c2 = ["2026-01-05T09:20:00+0530", 1.5, 2, 1, 1.8, 12, 101]
    kc, http = client([ok({"candles": [c1, c2]}), ok({"candles": [c2]})])
    rows = kc.historical(100002, "5minute", datetime(2026, 1, 1), datetime(2026, 1, 20), oi=True, chunk_days=10)
    assert rows == [c1, c2]                                     # overlap de-duplicated, sorted
    first = http.calls[0]
    assert first["url"] == "https://api.kite.trade/instruments/historical/100002/5minute"
    assert first["params"] == {"from": "2026-01-01 00:00:00", "to": "2026-01-11 00:00:00", "continuous": 0, "oi": 1}
    assert first["headers"] == {"X-Kite-Version": "3", "Authorization": "token key123:token789"}
    assert len(http.calls) == 2
    with pytest.raises(InputException):
        kc.historical(1, "2minute", datetime(2026, 1, 1), datetime(2026, 1, 2))


def test_token_exception_is_clear_and_secret_free():
    kc, _ = client([Resp(403, {"status": "error", "message": "Incorrect `api_key` or `access_token`.",
                               "error_type": "TokenException"})])
    with pytest.raises(TokenException) as e:
        kc.orders()
    msg = str(e.value)
    assert "log in again" in msg and "6 AM" in msg
    assert "token789" not in msg and "secret456" not in msg


def test_retry_on_429_and_5xx_then_success_and_network_failure():
    kc, http = client([Resp(429, {"status": "error", "message": "Too many requests", "error_type": "NetworkException"}),
                       Resp(503, None), ok([{"order_id": "1"}])])
    assert kc.orders() == [{"order_id": "1"}] and len(http.calls) == 3
    kc2, _ = client([OSError("down")] * 4)
    with pytest.raises(NetworkException) as e:
        kc2.orders()
    assert "token789" not in str(e.value)


def test_input_errors_map_to_typed_exceptions():
    kc, _ = client([Resp(400, {"status": "error", "message": "invalid interval", "error_type": "InputException"})])
    with pytest.raises(InputException):
        kc.historical(1, "day", datetime(2026, 1, 1), datetime(2026, 1, 2))
    kc2, _ = client([])
    with pytest.raises(InputException):
        kc2.quote([f"NFO:X{i}" for i in range(501)])


def test_session_checksum_and_instruments_gzip():
    kc, http = client([ok({"access_token": "newtoken", "user_id": "AB1234"})])
    kc.generate_session("reqtok")
    sent = http.calls[0]["data"]
    assert sent["checksum"] == hashlib.sha256(b"key123reqtoksecret456").hexdigest()
    assert kc.creds.access_token == "newtoken" and "newtoken" not in repr(kc.creds)
    csv = b"instrument_token,tradingsymbol\n1,NIFTY26JANFUT\n"
    kc2, http2 = client([Resp(200, content=gzip.compress(csv))])
    assert kc2.instruments("NFO") == csv and http2.calls[0]["url"].endswith("/instruments/NFO")


def test_rate_limiter_spacing():
    t = [0.0]
    slept = []
    rl = RateLimiter(3.0, clock=lambda: t[0], sleep=lambda s: (slept.append(s), t.__setitem__(0, t[0] + s)))
    rl.wait()
    rl.wait()
    assert slept == [pytest.approx(1 / 3)]


# ===================================================================== ticker binary parsing
NFO_TOKEN = (12345 << 8) | 2          # segment byte 2 = NFO -> divisor 100
CDS_TOKEN = (777 << 8) | 3


def full_packet(token, ltp=2_500_005, depth=None):
    body = struct.pack(">IIIIIIIIIIIIIIII", token, ltp, 75, 2_499_950, 123456, 1000, 2000,
                       2_490_000, 2_510_000, 2_480_000, 2_495_000, 1_767_589_200, 11_000_000,
                       11_100_000, 10_900_000, 1_767_589_201)
    depth = depth or ([(130, 2_500_000 - 5 * k, 3) for k in range(5)] + [(65, 2_500_010 + 5 * k, 2) for k in range(5)])
    for q, p, o in depth:
        body += struct.pack(">IIHxx", q, p, o)
    assert len(body) == 184
    return body


def message(*packets):
    out = struct.pack(">H", len(packets))
    for p in packets:
        out += struct.pack(">H", len(p)) + p
    return out


def test_parse_full_quote_ltp_index_and_heartbeat():
    ltp = struct.pack(">II", NFO_TOKEN, 2_500_005)
    quote = full_packet(NFO_TOKEN)[:44]
    idx = struct.pack(">IIIIIIII", (256265 << 8) | 9, 2_600_000, 2_610_000, 2_590_000, 2_595_000, 2_580_000, 100, 1_767_589_201)
    cds = struct.pack(">II", CDS_TOKEN, 834_512_345)
    ticks = parse_binary(message(full_packet(NFO_TOKEN), quote, ltp, idx, cds))
    full, q, l, ix, c = ticks
    assert full["mode"] == "full" and full["last_price"] == 25_000.05 and full["oi"] == 11_000_000
    assert full["exchange_timestamp"] == 1_767_589_201
    assert full["depth"]["buy"][0] == {"quantity": 130, "price": 25_000.0, "orders": 3}
    assert full["depth"]["sell"][4]["price"] == pytest.approx(25_000.30)
    assert q["mode"] == "quote" and "depth" not in q and q["ohlc"]["high"] == 25_100.0
    assert l == {"instrument_token": NFO_TOKEN, "tradable": True, "last_price": 25_000.05, "mode": "ltp"}
    assert ix["mode"] == "full" and not ix["tradable"] and ix["ohlc"]["close"] == 25_800.0
    assert c["last_price"] == pytest.approx(83.4512345)                    # CDS divisor 1e7
    assert parse_binary(b"\x00") == []                                      # heartbeat


def test_normalize_tick_depth_and_timestamps():
    depth = [(130, 2_500_000, 3), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0)] + [(65, 2_500_010, 2)] + [(0, 0, 0)] * 4
    t = parse_binary(message(full_packet(NFO_TOKEN, depth=depth)))[0]
    ev = normalize_tick(t, {NFO_TOKEN: "NIFTY26JANFUT"}, ts_recv_ns=5)
    assert ev["instrument"] == "NIFTY26JANFUT" and ev["ts_event"] == 1_767_589_201 * 10**9
    assert (ev["bid_px_00"], ev["bid_sz_00"], ev["ask_px_00"]) == (25_000.0, 130.0, 25_000.10)
    assert ev["bid_px_01"] != ev["bid_px_01"]                                # empty level -> NaN
    ltp_only = normalize_tick({"instrument_token": 1, "last_price": 10.0}, ts_recv_ns=7)
    assert ltp_only["ts_event"] == 7 and ltp_only["ts_event_is_local"]


# ===================================================================== ticker reconnects (fake websocket)
class FakeConn:
    def __init__(self, script):
        self.script, self.sent, self.closed = list(script), [], False

    async def send(self, msg):
        self.sent.append(json.loads(msg))

    async def recv(self):
        if not self.script:
            await asyncio.sleep(3600)                                       # silence -> stale timeout
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def close(self):
        self.closed = True


def test_ticker_reconnects_resubscribes_and_detects_stale_feed():
    tick_msg = message(full_packet(NFO_TOKEN))
    conns = [FakeConn([b"\x00", tick_msg, ConnectionError("dropped")]),     # heartbeat, tick, drop
             FakeConn([tick_msg]),                                          # tick, then silence -> stale
             FakeConn([tick_msg])]
    made, delays, got = [], [], []

    async def connect(url):
        assert "token789" in url                                            # token goes in the URL only
        c = conns[len(made)]
        made.append(c)
        return c

    async def fake_sleep(s):
        delays.append(s)

    async def main():
        tk = KiteTicker(CREDS, on_ticks=lambda ts: (got.extend(ts), len(got) >= 3 and tk.stop()),
                        connect=connect, stale_after=0.05, sleep=fake_sleep)
        tk.subscriptions[NFO_TOKEN] = "full"
        await asyncio.wait_for(tk.run(), timeout=5)
        return tk

    tk = asyncio.run(main())
    assert len(got) == 3 and tk.heartbeats == 1 and tk.reconnects == 2
    assert delays == [1, 1]          # backoff resets after every successful connection
    for c in made:                                                          # every connection re-subscribed
        assert c.sent[:2] == [{"a": "subscribe", "v": [NFO_TOKEN]}, {"a": "mode", "v": ["full", [NFO_TOKEN]]}]
    assert all(c.closed for c in made)


def test_ticker_subscription_limits():
    async def main():
        tk = KiteTicker(CREDS, on_ticks=lambda t: None, connect=None or (lambda u: None))
        with pytest.raises(ValueError):
            await tk.subscribe([1], mode="depth20")
        with pytest.raises(ValueError):
            await tk.subscribe(list(range(3001)))
    asyncio.run(main())


# ===================================================================== live broker guard
NIFTY = FuturesContract("NIFTY26JANFUT", "NIFTY", "NFO", None, 65, 0.1, 1.0, "INR")


def test_live_broker_disabled_unless_all_three_switches():
    env_ok = {"FDSB_TRADING_MODE": "LIVE", "FDSB_LIVE_CONFIRM": "I_UNDERSTAND_REAL_MONEY"}
    assert not live_trading_enabled(False, env_ok)
    assert not live_trading_enabled(True, {"FDSB_TRADING_MODE": "LIVE"})
    assert not live_trading_enabled(True, {})
    with pytest.raises(LiveTradingDisabled):
        KiteLiveBroker(rest=None, contracts={}, allow_live=False, environ=env_ok)
    with pytest.raises(LiveTradingDisabled):
        KiteLiveBroker(rest=None, contracts={})                             # default: real environment
    assert live_trading_enabled(True, env_ok)                               # all three -> only then


def test_kite_order_parameter_mapping():
    p = to_kite_params(Order("NIFTY26JANFUT", -1, 2, OrderType.LIMIT, limit_price=25_010.5, tag="mean_rev_exit_long_tag"), NIFTY)
    assert p == {"tradingsymbol": "NIFTY26JANFUT", "exchange": "NFO", "transaction_type": "SELL",
                 "order_type": "LIMIT", "quantity": 130, "product": "NRML", "validity": "DAY",
                 "price": 25_010.5, "tag": "mean_rev_exit_long_t"}   # Kite tags: max 20 chars
    s = to_kite_params(Order("NIFTY26JANFUT", 1, 1, OrderType.STOP, stop_price=25_100), NIFTY)
    assert s["order_type"] == "SL-M" and s["trigger_price"] == 25_100 and s["quantity"] == 65
    with pytest.raises(ValueError):
        to_kite_params(Order("X", 1, 1, OrderType.LIMIT), NIFTY)


def test_ticker_backoff_grows_on_consecutive_connect_failures():
    attempts, delays = [], []

    async def connect(url):
        attempts.append(url)
        if len(attempts) <= 3:
            raise OSError("connection refused")
        return FakeConn([message(full_packet(NFO_TOKEN))])

    async def fake_sleep(s):
        delays.append(s)

    async def main():
        tk = KiteTicker(CREDS, on_ticks=lambda ts: tk.stop(), connect=connect, sleep=fake_sleep,
                        max_reconnect_delay=5)
        await asyncio.wait_for(tk.run(), timeout=5)

    asyncio.run(main())
    assert delays == [1, 2, 4] and len(attempts) == 4


def test_ticker_gives_up_after_max_tries():
    async def connect(url):
        raise OSError("down")

    async def fake_sleep(s):
        pass

    async def main():
        tk = KiteTicker(CREDS, on_ticks=lambda t: None, connect=connect, sleep=fake_sleep, max_reconnect_tries=3)
        await tk.run()

    with pytest.raises(OSError):
        asyncio.run(main())



# ===================================================================== review fixes (regressions)
from fdsb.brokers.kite.rest import OrderStateUnknown  # noqa: E402


@pytest.mark.parametrize("first", [Resp(503, None), Resp(504, None), OSError("reset")])
def test_order_placement_is_never_retried(first):
    """C1: an ambiguous failure on POST /orders must not be retried (duplicate-order risk)."""
    kc, http = client([first, ok({"order_id": "2"})])
    with pytest.raises(OrderStateUnknown) as e:
        kc.place_order("regular", tradingsymbol="X", exchange="NFO", transaction_type="BUY",
                       order_type="MARKET", quantity=65, product="NRML", validity="DAY")
    assert len(http.calls) == 1 and "reconcile" in str(e.value)


def test_cancel_and_modify_not_retried_but_reads_are():
    kc, http = client([Resp(502, None)])
    with pytest.raises(OrderStateUnknown):
        kc.cancel_order("regular", "123")
    assert len(http.calls) == 1
    kc2, http2 = client([Resp(503, None), ok([])])
    assert kc2.orders() == [] and len(http2.calls) == 2              # idempotent GET is retried


def test_continuous_only_for_day_candles():
    kc, _ = client([])
    with pytest.raises(InputException):
        kc.historical(1, "5minute", datetime(2026, 1, 1), datetime(2026, 1, 2), continuous=True)


def test_consumer_errors_do_not_cause_reconnects():
    """M6: a bug in the tick consumer is logged and counted, the connection stays up."""
    tick_msg = message(full_packet(NFO_TOKEN))
    conn = FakeConn([tick_msg, tick_msg, tick_msg])
    seen = []

    async def connect(url):
        return conn

    def consumer(ticks):
        seen.append(1)
        if len(seen) < 3:
            raise KeyError("bug")
        tk.stop()

    async def main():
        await asyncio.wait_for(tk.run(), timeout=5)

    tk = KiteTicker(CREDS, on_ticks=consumer, connect=connect)
    asyncio.run(main())
    assert tk.callback_errors == 2 and tk.reconnects == 0 and len(seen) == 3


def test_malformed_packet_skipped_other_packets_kept():
    bad = struct.pack(">I", NFO_TOKEN) + b"xyz"                     # 7-byte packet: invalid length
    msg = message(bad, full_packet(NFO_TOKEN))
    errors = []
    ticks = parse_binary(msg, errors)
    assert len(ticks) == 1 and ticks[0]["mode"] == "full" and errors == [7]


def test_connections_that_die_immediately_count_towards_max_tries():
    async def connect(url):
        return FakeConn([ConnectionError("closed at once")])

    async def fake_sleep(s):
        pass

    async def main():
        tk = KiteTicker(CREDS, on_ticks=lambda t: None, connect=connect, sleep=fake_sleep, max_reconnect_tries=3)
        await tk.run()

    with pytest.raises(ConnectionError):
        asyncio.run(main())


def test_ticker_reports_status_transitions():
    states = []

    async def connect(url):
        return FakeConn([message(full_packet(NFO_TOKEN)), ConnectionError("drop")]) if not states else \
            FakeConn([message(full_packet(NFO_TOKEN))])

    async def fake_sleep(s):
        pass

    async def main():
        tk = KiteTicker(CREDS, on_ticks=lambda t: (states.count(True) >= 2 and tk.stop()), connect=connect,
                        sleep=fake_sleep, on_status=states.append)
        await asyncio.wait_for(tk.run(), timeout=5)

    asyncio.run(main())
    assert states[:3] == [True, False, True]
