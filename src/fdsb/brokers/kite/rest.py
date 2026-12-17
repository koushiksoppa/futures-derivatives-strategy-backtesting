"""Kite Connect v3 REST client (thin, dependency-light, mock-friendly).

Implemented strictly from https://kite.trade/docs/connect/v3/ :

* Base URL ``https://api.kite.trade``; headers ``X-Kite-Version: 3`` and
  ``Authorization: token api_key:access_token``.
* Login: ``https://kite.zerodha.com/connect/login?v=3&api_key=...`` ->
  ``request_token``; ``POST /session/token`` with api_key, request_token and
  checksum = SHA-256(api_key + request_token + api_secret). Access tokens
  expire at 6 AM the next day. ``DELETE /session/token`` logs out.
* ``GET /instruments/:exchange``: gzipped CSV dump (regenerated daily).
* ``GET /instruments/historical/:instrument_token/:interval`` with
  ``from``/``to`` (``yyyy-mm-dd hh:mm:ss``), ``continuous`` and ``oi`` (0/1).
  Intervals: minute, 3minute, 5minute, 10minute, 15minute, 30minute,
  60minute, day.
* ``GET /quote`` (<= 500 instruments).
* Orders: ``POST /orders/:variety``, ``PUT``/``DELETE /orders/:variety/:order_id``,
  ``GET /orders``, ``GET /orders/:order_id``.
* Errors: JSON ``{"status": "error", "message", "error_type"}``;
  TokenException (403) means the session expired.
* Rate limits: quote 1 req/s, historical 3 req/s, orders and others 10 req/s.

Not documented by Kite and therefore *configurable assumptions*: the maximum
date range per historical request (``HISTORICAL_CHUNK_DAYS`` defaults are
deliberately conservative; a range error is surfaced as InputException).

Retries: only idempotent reads are retried (network errors, 429, 502/503/504).
Order placement / modification / cancellation and session creation are
NEVER retried: after an ambiguous failure the order may or may not exist at
the exchange, so ``OrderStateUnknown`` is raised and the caller must
reconcile with ``GET /orders`` before doing anything else.

Rate limits are enforced per client object (one client per API key is
assumed); the per-day/per-minute order caps are not enforced here because
live order placement is disabled in this project.

Credentials are never logged, printed or included in exception messages.
"""

from __future__ import annotations

import gzip
import hashlib
import logging
import time
from datetime import datetime, timedelta

from fdsb.brokers.kite.credentials import KiteCredentials

log = logging.getLogger(__name__)

API_ROOT = "https://api.kite.trade"
LOGIN_URL = "https://kite.zerodha.com/connect/login?v=3&api_key={api_key}"
INTERVALS = ("minute", "3minute", "5minute", "10minute", "15minute", "30minute", "60minute", "day")
HISTORICAL_CHUNK_DAYS = {"minute": 30, "3minute": 60, "5minute": 60, "10minute": 60, "15minute": 120,
                         "30minute": 120, "60minute": 300, "day": 1800}
RATE_LIMITS = {"quote": 1.0, "historical": 3.0, "orders": 10.0, "other": 10.0}   # requests / second
RETRY_STATUS = {429, 502, 503, 504}


# ------------------------------------------------------------------ exceptions
class KiteError(Exception):
    def __init__(self, message, error_type="GeneralException", status=None):
        super().__init__(message)
        self.error_type, self.status = error_type, status


class TokenException(KiteError):
    """Session expired or invalid: log in again (tokens expire at 6 AM the next day)."""


class InputException(KiteError):
    pass


class OrderException(KiteError):
    pass


class NetworkException(KiteError):
    pass


class RateLimitException(KiteError):
    pass


class OrderStateUnknown(NetworkException):
    """A non-idempotent call failed ambiguously: reconcile with GET /orders before retrying."""


_ERRORS = {"TokenException": TokenException, "InputException": InputException,
           "OrderException": OrderException, "NetworkException": NetworkException}


class RateLimiter:
    """Minimum spacing between calls of one category (deterministic, injectable clock)."""

    def __init__(self, per_second, clock=time.monotonic, sleep=time.sleep):
        self.interval = 1.0 / per_second
        self.clock, self.sleep = clock, sleep
        self.last = None

    def wait(self):
        now = self.clock()
        if self.last is not None and now - self.last < self.interval:
            self.sleep(self.interval - (now - self.last))
            now = self.clock()
        self.last = now


class KiteRestClient:
    def __init__(self, credentials: KiteCredentials, session=None, timeout=10.0, max_retries=3,
                 clock=time.monotonic, sleep=time.sleep):
        if session is None:
            import requests
            session = requests.Session()
        self.creds = credentials
        self.http = session
        self.timeout, self.max_retries, self.sleep = timeout, max_retries, sleep
        self.limiters = {k: RateLimiter(v, clock, sleep) for k, v in RATE_LIMITS.items()}

    # ------------------------------------------------------------------ plumbing
    def _headers(self):
        h = {"X-Kite-Version": "3"}
        if self.creds.access_token:
            h["Authorization"] = f"token {self.creds.api_key}:{self.creds.access_token}"
        return h

    def _request(self, method, path, category="other", params=None, data=None, raw=False, idempotent=True):
        url = API_ROOT + path
        retries = self.max_retries if idempotent else 0
        for attempt in range(retries + 1):
            self.limiters[category].wait()
            try:
                resp = self.http.request(method, url, params=params, data=data, headers=self._headers(),
                                         timeout=self.timeout)
            except (ConnectionError, TimeoutError, OSError) as exc:
                if not idempotent:
                    raise OrderStateUnknown(f"{method} {path} failed ({type(exc).__name__}); the request may "
                                            "have reached Kite - reconcile with GET /orders before retrying") from None
                if attempt == retries:
                    raise NetworkException(f"network error calling {method} {path}: {type(exc).__name__}") from None
                self.sleep(2 ** attempt)
                continue
            if not idempotent and resp.status_code in (502, 503, 504):
                raise OrderStateUnknown(f"{method} {path} returned HTTP {resp.status_code}; the request may have "
                                        "reached Kite - reconcile with GET /orders before retrying",
                                        status=resp.status_code)
            if resp.status_code in RETRY_STATUS and attempt < retries:
                log.warning("kite %s %s -> HTTP %s, retrying", method, path, resp.status_code)
                self.sleep(2 ** attempt)
                continue
            if raw and resp.status_code == 200:
                return resp.content
            try:
                body = resp.json()
            except ValueError:
                raise KiteError(f"non-JSON response from {path} (HTTP {resp.status_code})",
                                status=resp.status_code) from None
            if resp.status_code == 200 and body.get("status") == "success":
                return body.get("data")
            etype = body.get("error_type", "GeneralException")
            msg = body.get("message", "unknown error")
            if resp.status_code == 403 or etype == "TokenException":
                raise TokenException("Kite session expired or invalid - log in again and set "
                                     "KITE_ACCESS_TOKEN (tokens expire at 6 AM the next day). "
                                     f"Kite says: {msg}", "TokenException", resp.status_code)
            if resp.status_code == 429:
                raise RateLimitException(msg, etype, 429)
            raise _ERRORS.get(etype, KiteError)(msg, etype, resp.status_code)
        raise NetworkException(f"giving up on {method} {path}")

    # ------------------------------------------------------------------ session
    def login_url(self) -> str:
        return LOGIN_URL.format(api_key=self.creds.api_key)

    def generate_session(self, request_token: str) -> dict:
        """Exchange a request_token for an access_token (needs KITE_API_SECRET).

        The returned dict contains the access token; store it in the
        KITE_ACCESS_TOKEN environment variable - never in source or logs.
        """
        if not self.creds.api_secret:
            raise TokenException("KITE_API_SECRET is required to create a session")
        checksum = hashlib.sha256(
            (self.creds.api_key + request_token + self.creds.api_secret).encode()).hexdigest()
        data = self._request("POST", "/session/token", idempotent=False,
                             data={"api_key": self.creds.api_key, "request_token": request_token,
                                   "checksum": checksum})
        self.creds = self.creds.with_access_token(data["access_token"])
        return data

    def invalidate_session(self):
        return self._request("DELETE", "/session/token",
                             params={"api_key": self.creds.api_key, "access_token": self.creds.access_token})

    # ------------------------------------------------------------------ data
    def instruments(self, exchange="NFO") -> bytes:
        body = self._request("GET", f"/instruments/{exchange}", raw=True)
        return gzip.decompress(body) if body[:2] == b"\x1f\x8b" else body

    def historical(self, instrument_token: int, interval: str, start: datetime, end: datetime,
                   oi=True, continuous=False, chunk_days=None) -> list:
        """Candles [ts, o, h, l, c, v(, oi)] for [start, end], fetched in date chunks,
        de-duplicated on timestamp and sorted. Missing records are not filled."""
        if interval not in INTERVALS:
            raise InputException(f"unsupported interval {interval!r}; Kite supports {INTERVALS}")
        if continuous and interval != "day":
            raise InputException("continuous=1 is only supported for day candles")
        step = timedelta(days=chunk_days or HISTORICAL_CHUNK_DAYS[interval])
        rows, cur = {}, start
        while cur <= end:
            stop = min(cur + step, end)
            data = self._request("GET", f"/instruments/historical/{int(instrument_token)}/{interval}",
                                 category="historical",
                                 params={"from": cur.strftime("%Y-%m-%d %H:%M:%S"),
                                         "to": stop.strftime("%Y-%m-%d %H:%M:%S"),
                                         "continuous": int(continuous), "oi": int(oi)})
            for c in (data or {}).get("candles", []):
                rows[c[0]] = c
            cur = stop + timedelta(seconds=1)
        return [rows[k] for k in sorted(rows)]

    def quote(self, instruments: list[str]) -> dict:
        if len(instruments) > 500:
            raise InputException("Kite /quote accepts at most 500 instruments per request")
        return self._request("GET", "/quote", category="quote", params={"i": instruments})

    # ------------------------------------------------------------------ orders (used only by KiteLiveBroker)
    def place_order(self, variety: str, **params) -> str:
        return self._request("POST", f"/orders/{variety}", category="orders", data=params,
                             idempotent=False)["order_id"]

    def modify_order(self, variety: str, order_id: str, **params) -> str:
        return self._request("PUT", f"/orders/{variety}/{order_id}", category="orders", data=params,
                             idempotent=False)["order_id"]

    def cancel_order(self, variety: str, order_id: str) -> str:
        return self._request("DELETE", f"/orders/{variety}/{order_id}", category="orders",
                             idempotent=False)["order_id"]

    def orders(self) -> list:
        return self._request("GET", "/orders")

    def order_history(self, order_id: str) -> list:
        return self._request("GET", f"/orders/{order_id}")
