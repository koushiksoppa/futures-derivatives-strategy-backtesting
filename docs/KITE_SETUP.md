# Zerodha Kite Connect Setup

Status: the adapter is **implemented and tested against mocked responses only**. No
credentials were available, so no live connection, historical download or WebSocket session
has been verified. Live order placement is disabled.

## 1. What you need
* A Zerodha account and a Kite Connect app (developers.kite.trade). This is a paid
  subscription; check current pricing there.
* Your app's API key and API secret. Set the redirect URL in the app settings.
* Historical data access is part of Kite Connect; check your plan on the developer console.

## 2. Credentials: environment variables only (Windows PowerShell)
```powershell
$env:KITE_API_KEY    = "<api key>"
$env:KITE_API_SECRET = "<api secret>"      # only needed to create a session
```
Never put these in files tracked by git. `KiteCredentials` reads them from the environment,
and its `repr` shows only `set` / `missing`.

## 3. Daily login (access tokens expire at 6 AM the next day)
```powershell
.\.venv\Scripts\Activate.ps1
python -c "from fdsb.brokers.kite.credentials import KiteCredentials as C; from fdsb.brokers.kite.rest import KiteRestClient as K; print(K(C.from_env(require_token=False)).login_url())"
```
1. Open the printed URL, log in, and copy `request_token` from the redirect URL.
2. Exchange it for an access token and put it straight into the current PowerShell session's
   environment. The SHA-256 checksum is computed for you. The token is captured by PowerShell,
   so it is not shown on screen and is not written to any file:
```powershell
$env:KITE_ACCESS_TOKEN = python -c "from fdsb.brokers.kite.credentials import KiteCredentials as C; from fdsb.brokers.kite.rest import KiteRestClient as K; c=K(C.from_env(require_token=False)); c.generate_session(input('request_token: ')); print(c.creds.access_token)"
```
3. An expired token raises `TokenException` with the message "log in again", raised by any
   REST call that gets HTTP 403. Tokens expire at 6 AM the next day.

## 4. Instrument master and historical candles
```python
from datetime import datetime
from fdsb.brokers.kite.credentials import KiteCredentials
from fdsb.brokers.kite.rest import KiteRestClient
from fdsb.india.instruments import InstrumentMaster, save_snapshot, select_contract
from fdsb.india.data import kite_candles

kc = KiteRestClient(KiteCredentials.from_env())
dump = kc.instruments("NFO")                                  # gzipped CSV, decompressed
save_snapshot(dump, "2026-12-17", "data/raw/kite/instruments")  # immutable raw copy
m = InstrumentMaster.from_dump(dump, "2026-12-17")
sym, why = select_contract(m, "NIFTY", "2026-12-17")
c = m.contract(sym, "2026-12-17")                             # lot size / tick / expiry from Kite
rows = kc.historical(c.instrument_id, "5minute", datetime(2026, 11, 1), datetime(2026, 12, 17), oi=True)
candles = kite_candles(rows, sym, "5minute", expiry=c.expiry, instrument_token=c.instrument_id)
```
* Documented intervals: minute, 3minute, 5minute, 10minute, 15minute, 30minute, 60minute,
  day. `oi=1` appends open interest.
* Rate limits (documented): historical 3 req/s, quote 1 req/s, others 10 req/s. The client
  enforces them per client object (use one client per API key) and retries **reads** on
  429/5xx with backoff.
* **Order calls are never retried.** An ambiguous failure on place, modify or cancel raises
  `OrderStateUnknown`; reconcile with `GET /orders` first. The 400/minute and 5,000/day order
  caps are not enforced here because live placement is disabled.
* `continuous=1` is accepted only for day candles.
* The maximum date range per historical request is **not documented**. The client
  requests conservative chunks (`HISTORICAL_CHUNK_DAYS`). If Kite rejects a range, lower
  `chunk_days`.
* Expired contracts: Kite's `continuous=1` gives day candles across expiries. The project
  prefers per-contract candles plus `build_contract_series`, so the roll stays explicit.

## 5. Live market data (WebSocket)
```python
import asyncio
from fdsb.brokers.kite.ticker import KiteTicker, normalize_tick
tk = KiteTicker(KiteCredentials.from_env(), on_ticks=lambda ticks: print([normalize_tick(t) for t in ticks]))
async def main():
    task = asyncio.create_task(tk.run())
    await tk.connected.wait()
    await tk.subscribe([c.instrument_id], mode="full")        # 5-level depth
    await task
asyncio.run(main())
```
* Up to 3,000 instruments per connection and 3 connections per API key (documented).
* Reconnects use exponential backoff (max 60 s, max 50 tries by default) and re-subscribe
  automatically. A feed silent for `stale_after` seconds forces a reconnect.
* Kite ticks are periodic **snapshots** (5-level aggregated depth = MBP-5), not every
  trade and not order-level (MBO) data.

## 6. Orders
* Paper only: `fdsb.trading.paper.PaperTrader` with `PaperBroker` (see PAPER_TRADING.md).
* `KiteLiveBroker` maps orders to the documented parameters (`tradingsymbol`, `exchange=NFO`,
  `transaction_type`, `order_type` MARKET/LIMIT/SL-M, `quantity` = lots x lot size,
  `product=NRML`, `validity=DAY`, `tag` <= 20 chars). Construction raises
  `LiveTradingDisabled` unless all three hold:
  `allow_live=True` in code, `FDSB_TRADING_MODE=LIVE`, and
  `FDSB_LIVE_CONFIRM=I_UNDERSTAND_REAL_MONEY`. Nothing in this repository sets them.
