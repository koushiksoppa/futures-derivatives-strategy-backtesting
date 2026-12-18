# NSE (India) Integration: NIFTY 50 Futures

## Instrument
* **Primary:** NIFTY 50 index futures (NFO). **Optional:** BANKNIFTY futures (same code with
  `underlying="BANKNIFTY"`).
* Specifications come from the **Kite instrument dump** (`GET /instruments/NFO`), stored as
  dated snapshots (`InstrumentMaster`). `as_of(date)` never looks at a later snapshot.
  Lot size, tick size and expiry are read per trade date. For example, the NIFTY lot size
  changed from 75 to 65 from the January-2026 series, and the test suite covers that
  transition.
* Quantity: P&L = lots x lot_size x Rs 1 x price change (`FuturesContract.multiplier = 1`).
* Expiry weekday and rules change by circular, so expiry dates are always read from the
  dump, never computed.

## Sessions (`fdsb.india.sessions`)
* Normal market 09:15-15:30 IST, Monday-Friday. The trade date is the IST date.
* Holidays and special sessions are **not hard-coded**. Pass the published NSE list
  (`holidays=`) or rely on the absence of data, which is reported, never filled.
* The candle backtester and paper trader flatten intraday positions at a configurable
  clock time (default 15:20 IST).

## Exchange calendar (`fdsb.india.calendar.NSECalendar`)
* Implements the market-independent `ExchangeCalendar` used by the event store and the
  data-quality report; `get_calendar("NSE")` loads a default instance on first use.
* Trade date = IST date. Phases: `regular`, `special`, `closed`.
* Trading day = weekday that is not a holiday, plus special sessions (e.g. Muhurat), which
  replace the normal hours for that day.
* Holidays come from the NSE circular, transcribed to a CSV (`load_holidays_csv`). Without
  it, `holidays_loaded` is False, quality reports list holidays as missing days and the
  default quality gate **fails** unless `require_holidays=False` is passed explicitly.
* Session hours are an effective-dated table. The default holds only 09:15-15:30 IST.
* **F&O pre-open is unsupported** until its hours and start date are verified against an
  NSE circular: a schedule with a `pre_open` window is rejected. Pre-open records in data
  (NSE files mark them `PO`) fall in the `closed` phase and are reported as out of session.

## F&O contract master (`fdsb.india.contracts.NSEContractMaster`)
* Built on the dated instrument snapshots: FUT, CE and PE rows become exchange-independent
  `ContractId`s (e.g. `NSE:NFO:NIFTY:OPT:2026-12-29:26000:CE`); index rows become
  `NSE:IDX:<name>:IDX`; other rows are skipped and counted.
* `spec(contract, date)` returns lot size and tick size from the latest snapshot on or before
  the date, with the snapshot date as its source.
* `registry()` maps Kite instrument tokens and NSE exchange tokens to contracts from the
  first snapshot listing them until expiry, so a token reused after expiry resolves to the new
  contract.
* `expiries` and `chain` (CE and PE per strike; a missing leg stays missing) read only what
  is listed.
* `classify_expiries` marks the last listed expiry of a calendar month `monthly_inferred`
  with `basis="inferred"`, `verified=False`. Passing authoritative exchange contract data
  (`authoritative={expiry: "weekly"|"monthly"}`) sets `basis="authoritative"` and shows in
  `inference_agrees` where the inference was wrong.
* Underlying names: no implicit mapping. `UnderlyingAliases` (explicit records or a CSV with
  `exchange,native,canonical`) maps e.g. Kite's index `NIFTY 50` to `NIFTY`; the exchange
  spelling stays in `native_underlying` / `native_symbol`.

## Historical order and trade data
NSE Data & Analytics F&O files are parsed by `fdsb.india.nse_hist`; formats, validation and
findings on NSE's official sample are in [NSE_HISTORICAL_DATA.md](NSE_HISTORICAL_DATA.md).

## Contract selection and rollover
* `select_contract(master, "NIFTY", date, roll_days_before_expiry=3)` returns the nearest
  expiry at least N days away, plus the reason. `roll_schedule` applies it per trade date.
* `build_contract_series(per_contract_candles, schedule)` keeps each contract's **raw**
  prices for execution. It adds `signal_close`, back-adjusted (or ratio-adjusted) for
  indicators, and `next_close` on roll bars. The backtester rolls at the close of the roll
  bar using both contracts' real prices, with costs on both legs. Expiries are never silently
  merged. Tests cover the adjustment arithmetic and the missing-roll-price error.

## Data sources
| Source | Content | Status |
|---|---|---|
| Kite historical API | per-contract OHLCV + OI, minute to day | implemented, mocked tests; **needs your credentials** |
| Kite WebSocket | LTP / quote / full (5-level depth, OI) | implemented, mocked tests; **needs your credentials** |
| NSE F&O data you obtain legally | CSV -> `make_candles` | supported via the unified candle format |
| Yahoo `^NSEI` daily, `NIFTYBEES.NS` 5-minute | real public **proxies** (no basis, expiry or OI) | used for the current reports, labelled "proxy" |
| `synthetic_kite_ticks` | synthetic Kite-shaped ticks | paper-trading tests and demo only, labelled synthetic |

## Unified candle format (`fdsb.trading.candles`)
`ts_event` (bar start, ns UTC), `instrument`, `exchange`, `expiry`, `interval`,
OHLC, `volume`, `oi`, `bid/ask px/sz`, `trade px/sz` (NaN when absent), `source`,
`data_quality` flags, `synthetic`. `validate_candles` reports invalid timestamps,
duplicates, out-of-order rows, OHLC inconsistencies, non-positive prices, negative
volume/OI, out-of-session bars and missing intraday bars. Nothing is repaired or invented.

## Costs (`fdsb.trading.costs.ZerodhaFuturesCharges`)
Defaults transcribed from zerodha.com/charges on 2026-12-17 (equity futures):
* brokerage min(0.03%, Rs 20) per order;
* STT 0.05% on the sell side;
* NSE transaction charge 0.00183%;
* SEBI Rs 10/crore;
* stamp 0.002% on the buy side;
* IPFT Rs 0.01/crore;
* GST 18% on brokerage + SEBI + transaction charges.

Every rate is a dataclass field, so override it instead of editing code. The ETF study uses
the equity-intraday preset (`ZERODHA_EQUITY_INTRADAY`).
