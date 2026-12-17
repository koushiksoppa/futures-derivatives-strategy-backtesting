# Data Provenance, Licensing and Real Tick-Data Integration

## 1. Data inventory and classification

| Data | Source | Class | In git? | Licence / terms |
|---|---|---|---|---|
| Daily futures OHLCV, S&P 500, VIX (`data/raw/*.csv`) | Yahoo Finance via `yfinance` | real, public | yes | Yahoo terms of use; research snapshot |
| Synthetic tick events (`data/synthetic/`, `data/normalized/synthetic/`) | `fdsb.microstructure.generate_ticks` | **synthetic** | no (reproducible) | project code (MIT) |
| ES tick data, CME Globex MDP 3.0 via Databento (`data/raw/databento/`, `data/normalized/real/`) | user's own Databento account | **real, licensed** | **never** | Databento terms + CME Group market-data policies |
| NIFTY 50 index daily, NIFTYBEES ETF 5-min, ES=F 5-min (`data/raw/yahoo/*.csv`) | Yahoo Finance via `yfinance` (`fdsb.india.data.download_yahoo_proxy`) | real, public **proxy** | yes (public snapshot) | Yahoo terms of use; labelled "not a futures contract" |
| NIFTY / BANKNIFTY futures candles, instrument dumps, live ticks (`data/raw/kite/`) | user's own Kite Connect account | real, licensed to the user | **never** | Zerodha / NSE terms; none downloaded yet (no credentials) |
| Synthetic Kite-format ticks (`fdsb.trading.replay`) | documented generator | **synthetic** | no (reproducible) | paper-trading demo and tests only |
| Databento sample fixtures (`tests/fixtures/databento/`) | `databento-python` test data, fetched by `scripts/fetch_databento_samples.py` | real (tiny sample) | **never** | Apache-2.0 repository; ES records for 2020-12-28 |

**Status (Phase 1):** no licensed ES dataset has been purchased or ingested. The
integration is verified only for *format compatibility*, using the public sample
fixtures (4 records per schema). Nothing in this repository is a real-market
validation of a strategy yet.

## 2. Licensing limitations

* Databento historical data is licensed to the account holder. CME Group market data is
  subject to CME's information policies. Neither permits redistributing raw or
  record-level normalised data.
* Therefore `data/raw/databento/`, `data/normalized/`, `data/manifests/`,
  `tests/fixtures/databento/`, `*.dbn` and `*.dbn.zst` are git-ignored. Only code,
  documentation and **aggregate** results (statistics, charts) may be committed. Check the
  current Databento and CME terms for your use case before publishing derived tick-level
  output.
* API keys are read only from `DATABENTO_API_KEY` (by `scripts/quote_databento_cost.py`).
  They are never stored, printed or logged. The loader (`fdsb.tick.databento`) reads local
  files and never contacts the API.

## 3. Strict separation of real and synthetic data

* Every event row carries `synthetic` (bool) and `source` (provenance string).
* `TickDataStore.write()` stores a frame under `normalized/real/...` only if all rows are
  `synthetic=False`, and under `normalized/synthetic/...` only if all rows are `True`.
  Reads re-check the label.
* `TickBacktester` refuses an event stream that mixes both classes.
* Reports state their data class in the first paragraph.

## 4. Storage layout

```
data/raw/databento/GLBX.MDP3/<schema>/<file>.dbn.zst          vendor files, never modified
data/normalized/real/glbx_mdp3/<schema>/trade_date=YYYY-MM-DD/instrument=ESH6/*.parquet
data/manifests/real/glbx_mdp3/<schema>/<file>.json            sha256, request metadata, licence note
data/normalized/synthetic/...                                 generated data only
```

Partitions use the **CME trade date** (America/Chicago; activity after 17:00 CT belongs to
the next trade date) and the individual contract symbol. DuckDB can query months of data
with partition pruning:

```sql
SELECT trade_date, count(*) FROM read_parquet('data/normalized/real/glbx_mdp3/mbp-10/**/*.parquet',
                                              hive_partitioning = true)
WHERE instrument = 'ESH6' GROUP BY 1 ORDER BY 1;
```

## 5. Databento -> fdsb field mapping (implemented in `fdsb/tick/databento.py`)

| Databento | fdsb | Notes |
|---|---|---|
| `ts_event` | `ts_event` | matching-engine time, int64 ns |
| `ts_recv` | `ts_recv` | capture time; monotonic per instrument; default replay clock (`clock="ts_recv"`) |
| `ts_recv - ts_in_delta` | `ts_exch_send` | -1 when the schema has no `ts_in_delta` (status) |
| `sequence` | `venue_sequence` | CME **channel** sequence; jumps within one instrument are normal |
| file order | `sequence` | tie-breaker; identical timestamps keep vendor order |
| `instrument_id` + dated mappings | `instrument_id`, `instrument` | ids can be re-used on different days -> `SymbologyMap` |
| `publisher_id`, `rtype` | same | provenance |
| `flags` | `flags`, `is_last`, `is_snapshot`, `bad_ts_recv`, `maybe_bad_book` | F_LAST=128, F_SNAPSHOT=32, F_BAD_TS_RECV=8, F_MAYBE_BAD_BOOK=4 |
| MBP `action` A/C/M | `event_type=QUOTE`, `book_action/side/depth` | row holds the book *after* the update |
| MBP `action` T | `event_type=TRADE`, `trade_px/sz`, `aggressor` (B=+1, A=-1, N=0) | engine trade stream |
| MBP `action` R | `event_type=CLEAR` | book emptied |
| `bid/ask_px/sz/ct_00..09` | same names | price / 1e9 (exact tick values); `UNDEF_PRICE` -> NaN |
| trades schema | TRADE rows with `stream="trades"` | **reconciliation only** (`reconcile_trades`); MBP-10 already contains every trade |
| definition | instrument table | `tick_size`=min_price_increment, `multiplier`=unit_of_measure_qty, `expiration_ns`, `activation_ns`, `instrument_class` (F outright / S spread) |
| statistics | statistics table | `stat_name`, `price`, `quantity` (NA if unused), `is_deletion` (corrections) |
| status | `event_type=STATUS` | `is_trading`, `is_quoting`, `status_action_name`, `status_reason`, `trading_event` |
| MBO | L3 messages -> `book.mbo_to_mbp` | T and F do not change the book (CME sends the book change separately) |

Gotchas found while implementing: pandas `DataFrame.flags` / `.size` shadow the DBN
columns (always use `df["flags"]`); `contract_multiplier` in ES definitions is an
undefined sentinel, so `unit_of_measure_qty` is the multiplier; `DBNStore.from_file` keeps
the file handle open (the loader reads bytes instead); multiplying by 1e-9 gives
3702.2500000000005, so prices are divided by 1e9.

## 6. Data-quality checks

`validation.validate_events(order_by="ts_recv", allow_one_sided=True)` reports:
* out-of-order rows, exact duplicates
* crossed, locked, non-positive, negative-size and non-monotone books
* both-sides-empty QUOTE rows (one-sided books are kept but counted)
* CLEAR / STATUS / snapshot / bad-ts_recv / maybe-bad-book counts
* venue-sequence regressions (suspicious) and jumps (informational)
* timestamp gaps

`validation.flag_stale_quotes` marks, without deleting, rows where the book should not
be trusted: `not_trading` (STATUS), `snapshot_book`, `after_bad_book` (until a CLEAR), and
`quote_age` (a trade prints while the latest book update is older than N s). It also counts
trades outside the reconstructed BBO; on CME these can be legitimate implied-liquidity
trades, which MBP-10 (real orders only) does not show, so they are not flagged.

The engine (`clock="ts_recv"`, `gate_packets=True`) never matches orders or calls the
strategy on a half-applied multi-record event (F_LAST). It empties the book on CLEAR and
rejects orders (`reject_reason`) while not trading, on stale books, or with no book.

## 7. Sessions and contract expiry

`fdsb.tick.sessions`: CME trade date (17:00 CT roll), and phases `rth` (08:30-15:00 CT),
`eth`, `maintenance` (16:00-17:00 CT), DST-aware. Holidays, early closes and historical
schedule changes are **not** inferred from the clock. The status schema is the source of
truth; for example, the public 2020 sample shows the former 15:15-15:30 CT pause.

`fdsb.tick.instruments`: dated `InstrumentRegistry` (expiry, activation, tick, multiplier
per contract), `SymbologyMap`, and `select_front_month`, an explicit rule that is always
returned with its reason. Contracts are never spliced or back-adjusted.

## 8. Reproducible cost-quotation procedure (free)

Databento documents `metadata.get_record_count`, `get_billable_size` and `get_cost` as free.
The script below uses only those endpoints and cannot request data.

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements-databento.txt   # after pip install -e .
$env:DATABENTO_API_KEY = "<your key>"        # in your own terminal only
python scripts/quote_databento_cost.py --symbols ESZ6 --start 2026-11-30 --end 2026-12-05 --csv quote_5_sessions.csv
python scripts/quote_databento_cost.py --symbols ESZ6 --start 2026-10-26 --end 2026-12-05 --csv quote_30_sessions.csv
Remove-Item Env:DATABENTO_API_KEY
```

* `--end` is exclusive; date ranges are UTC calendar days. Five trading sessions need a
  window covering five CME trade dates (Sunday evening belongs to Monday).
* Default schemas: mbp-10, trades, definition, statistics, status. Add `--schemas mbo` for
  the later queue-position extension.
* Quote individual contracts (`ESZ6`, `ESH7`), not `ES.FUT`, which also includes calendar
  spreads and back months.

## 9. Ingestion procedure (Phase 2, after purchase is approved)

```python
from fdsb.tick import databento as dbn
from fdsb.tick.storage import TickDataStore
store = TickDataStore()
for f in sorted(Path("data/raw/databento/GLBX.MDP3").rglob("*.dbn.zst")):
    dbn.ingest_file(f, store)                    # normalised Parquet + manifest, real class only
```
