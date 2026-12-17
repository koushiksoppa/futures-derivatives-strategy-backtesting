# CME Integration: E-mini S&P 500 (ES) via Databento GLBX.MDP3

Full field mapping, licensing and storage: [DATA_PROVENANCE.md](DATA_PROVENANCE.md).
Engine internals: [TICK_ENGINE.md](TICK_ENGINE.md).

## Status
* Loader for mbp-10, trades, mbo, definition, statistics, status: implemented.
* Verified on Databento's **public sample records only** (ESH1, 2020-12-28, 4 records per
  schema) plus hand-built fixtures. **No licensed ES dataset has been ingested.** Nothing here
  is a real-market tick validation.

## What is handled
| Topic | Implementation |
|---|---|
| Timestamps | `ts_event` (matching engine), `ts_recv` (capture, monotonic per instrument, default replay clock), `ts_exch_send` |
| Sequence | `venue_sequence` (channel-level: jumps are normal, regressions are reported); file order kept for ties |
| Symbology | dated `instrument_id -> raw_symbol` map (ids can be re-used across days) |
| Contracts | `InstrumentRegistry` from definitions: tick 0.25, multiplier 50 (from `unit_of_measure_qty`), expiry, activation, outright vs spread |
| Sessions | CME trade date (17:00 CT roll), RTH / ETH / maintenance, DST-aware; holidays and halts from STATUS records |
| Packet completeness | `F_LAST`: no matching or decisions on half-applied multi-record events |
| Book events | CLEAR empties the book; one-sided books kept and counted |
| L3 semantics | Trade and Fill records do **not** change the book (no double counting); size-down Modify keeps priority; anomalies counted |
| Snapshots | `F_SNAPSHOT` books are flagged `snapshot_book` until the first live update; no decisions or fills on them |
| Quality | `F_MAYBE_BAD_BOOK` -> stale until CLEAR; `F_BAD_TS_RECV` counted; quote-age staleness; trades outside the real-only BBO counted (implied liquidity) |
| Separation | real data under `data/normalized/real/`, never committed; engine rejects mixed classes |

## Free cost quotation
`scripts/quote_databento_cost.py` (metadata endpoints only; see DATA_PROVENANCE.md §8).

## Not handled / unverified
* Trade busts and corrections: representation not documented; to verify on real data.
* Aggressor side on MBP-10 trade records: to confirm on real data.
* Implied liquidity: MBP-10 is real orders only, so fills against implied prices are not
  simulated.
* Queue-position-aware fills: the L3 book tracks queue position, but the engine does not use
  it yet.
