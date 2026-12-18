# Multi-Market Derivatives Research & Backtesting Platform

**Event-level market data infrastructure and backtesting for CME futures and NSE F&O, in Python.**

A research platform that takes exchange and vendor market data from raw delivered files to
validated, labelled, chronologically replayable events: contract identity across exchanges,
exchange-aware storage, data-quality gates, provenance on every row, multi-source replay and
order-book reconstruction from NSE's historical order and trade files - and a multi-instrument
execution engine that backtests strategies across futures and options contracts, each against
its own book, with a multi-leg options strategy layer (payoffs, Greeks, risk, settlement and
leg-by-leg execution) on top. CME futures and options studies run on the same engine core, and
their outputs are protected by bit-for-bit regression tests.

![Python](https://img.shields.io/badge/python-3.11-blue)
![Tests](https://img.shields.io/badge/tests-356%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

**Docs:** [Options strategies](docs/OPTIONS_STRATEGIES.md) · [Execution engine](docs/EXECUTION_ENGINE.md) · [Event data](docs/EVENT_DATA.md) · [NSE historical data](docs/NSE_HISTORICAL_DATA.md) ·
[NSE integration](docs/NSE_INTEGRATION.md) · [CME integration](docs/CME_INTEGRATION.md) ·
[Tick engine](docs/TICK_ENGINE.md) · [Data provenance](docs/DATA_PROVENANCE.md) ·
[Architecture](docs/ARCHITECTURE.md) · [Testing](docs/TESTING.md) ·
[Known limitations](docs/KNOWN_LIMITATIONS.md)

---

## Contents

- [Key capabilities](#key-capabilities)
- [Architecture](#architecture)
- [Data labels: actual, synthetic, fixture, reconstructed](#data-labels-actual-synthetic-fixture-reconstructed)
- [Multi-market event data](#multi-market-event-data)
- [NSE historical F&O order and trade ingestion](#nse-historical-fo-order-and-trade-ingestion)
- [Chronological multi-source replay](#chronological-multi-source-replay)
- [NSE order-book reconstruction](#nse-order-book-reconstruction)
- [Multi-instrument execution engine](#multi-instrument-execution-engine)
- [Multi-leg options strategies](#multi-leg-options-strategies)
- [Risk engine: simulation, volatility, VaR and stress](#risk-engine-simulation-volatility-var-and-stress)
- [CME compatibility and regression protection](#cme-compatibility-and-regression-protection)
- [Supported data formats](#supported-data-formats)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Testing](#testing)
- [Research studies](#research-studies)
- [Limitations](#limitations)
- [Project structure](#project-structure)

---

## Key capabilities

| Area | What it does |
|---|---|
| **Event data model** | One schema for trades, quotes (any depth, with order counts) and order-level messages, with exchange, contract identity, data class, granularity and provenance on every row |
| **Contract identity** | Exchange-independent keys for futures and CE / PE options (`NSE:NFO:NIFTY:OPT:2026-12-29:26000:CE`), decimal strikes, dated token mapping that survives token reuse after expiry |
| **NSE F&O ingestion** | Parser for NSE Data & Analytics historical order and trade files, built from the official specification (v1.19) and verified on NSE's official sample (600,000 records) |
| **Provider adapters** | NSE historical files, Databento (CME), explicit-schema vendor CSV, Kite WebSocket captures - one ingestion path, raw files preserved byte-for-byte |
| **Exchange-aware storage** | Parquet partitioned by data class, exchange, dataset, exchange trade date and underlying; DuckDB queries |
| **Data quality** | Per-contract report and gate: duplicates, ordering, timestamp integrity, sequence gaps, session coverage, missing days, stale quotes, invalid books |
| **Replay** | Bounded-memory chronological merge of any number of sources with deterministic tie-breaking and integrity checks |
| **Order-book reconstruction** | Per-contract L3 books from NSE order + trade files, 5-level snapshots with order counts, inferred trade aggressor |
| **Multi-instrument execution** | One book matcher per contract (futures and CE / PE options), strict order routing, contract-specific tick and lot sizes, costs and position limits, one portfolio |
| **Options strategies** | 14 multi-leg builders (spreads, straddles, strangles, iron condor, butterfly), exact max profit / loss and breakevens, P&L diagrams, combined Greeks, scenario P&L, labelled margin approximation, contract-specific settlement |
| **Risk engine** | Accounting reconciliation of every run, P / Q path generation (correlated GBM, historical bootstrap), Monte Carlo pricing, EWMA / GARCH(1,1) volatility, historical / parametric / delta-normal / full-revaluation VaR and ES, Kupiec and Christoffersen backtests, stress and tail analysis |
| **Execution mechanics** | Market, limit and IOC orders, cancels, partial fills, depth limits, latency stages, slippage, stale-book and halt rejection; every assumption explicit and reported |
| **Research** | CME / NSE futures and options studies, Black-76 Greeks, Monte Carlo, block bootstrap, chronological train / validation / test evaluation |
| **Regression safety** | Golden bit-for-bit tests of the tick engine and byte-identical regeneration of all nine report pipelines |

---

## Architecture

```mermaid
flowchart LR
    subgraph Sources["Delivered data (raw files)"]
        NSE["NSE Data #amp; Analytics<br/>F#amp;O orders / trades"]
        DBN["Databento DBN<br/>CME GLBX.MDP3"]
        CSV["Vendor CSV exports"]
        KITE["Kite WebSocket<br/>captures"]
    end

    subgraph Ingest["Provider adapters"]
        RAW["Raw store<br/>byte-exact, SHA-256, read-only"]
        NORM["Normalise + validate<br/>records"]
        LABEL["Label rows<br/>class, granularity,<br/>contract identity, provenance"]
    end

    subgraph Core["Market-independent event layer"]
        CAL["Exchange calendars<br/>CME / NSE"]
        STORE[("Event store<br/>Parquet + DuckDB")]
        QA["Data-quality<br/>report + gate"]
        REPLAY["Chronological<br/>multi-source replay"]
    end

    subgraph Use["Research and execution"]
        BOOK["NSE order-book<br/>reconstruction"]
        ENGINE["Multi-instrument<br/>execution engine"]
        MATCH["Book matcher<br/>per contract"]
        STUDY["Features, studies,<br/>reports"]
    end

    NSE & DBN & CSV & KITE --> RAW --> NORM --> LABEL --> STORE
    CAL --> STORE
    STORE --> QA --> REPLAY
    REPLAY --> BOOK --> STORE
    REPLAY --> ENGINE
    MATCH --- ENGINE
    ENGINE --> STUDY
```

* **Markets are modules, not branches in shared code.** `fdsb.events` knows nothing about NSE
  or CME; `fdsb.india` and `fdsb.tick` provide calendars, contract masters and adapters. The
  event core never imports market or broker code (tested).
* **No broker dependency.** Historical research installs and runs without broker SDKs or
  network clients; the Kite adapter is an optional extra.
* **Nothing is guessed silently.** Ambiguous exchange semantics are explicit parameters,
  unverified layouts are opt-in, and anomalies are counted and reported, never repaired.

---

## Data labels: actual, synthetic, fixture, reconstructed

Every event frame carries exactly **one data class** and **one granularity**, enforced on
write and re-checked on read.

| Data class | Meaning |
|---|---|
| `actual` | Recorded market data from a licensed or published source; its raw file is preserved and hashed |
| `synthetic` | Generated by a model or simulator; never presented as market data |
| `fixture` | Test-only records: hand-built, or vendor / exchange **sample** files (e.g. NSE's official sample) |
| `reconstructed` | Derived deterministically from `actual` events, e.g. order books rebuilt from order messages |

| Granularity | One row is |
|---|---|
| `order_level` | an order message (entry / modify / cancel) |
| `trade_tick` | a trade print |
| `l1_tick` | a change of the book (top of book or price levels) |
| `depth_snapshot` | a periodic or conflated snapshot - **not** exchange-level tick data |

Rules enforced in code: there is no candle granularity and OHLC frames are rejected (candles
are never turned into ticks); Kite data can only be `depth_snapshot`; `actual` data must name
its preserved raw files; `reconstructed` data must name its parents; classes never mix in a
frame, a file or a store directory.

---

## Multi-market event data

**Contract identity** (`fdsb.events.contracts`). A contract is named by what it is - exchange,
segment, underlying, kind, expiry, strike, CE/PE - never by a vendor token. A dated
`ContractRegistry` maps tokens to contracts only within their validity window, so NSE's token
reuse after expiry resolves correctly. `UnderlyingAliases` maps vendor spellings explicitly
(e.g. Kite's index `NIFTY 50` -> `NIFTY`) and keeps the original name.

**NSE contract master** (`fdsb.india.contracts`). FUT / CE / PE contracts from dated
instrument snapshots; lot and tick size looked up as of the date (never from a later
snapshot); option chains; listed expiries, with weekly / monthly classification labelled as
*inferred* unless authoritative contract data is supplied.

**Exchange calendars.** CME keeps its existing session logic (17:00 CT trade-date roll). The
NSE calendar uses IST trade dates, a published holiday list, special sessions and
effective-dated hours. F&O pre-open is deliberately unsupported until verified.

**Event store** (`fdsb.events.store`).

```
data/events/<data_class>/exchange=<EX>/dataset=<dataset>/trade_date=YYYY-MM-DD/
    underlying=<UNDERLYING>/part-<provenance id>.parquet   (+ .provenance.json)
```

Trade dates come from each row's exchange calendar; a day's option chain is one file sorted by
contract and time; writes are atomic; re-ingesting the same raw file is detected; DuckDB SQL
runs over a view of the selected files.

**Data quality and provenance** (`fdsb.events.quality`, `fdsb.events.provenance`). The
per-contract quality report covers duplicates, out-of-order rows, bad timestamps, capture
before exchange time, sequence regressions and jumps, events outside the session, trading
days without events, session coverage and in-session gaps, stale quotes and invalid books.
`gate()` fails on any breached threshold - by default also when an exchange's holiday list is
missing, because a missing day cannot then be told from a holiday. Every report starts with
a provenance header naming provider, dataset, class, granularity, timestamp meaning and the
SHA-256 of the raw files.

---

## NSE historical F&O order and trade ingestion

`fdsb.india.nse_hist` parses NSE Data & Analytics' *Historical Order & Trade* files for the F&O
segment, built field-by-field from the official specification v1.19.

| Layout | Record | Trade dates | Verified on |
|---|---|---|---|
| Orders, full | 112 bytes | from 01-Feb-2022 | specification + **NSE official sample** |
| Trades, full | 124 bytes | from 07-Sep-2020 | specification + **NSE official sample** |
| Orders / trades, trim | 91 / 103 bytes | from 18-May-2026 | specification, synthetic tests |
| Orders / trades, older full | 111 / 123 bytes | before 2022 / 2020 | derived from the spec's size-change table; opt-in only |

* **Validation of every record:** fixed length and LF framing, documented codes, numeric
  fields, expiry dates, futures / option consistency, stop-loss and market-order rules,
  positive prices and quantities, and every timestamp on the file's trade date.
  Malformed files are rejected, or bad records are listed by rule and record number.
* **Timestamps:** exact integer conversion of jiffies (1/65,536 s), checked against the
  specification's worked example.
* **Integrity:** trigger files (MD5 / size) are verified; raw files are preserved and hashed.
* **Quantities** stay in lots, as delivered.

On NSE's official sample (300,000 order and 300,000 trade records), every record parses with
zero rule violations. Findings are reported as-is: the sample decodes to 03:00-10:31 IST
(time-shifted or from a test environment), contains 19 repeated records, and pads with a
literal `b` exactly as the specification prints it. Details:
[docs/NSE_HISTORICAL_DATA.md](docs/NSE_HISTORICAL_DATA.md).

---

## Chronological multi-source replay

`fdsb.events.replay.replay(sources)` merges any number of time-ordered sources - per-contract
frames, NSE stream files, event-store files - into one chronological stream:

* **Bounded memory:** watermark merge; rows are emitted once no open source can still produce
  an earlier timestamp.
* **Deterministic ties:** timestamp, source priority, source id, position. NSE order messages
  precede the trades they cause at the same jiffy.
* **Integrity:** a source going back in time (within or across chunks), non-positive
  timestamps or non-increasing per-contract sequences raise an error naming source and row.
* **Provenance:** every row keeps `source_id` and a global `replay_seq`.
* **Speed:** ~445,000 rows/s merging 20 sources.

---

## NSE order-book reconstruction

`fdsb.india.nse_book.reconstruct_book` rebuilds per-contract L3 books from NSE order and trade
files and emits a 5-level price snapshot (with order counts) after every timestamp at which a
book changed, plus every trade with an inferred aggressor. Its rules were measured on the
genuine sample, not assumed:

| Finding (NSE official sample) | Rule |
|---|---|
| Fully filled orders receive no further order message | fills are applied from the trades file |
| Combination orders reuse one order number across legs | orders keyed by (contract, order number); combinations kept out of the outright book |
| IOC orders: entry, then a cancel of the remainder | IOC rests until its cancel; market orders never rest |
| One side has an order message at the trade time in 98.9% of trades | that side is the aggressor; otherwise aggressor unknown, with the reason |

**Results on the sample** (common window: 300,000 order messages, 1,499 trades):
**0 crossed books** in 231,800 snapshots, the passive order sat at the trade price in
**100%** of checkable trades, and the snapshot logic matches the reference L3 book on a
seeded random stream. The exchange specification does not define whether a modify message
carries the total or the remaining quantity, so `modify_quantity` is a required, explicit
choice; on the sample the "remaining" reading produces no quantity anomalies and the "total"
reading five. Output is labelled `reconstructed` (or `fixture` from sample inputs) with the
parent files' hashes.

---

## Multi-instrument execution engine

`fdsb.execution.MultiInstrumentBacktester` backtests a strategy across many contracts at once -
futures and options, from one merged frame or streamed from replay sources:

* **One `BookMatcher` per contract.** The matcher was extracted from the original tick engine
  (`fdsb.tick.matcher`) and is shared by both engines. Orders are routed by contract key only, so
  an order can never execute against another instrument's book; cancels follow their order's
  contract. Each contract has its own random stream, so adding a contract never changes another
  contract's results.
* **Contract economics.** `InstrumentSpec` carries tick size (limit prices must lie on the grid),
  lot size and multiplier, currency, a cost model (any callable, e.g. Zerodha charges) and an
  optional position limit. Specs come from the CME contract table or from the dated NSE contract
  master. Quantities are lots.
* **Mechanics.** Market, limit and IOC orders, cancels, partial fills against displayed depth,
  latency stages, slippage in ticks, depth-scaling for liquidity; orders are rejected on stale,
  halted or empty books, off-tick prices, non-integer lots and position limits. Insufficient
  liquidity is reported as `NO_LIQUIDITY`.
* **Explicit assumptions.** Every result carries an `assumptions` record: latency, slippage, the
  queue model (none - exchange queue priority is **not verified**), how trades with an unknown
  aggressor are treated (ignored by default), costs per contract. Stop orders are refused unless
  enabled as **experimental**.
* **Safe inputs.** Candles, order-level messages, unflagged broker snapshots, mixed data classes
  and NSE reconstructed books without an explicit modify-quantity reading are refused; the
  data-quality gate runs by default and its report is attached to the result. Execution prices
  come only from the events - never from a pricing model.
* **Proven against the original engine.** On one contract with the same settings it reproduces
  `TickBacktester`'s fills, order states, fees and P&L exactly (taker, maker, latency / slippage
  / thin book, halts and book clears, stale quotes).

Throughput and memory for 1-50 contracts: [docs/EXECUTION_ENGINE.md](docs/EXECUTION_ENGINE.md).

---

## Multi-leg options strategies

`fdsb.options` builds, analyses and executes option strategies leg by leg. Its analytics are
**theoretical** and labelled as such; **execution P&L comes only from fills**.

* **14 builders:** long / short call and put, bull / bear call and put spreads, long / short
  straddle and strangle, iron condor and call / put butterfly. Every builder takes the
  underlying, expiry, strikes, lots, lot size and multiplier, and validates strike order.
  `custom()` builds calendars and anything else.
* **Payoff:** expiry payoff per leg and in total, net premium, **exact** max profit / max loss
  (`inf` when unbounded) and breakevens, Black-76 P&L before expiry (expiry by expiry), and P&L
  diagrams.
* **Greeks and risk:** combined delta, gamma, theta, vega and rho from signed leg sizes and
  multipliers, scenario P&L grids, exposure, and a margin estimate labelled as an approximation
  (exchange SPAN rules are not implemented).
* **Execution:** `MultiLegExecutor` sends every leg as its own order through the multi-instrument
  engine - legs fill at their own times and prices against their own books. Policies:
  `simultaneous`, `sequential` (legging) and `all_or_unwind` (incomplete entries reversed). A
  strategy is `COMPLETE` only when every leg is fully filled; otherwise `PARTIAL`, `FAILED` or
  `UNWOUND`, with each leg's fills, slippage, fees and rejection reasons. Expired, unconfigured or
  lot-size-mismatched contracts are refused before anything is sent.
* **Settlement:** expiry dates come from the contracts; settlement needs explicit per-contract
  terms and a final settlement price. Cash-settled European options are settled; physically
  settled contracts (e.g. NSE stock options) and early exercise are reported as unsettled, not
  simulated.

```python
from fdsb.options import strategy as st
from fdsb.options.payoff import summarize
from fdsb.options.risk import strategy_greeks

condor = st.iron_condor("NIFTY", "2026-12-29", 25800, 25900, 26100, 26200, lots=2, lot_size=65,
                        premiums={"long put": 20, "short put": 45, "short call": 45, "long call": 20})
summarize(condor)        # credit 6500, max profit 6500, max loss -6500, breakevens (25850, 26150)
strategy_greeks(condor, F=26000, T=10 / 365, sigma=0.15).loc["TOTAL"]   # theta_day +116.97, vega_point -155.96
```

Details, validation and benchmarks: [docs/OPTIONS_STRATEGIES.md](docs/OPTIONS_STRATEGIES.md).

---

## Risk engine: simulation, volatility, VaR and stress

`fdsb.risk`, `fdsb.volatility` and `fdsb.simulation.paths` measure portfolio risk after the
fact; pre-trade limits stay in `fdsb.trading.risk`.

* **Accounting:** `reconcile()` rebuilds cash, realized / unrealized P&L and fees from the fills
  and checks them against the engine's positions and equity; risk snapshots refuse runs that do
  not reconcile.
* **Paths:** correlated GBM (exact discretisation, antithetic option) and historical joint-row
  bootstrap (i.i.d., moving or stationary blocks); chunk-independent seeding, terminal-only by
  default, memory guard. Every path set is tagged **P** (risk) or **Q** (pricing); mixing raises
  an error.
* **Volatility:** historical, EWMA and GARCH(1,1) by maximum likelihood with standard errors and
  explicit warnings; causal rolling forecasts scored by MSE, QLIKE and Mincer-Zarnowitz.
* **VaR / ES:** historical, normal, Student-t, delta-normal (labelled an approximation for
  options) and Monte Carlo full revaluation through the same Black-76 function as T5; Kupiec,
  Christoffersen and conditional-coverage backtests.
* **Stress and tails:** price / vol / time grids, historical crisis windows from real data,
  custom scenarios, tail statistics, Hill index and drawdown distributions.

Validated against Hull's VaR, EWMA and GARCH worked examples, Jorion's Kupiec regions, exact
GBM moments and Black-76. `python -m fdsb risk` writes
[`reports/risk_engine.md`](reports/risk_engine.md) (not part of `all`). Details:
[docs/RISK_ENGINE.md](docs/RISK_ENGINE.md), [docs/METHODOLOGY_MATH.md](docs/METHODOLOGY_MATH.md),
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## CME compatibility and regression protection

The multi-market layer was added without changing CME behaviour:

* **Golden regression tests** hash the complete output of six `TickBacktester` scenarios
  (taker, maker, latency / slippage / thin book, probabilistic passive fills, stale-quote
  gating, halts and book clears) bit-for-bit - captured before the matcher was extracted and
  unchanged after it.
* **All nine report pipelines** (`python -m fdsb all`) regenerate **byte-identical** reports.
* CME session handling and the Databento loader are unchanged; `TickBacktester` keeps its public
  API and delegates matching to the extracted matcher. The Databento adapter wraps the existing
  loader, and its output equals the legacy loader bit-for-bit.
* **Dependency isolation tests** import and run the core with broker packages blocked.

---

## Supported data formats

| Source | Format | Granularity | Status |
|---|---|---|---|
| NSE Data & Analytics, F&O historical orders / trades | fixed-width `.DAT` / `.DAT.gz` + `.trg` | order_level / trade_tick | verified on NSE's official sample |
| Databento, CME GLBX.MDP3 | DBN: `mbo`, `mbp-10`, `mbp-1`, `trades` (+ definition, statistics, status) | order_level / l1_tick / trade_tick | verified on Databento's public sample records |
| Vendor exports (e.g. TrueData, Global Datafeeds) | CSV with an explicit JSON / dict schema | any one per schema | tested on hand-built fixtures |
| Zerodha Kite WebSocket | recorded binary frames (JSONL capture) | depth_snapshot only | tested on hand-built frames |
| Kite instrument dump | CSV snapshots | contract master | tested on hand-built fixtures |
| Daily / intraday OHLCV (Yahoo Finance) | CSV | candles for candle studies only | real public data; never converted to ticks |

No licensed NSE, Databento or vendor tick dataset has been ingested, so **no result in this
repository is a real-market tick-level validation**.

---

## Installation

Tested on **Python 3.11.9** (Windows; POSIX commands are equivalent).

```bash
git clone https://github.com/koushiksoppa/futures-derivatives-strategy-backtesting.git
cd futures-derivatives-strategy-backtesting
python -m venv .venv
.venv\Scripts\activate            # PowerShell: .\.venv\Scripts\Activate.ps1 - POSIX: source .venv/bin/activate
pip install -r requirements-lock.txt
pip install -e . --no-deps
```

Optional extras:

```bash
pip install -r requirements-databento.txt   # Databento DBN reader (install after the line above)
pip install -e ".[kite]"                    # Kite adapter network clients
python scripts/fetch_nse_samples.py         # NSE's official F&O sample -> tests/fixtures/nse (git-ignored)
python scripts/fetch_databento_samples.py   # Databento public samples -> tests/fixtures/databento (git-ignored)
```

Market data - including sample data - is never committed; the fetch scripts download it into
git-ignored folders and pin its SHA-256.

---

## Quick start

**1. NSE historical F&O files -> validated events -> order books** (after
`python scripts/fetch_nse_samples.py`):

```python
from fdsb.india.nse_hist import ingest_nse_file
from fdsb.india.nse_book import reconstruct_book

kw = dict(data_class="fixture", trade_date="2024-04-10", variant="full")
orders, _ = ingest_nse_file("tests/fixtures/nse/FAO/FAO_Orders_DDMMYYYY_XX.txt", file_kind="orders", **kw)
trades, _ = ingest_nse_file("tests/fixtures/nse/FAO/FAO_Trades_DDMMYYYY_XX.txt", file_kind="trades", **kw)
print(orders.rows, trades.rows, len(orders.contracts))          # 300000 300000 2210

book, report, prov = reconstruct_book(orders.events, trades.events, modify_quantity="remaining",
                                      window="common",            # the sample files cover different spans
                                      orders_provenance=orders.provenance,
                                      trades_provenance=trades.provenance)
s = report.summary()
print(s["snapshots"], s["crossed_snapshots"], round(s["aggressor_inferred_share"], 3))  # 231800 0 0.989
```

**2. No download needed - label events, gate on quality, backtest:**

```python
from fdsb.microstructure.ticks import generate_ticks
from fdsb.tick import TickBacktester, synthetic_events, validate_events
from fdsb.tick.strategies import ImbalanceStrategy
from fdsb.events import ContractId, Provenance, annotate
from fdsb.events.quality import QualityThresholds, quality_report

raw = validate_events(synthetic_events(generate_ticks(n_days=1, session_hours=0.5, seed=7), seed=7))[0]
prov = Provenance("fdsb", "generate_ticks", "synthetic", "l1_tick", "fdsb.tick.io", timestamp_source="generated")
events = annotate(raw, prov, ContractId.future("CME", "GLBX", "ES", "2026-03-20"))

report = quality_report(events)
report.gate(QualityThresholds(max_stale_rate=0.05))              # raises DataQualityError on failure
print(report.to_markdown(prov).splitlines()[2])                  # provenance header

result = TickBacktester(events, ImbalanceStrategy(mode="taker"), "ES=F").run()
print(result.stats["fills"], result.stats["net_pnl"])            # 108 534.0  (synthetic data)
```

**3. Several contracts, one portfolio:**

```python
import pandas as pd
from fdsb.events import ContractId, Provenance, annotate
from fdsb.execution import InstrumentSpec, MultiExecutionConfig, MultiInstrumentBacktester, MultiStrategy
from fdsb.microstructure.ticks import generate_ticks
from fdsb.tick import synthetic_events, validate_events

prov = Provenance("fdsb", "demo", "synthetic", "l1_tick", "readme", timestamp_source="generated")
es, nq = ContractId.future("CME", "GLBX", "ES", "2026-03-20"), ContractId.future("CME", "GLBX", "NQ", "2026-03-20")
books = [annotate(validate_events(synthetic_events(generate_ticks(n_days=1, session_hours=0.2, seed=s), seed=s))[0],
                  prov, c) for s, c in ((1, es), (2, nq))]
events = pd.concat(books).sort_values("ts_event", kind="stable").reset_index(drop=True)

class Pair(MultiStrategy):
    done = False
    def on_event(self, ctx, instrument):
        if not self.done and ctx.book(es.key).tradable and ctx.book(nq.key).tradable:
            ctx.submit_market(es.key, +1, 1)
            ctx.submit_limit(nq.key, -1, 1, ctx.book(nq.key).bid_px[0])
            self.done = True

specs = [InstrumentSpec(es.key, tick_size=0.25, multiplier=50, fee_per_lot=2.0),
         InstrumentSpec(nq.key, tick_size=0.25, multiplier=20, fee_per_lot=2.0)]
res = MultiInstrumentBacktester(events, Pair(), specs, MultiExecutionConfig(order_latency_ns=1_000_000)).run()
print(res.fills[["instrument", "side", "qty", "price"]])     # each leg filled on its own book
print(res.assumptions["queue_model"])
```

**4. Research reports:**

```bash
python -m fdsb all        # all nine report pipelines -> reports/*.md (~20 minutes)
python -m fdsb risk       # risk engine report (~15 s, separate from `all`)
```

---

## Testing

```bash
pytest -q
```

**Latest verified results (18 Dec 2026, Python 3.11.9):** **356 passed**; the six golden
tick-engine scenarios are bit-identical after the matcher extraction, and all nine report
pipelines regenerate byte-identical reports.

| Evidence | Tests |
|---|---|
| Genuine records | NSE official sample (ingestion, field values, round trip, book reconstruction under both modify readings), Databento public samples (wrapper equals the legacy loader), the NSE specification's jiffy example |
| Synthetic / hand-built | all 14 option strategies (max P/L and breakevens by hand, Greeks against finite differences, settlement, multi-leg execution policies, partial and rejected legs), every NSE layout and 18 malformed-record rules, CSV and Kite adapters, calendars, contracts, store, quality report, replay, book rules, multi-instrument execution (isolation, lot sizes, order types, latency, slippage, liquidity, stale / halted books, IOC, stops, input refusals, determinism) |
| Regression | golden tick-engine hashes, multi-instrument engine = `TickBacktester` on one contract, dependency isolation, causality and no-look-ahead tests |

Tests that need the downloaded samples are skipped when the samples are absent. Full list:
[docs/TESTING.md](docs/TESTING.md).

---

## Research studies

Completed studies built on the platform (full reports in [`reports/`](reports/)). They use real
**public** daily / intraday data or clearly labelled **synthetic** tick data.

| Study | Data | Main result |
|---|---|---|
| Multi-asset trend following (19 futures) | real daily, 2010-2026 | Sharpe 0.33, correlation to S&P 500 0.02, +18.6% in the COVID crash; 95% bootstrap Sharpe interval -0.15 to 0.83 |
| Volatility risk premium (Black-76, short straddles) | real daily S&P 500 / VIX | delta-hedged Sharpe 0.68 with skew -4.9; theta +23.4m vs gamma -19.0m attribution |
| Roll mechanics | synthetic term structure | raw splices report +7.72 points where the held contracts lost 4.26 |
| Inter-market spreads | real daily | no robust edge after costs (Sharpe -0.16); raw-splice roll gaps distort spreads |
| Tick engine: order-book imbalance | synthetic order book | out-of-sample taker P&L falls from $19.8k at 0 ms to $6.1k at 1 s latency - mechanics only |
| Monte Carlo and execution stress | synthetic trades | one extra tick of cost turns +$8.8k into -$1.7k |
| NIFTY 50 vs CME ES candle strategies | real daily / 5-minute, NIFTY index as proxy | no statistically meaningful out-of-sample edge; intraday VWAP reversion loses out of sample |
| Risk engine (futures book, ES volatility) | real daily 2015-2026 + synthetic NIFTY options | GARCH beats EWMA and rolling vol on QLIKE, yet every normal 99% VaR fails Kupiec (43-51 exceptions vs 20 expected); delta-normal VaR understates a short strangle's full-revaluation VaR about 12x |
| Paper trading | synthetic Kite-format ticks | same strategy and risk path as the backtester, paper execution only |

![Trend following](reports/figures/trend_equity.png)

---

## Limitations

* **No real-market tick validation.** No licensed NSE, Databento or vendor dataset has been
  ingested; the NSE and Databento paths are verified on official / public **sample** files.
* **Options.** Black-76 with a flat volatility per expiry (no surface); margin is an approximation;
  physical settlement and early exercise are not implemented; legs are separate orders (no native
  exchange spread orders), so legging risk is real and reported.
* **Execution model.** No exchange queue-position model (resting orders fill when crossed or
  traded through), no market impact of own orders on later prices, stop orders experimental; one
  portfolio currency per run. Indian options transaction charges are not built in (pass a cost
  callable). Pure-Python event loop: see the benchmarks for throughput.
* **NSE semantics not defined by the specification:** the modify quantity (explicit
  parameter), stop-order activation (little evidence in the sample) and queue-priority rules
  (usual exchange convention, unverified for NSE). NSE trades carry no aggressor flag; it is
  inferred (98.9% on the sample).
* **NSE sample** is time-shifted and its order file ends before its trade file, so
  reconstruction was checked on 1,499 trades.
* **Kite** support is limited to market data captures (`depth_snapshot`), tested on hand-built
  frames and mocked REST responses; live order placement is disabled.
* **Calendars:** an exchange holiday list must be supplied (the quality gate fails without it
  unless overridden); F&O pre-open is unsupported.
* **Risk engine:** GBM / normal-GARCH models, flat implied volatility, constant cash over the
  horizon; no option history to backtest option VaR.
* **Studies:** Yahoo continuous futures are not roll-adjusted; the options study uses
  VIX-derived implied volatility, not traded option quotes; NIFTY futures results use the cash
  index as a proxy.

Full list: [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md).

---

## Project structure

```
src/fdsb/
├── events/          # market-independent event layer
│   ├── classification.py   data classes, granularities, label rules
│   ├── contracts.py        contract identity, dated token registry, underlying aliases
│   ├── provenance.py       provenance records and report headers
│   ├── schema.py           labelling and label checks for multi-contract frames
│   ├── raw.py              immutable raw-file store
│   ├── adapters.py         provider-adapter interface and ingestion
│   ├── vendor_csv.py       explicit-schema vendor CSV adapter
│   ├── calendar.py         exchange-calendar interface (CME, NSE)
│   ├── store.py            exchange-aware Parquet / DuckDB event store
│   ├── quality.py          data-quality report and gate
│   └── replay.py           chronological multi-source replay
├── india/           # NSE market module
│   ├── nse_hist.py         NSE historical F&O order / trade adapter
│   ├── nse_book.py         order-book reconstruction
│   ├── contracts.py        F&O contract master (CE / PE, dated specs, tokens, chains)
│   ├── calendar.py         NSE exchange calendar
│   └── instruments.py, sessions.py, data.py
├── execution/       # multi-instrument execution engine
│   ├── engine.py           MultiInstrumentBacktester, strategy context, assumptions
│   ├── spec.py             InstrumentSpec (tick / lot size, multiplier, costs, limits)
│   └── single.py           run existing single-contract strategies inside the engine
├── tick/            # CME tick data and event-driven backtester
│   ├── matcher.py          per-contract book state and fill model (shared by both engines)
│   ├── engine.py           single-instrument tick backtester (latency, partial fills, gating)
│   ├── databento.py        Databento DBN loader
│   ├── databento_adapter.py  Databento as an event-layer adapter
│   ├── book.py             L3 book (CME semantics)
│   └── schema.py, validation.py, storage.py, sessions.py, features.py, ...
├── brokers/kite/    # optional Kite adapter: WebSocket parser, snapshot adapter, REST client
├── trading/         # candle backtester, costs, risk manager, evaluation, paper trading
├── options/         # options pricing, strategies and execution
│   ├── black76.py          Black-76 price, Greeks, implied volatility
│   ├── strategy.py         legs, strategies, 14 builders
│   ├── payoff.py           expiry payoff, breakevens, max P/L, Black-76 P&L, diagrams
│   ├── risk.py             combined Greeks, scenarios, exposure, margin approximation
│   ├── settlement.py       contract-specific expiry settlement
│   ├── costs.py            configurable option charge schedule
│   ├── execution.py        multi-leg executor and scheduled runner
│   └── vol_premium.py      volatility risk premium study
├── simulation/      # Monte Carlo, block bootstrap, execution stress, P / Q paths, MC pricing
├── volatility/      # historical, EWMA, GARCH(1,1), forecast evaluation
├── risk/            # accounting reconciliation, portfolio snapshots, VaR / ES, backtests, stress, tails
├── engine/, strategies/, rolls.py, microstructure/, analytics/, reporting/
└── pipelines*.py, __main__.py   # report pipelines and CLI
tests/               # 356 tests (see docs/TESTING.md)
scripts/             # fetch NSE / Databento samples, execution, options and risk benchmarks, Databento cost quotation
docs/                # design, data and methodology documentation
reports/             # generated research reports and figures
```

---

## Author

**Koushik Soppa** - [github.com/koushiksoppa](https://github.com/koushiksoppa)

Related: [quant-trading-analytics-platform](https://github.com/koushiksoppa/quant-trading-analytics-platform)
(equity factor research, statistical arbitrage and portfolio construction on the NIFTY 50 universe).

## License

MIT - see [LICENSE](LICENSE).
