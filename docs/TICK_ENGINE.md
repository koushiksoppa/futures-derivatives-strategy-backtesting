# Tick Engine & Risk Simulation - Technical Notes

This document describes `fdsb.tick` (event-driven tick-by-tick backtester) and
`fdsb.simulation` (Monte Carlo, block bootstrap, execution stress). Results live in
[`reports/tick_engine.md`](../reports/tick_engine.md) and
[`reports/monte_carlo_risk.md`](../reports/monte_carlo_risk.md).

## 1. Framework decision

| Option | Finding (checked Dec 2026) | Decision |
|---|---|---|
| **NautilusTrader** 1.221.0 | Python 3.11 wheels available (`requires_python >=3.11,<3.14`). Requires **pandas < 3.0**, while this project and its sibling run on pandas 3.x. Brings its own Rust/Cython core, data catalog and order/instrument model. | Not adopted now. It would force a pandas downgrade and a second engine next to the existing contract accounting. Its design ideas (separate event / receive timestamps, L1/L2/L3 book types, latency stages) are adopted. |
| **QuantConnect LEAN** | C#/.NET engine, normally run through Docker via the `lean` CLI; Python algorithms run inside it. | Not adopted: cannot be embedded in this pure-Python package or its pytest suite. |
| **Existing fdsb engine** | Contract specs, daily event-driven engine and tick research code already tested. | **Extended** with a dedicated tick engine that reuses `fdsb.contracts`. |

The daily-bar engine (`fdsb.engine`) and the tick engine (`fdsb.tick`) cover different
frequencies and share contract specifications; there is one engine per frequency, not
two competing engines for the same job.

## 2. Event schema (`fdsb/tick/schema.py`)

One row per event, exchange-time order. Book columns use the market-by-price convention
(`bid_px_00` = best bid ... `bid_px_04` = 5th level).

| column | meaning |
|---|---|
| `ts_event`, `ts_recv` | exchange and capture time, int64 ns UTC |
| `sequence` | stable tie-breaker for equal timestamps |
| `instrument` | instrument id |
| `event_type` | `QUOTE` (MBP-N book state), `TRADE`, or `MBO` (L3 message) |
| `bid_px_NN`, `bid_sz_NN`, `ask_px_NN`, `ask_sz_NN` | book levels |
| `trade_px`, `trade_sz`, `aggressor` | trade print; aggressor +1 buy / -1 sell / 0 unknown |
| `order_id`, `side`, `action`, `price`, `size` | L3 market-by-order fields |
| `source`, `synthetic` | provenance; `synthetic=True` for generated rows |

Supported inputs: L1 quotes + trades (depth 1), L2 MBP-N snapshots, L3 MBO messages
(reconstructed into MBP-N by `book.mbo_to_mbp`: add / cancel / modify / clear change the book; trade and fill do not, per CME semantics), CSV via `io.from_csv(mapping=...)`, Parquet via `io.read_parquet`
(predicate push-down) and SQL via DuckDB (`io.query`).

## 3. Validation (`fdsb/tick/validation.py`)

`normalize_timestamps` converts ISO strings (tz-aware or UTC-naive) and numeric epochs
(unit inferred: s / ms / us / ns) to int64 ns UTC.

`validate_events` returns the cleaned frame and a `ValidationReport`:

* out-of-order rows (counted, then stable-sorted by `ts_event`, `sequence`)
* exact duplicates (removed)
* crossed / locked books, missing top of book, non-positive prices, negative sizes,
  non-monotone levels (dropped; locked books can be allowed)
* invalid trades (non-positive price or size)
* timestamp gaps above a threshold (reported, never filled)

Nothing is interpolated or fabricated.

## 4. Execution model (`fdsb/tick/engine.py`)

Book state and the fill model live in `fdsb/tick/matcher.py` (`BookMatcher`), shared with the
multi-instrument engine ([EXECUTION_ENGINE.md](EXECUTION_ENGINE.md)); `TickBacktester` keeps the
event loop, latency stamping and accounting. Golden tests pin its results bit-for-bit.

Per event j (time t_j): (1) orders with `ts_arrival < t_j` execute against the book as it
stood at their arrival; (2) event j is applied; (3) the strategy observes the result and may
submit or cancel orders.

```
ts_event   market event that triggered the decision
ts_observe = ts_event + md_latency
ts_submit  = ts_observe + decision_latency
ts_arrival = ts_submit + order_latency
ts_exec    >= ts_arrival   (fill time)
```

Because execution happens only before an event with a strictly later timestamp, an order
can never trade on the event that triggered it, or on a stale snapshot when several events
share a timestamp.

| Feature | Implementation |
|---|---|
| Market orders | walk displayed depth; unfilled remainder cancelled (IOC) -> partial fills |
| Limit orders | marketable part takes liquidity up to the limit; remainder rests |
| Resting fills | later quote crossing our price, or opposite-side trade-through; prints *at* our price fill only with `touch_fill_prob` (default 0) |
| Cancels | travel with the same latency; fills can occur while a cancel is in flight |
| Costs | `slippage_ticks` on market orders; commission (contract spec) + exchange fee per contract per side |
| Liquidity | `liquidity_scale` x displayed size; consumed size is removed until the next quote |
| Accounting | cash + position x mid x multiplier; round trips recorded flat-to-flat |

**Not modelled:** queue position (needs L3 data plus own-order simulation), hidden or iceberg
liquidity, our own market impact on later prices, exchange matching rules beyond
price-time at the touch, fill-report latency.

## 5. Microstructure features (`fdsb/tick/features.py`)

Spread, mid, microprice and its edge, L1 imbalance, depth imbalance (top N levels), order-flow
imbalance (Cont, Kukanov & Stoikov 2014) summed over a trailing time window, trade-flow
imbalance, realized volatility, quoted / effective spread (bps), and depth. All are causal:
book columns are forward-filled, windows look backwards in exchange time.
`research.predictive_power` samples features on a 1 s grid and reports Spearman IC, hit rate
and overlap-adjusted t-stats on a chronological train / test split.

## 6. Simulation (`fdsb/simulation/`)

* **`monte_carlo.trade_sequence_mc`**: shuffle (path risk with fixed terminal P&L) or i.i.d.
  bootstrap of per-trade net P&L. Outputs equity paths, terminal and max-drawdown
  distributions, probability of loss, and risk of ruin, defined as
  P(equity <= `ruin_level` at any point). Validated against the closed-form gambler's-ruin
  probability.
* **`bootstrap`**: i.i.d., moving-block (Kunsch) and stationary (Politis-Romano) resampling;
  percentile CIs for any metric; `compare_methods` contrasts CI widths across schemes and
  block lengths. Default block length is ceil(n^(1/3)).
* **`execution_stress`**: one-at-a-time and random scenarios over latency, slippage, fees,
  spread widening, passive fill probability and liquidity. The ranges are assumptions, not a
  calibrated distribution.

## 7. Analytics conventions (`fdsb/analytics/metrics.py`)

Net simple returns per period. `periods_per_year` is 252 for daily and 98,280 (252 x 390) for
1-minute bars. Sharpe / Sortino use rf = 0 (futures P&L is an excess return). Sortino's
downside deviation is the RMS of min(excess, 0) over all periods. VaR / CVaR are historical
and positive. Drawdowns are computed on the compounded equity curve, or on currency equity
for trade-level Monte Carlo.

## 8. Real-data path (CME Globex MDP 3.0 via Databento)

`fdsb.tick.databento` maps DBN files (mbp-10, trades, mbo, definition, statistics,
status) onto this schema. The engine's real-data safeguards are F_LAST packet gating,
CLEAR, STATUS halts, stale-book rejection, the `ts_recv` replay clock and the
real/synthetic guard. MBO reconstruction follows CME semantics: fills do not change the
book, and a size-down modify keeps queue priority. See
[DATA_PROVENANCE.md](DATA_PROVENANCE.md) for the field mapping, licensing, storage layout
and the free cost-quotation procedure. Phase 1 verifies **format compatibility** on
Databento's public sample records only; no licensed ES data has been ingested yet.

## 9. Data classification

| Data | Status |
|---|---|
| Daily futures OHLCV, S&P 500, VIX (Yahoo Finance) | real, public |
| Tick / order-book events | **synthetic only** (documented generator, labelled) |
| ES tick data (Databento GLBX.MDP3) | loader implemented; licensed data never committed; none ingested yet |
