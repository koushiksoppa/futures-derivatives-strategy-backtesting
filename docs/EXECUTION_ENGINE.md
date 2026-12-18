# Multi-instrument execution engine (`fdsb.execution`)

Backtests one strategy across many contracts - futures and CE / PE options, from one
exchange or several - against **each contract's own book**, with one portfolio.

## Architecture

```
labelled events (merged frame, or replay sources streamed by fdsb.events.replay)
        |
        v
MultiInstrumentBacktester ---- per contract ----> BookMatcher (fdsb.tick.matcher)
  event loop, latency queue,                        book, working orders, stale / halt
  routing by contract key,                          state, fill model, own random stream
  portfolio accounting, strategy                         |
        ^                                                | on_fill(order, qty, price, ...)
        +------------------------------------------------+
```

* **`BookMatcher`** was extracted from `TickBacktester`: per-instrument book state and the fill
  model (arrival and rejection, depth walking, resting orders filled by crossing quotes or
  trade-throughs, probabilistic touch / passive fills). It does no accounting; every execution is
  reported through a callback.
* **`TickBacktester`** keeps its public API and delegates matching to one matcher. The six golden
  regression scenarios (captured before the extraction) are bit-for-bit identical.
* **`MultiInstrumentBacktester`** owns one matcher per configured contract, the latency queue,
  routing, the portfolio and the strategy interface.

## Event loop

For event *j* of contract *c* at time *t*:

1. Orders whose arrival time is strictly before *t* reach **their own contract's** matcher, in
   (arrival time, order id) order. An order whose contract is inside an unfinished multi-record
   exchange event (`is_last == False`) waits until that event closes.
2. The event updates contract *c* only (QUOTE, TRADE, CLEAR, STATUS).
3. Resting orders of *c* are checked against the trade / the new book; experimental stop orders of
   *c* are triggered by *c*'s trades.
4. Portfolio equity is sampled on an exchange-time grid (once every open position has a mark).
5. The strategy sees the event if *c*'s book is complete, tradable and fresh.

Events of contracts that are not configured are counted (`stats["events_ignored"]`) and never
touch any book.

## Strategy interface

```python
class MyStrategy(MultiStrategy):
    def on_event(self, ctx, instrument):            # called for every eligible event
        book = ctx.book(instrument)                  # bid_px, bid_sz, ask_px, ask_sz, last_mid, tradable
        ctx.position(instrument); ctx.positions; ctx.cash; ctx.equity()
        ctx.submit_market(key, side, lots)
        ctx.submit_limit(key, side, lots, price, tif="GTC" | "IOC")
        ctx.submit_stop(key, side, lots, stop_px)    # experimental, refused unless enabled
        ctx.cancel(order_id)
    def on_fill(self, ctx, fill): ...                # ExecFill with instrument, price, fee, timestamps
```

`SingleInstrumentStrategy(strategy, key)` runs any existing single-contract `TickStrategy`
inside the engine unchanged.

## Instruments and costs

`InstrumentSpec(key, tick_size, lot_size, multiplier, currency, fee_per_lot | fee, max_position_lots)`

* Quantities are **lots**; value of a one-point move for one lot = `lot_size * multiplier`
  (NSE: lot size x 1 rupee; CME ES: 1 x $50).
* `from_contract_spec` (CME table) and `from_nse_spec` (dated NSE contract master: lot and tick
  size as of a date, source recorded).
* `fee(side, lots, price, spec)` may be any callable, e.g.
  `fdsb.trading.costs.ZerodhaFuturesCharges`. Indian *options* charges (STT on premium and on
  exercise) are not built in - pass a cost function.
* One portfolio currency per run (mixed currencies are refused).

## Order handling

| Situation | Result |
|---|---|
| unknown contract | `REJECTED / UNKNOWN_INSTRUMENT` |
| side not +-1, lots <= 0 | `REJECTED / INVALID_ORDER` |
| fractional lots | `REJECTED / NON_INTEGER_LOTS` |
| limit / stop price off the contract's tick grid | `REJECTED / OFF_TICK_OR_INVALID_PRICE` |
| time in force other than GTC / IOC | `REJECTED / INVALID_TIF` |
| position limit exceeded at arrival | `REJECTED / POSITION_LIMIT` |
| book halted / stale / empty at arrival | `REJECTED / NOT_TRADING / STALE_BOOK / NO_BOOK` |
| market order, no opposite liquidity | `CANCELLED / NO_LIQUIDITY` |
| market order, partial depth | `PARTIAL_CANCELLED` (rest never rests) |
| IOC limit, partly filled | `PARTIAL_CANCELLED` - the remainder never rests |
| cancel of an unknown order id | `REJECTED / UNKNOWN_ORDER` |
| cancel arriving after the fill | the order stays `FILLED`; the cancel is marked `TOO_LATE` |
| stop order while stops are disabled | `REJECTED / STOP_ORDERS_DISABLED` |
| working orders at the end of data | `EXPIRED` |

## Execution assumptions (reported in every `result.assumptions`)

| Assumption | Setting |
|---|---|
| Latency | market-data, decision and order latency stages (as in `TickBacktester`) |
| Takers | walk displayed depth x `liquidity_scale`; own takes deplete the current book until the next quote |
| Slippage | `slippage_ticks` x the contract's tick, market orders only |
| Queue model | **none**: resting orders fill when the book crosses them or a trade prints through them; prints *at* the limit fill only with `touch_fill_prob`. Exchange queue priority is **not verified** and not simulated |
| Unknown aggressor | `"ignore"` (default): a trade with aggressor 0 never fills resting orders. `"both_sides"` reproduces `TickBacktester` |
| Stop orders | **experimental**, off by default; trigger on the contract's own trade prints, then execute as market orders |
| Market impact | none - our orders do not move later prices |
| Prices | only event book / trade prices; no model (e.g. Black-76) price is ever an execution price |
| Randomness | one random stream per contract, seeded from the run seed and the contract key |

## Inputs it refuses

* candles (OHLC frames) - they are never turned into ticks;
* order-level messages - rebuild the book first (`fdsb.india.nse_book.reconstruct_book`);
* `depth_snapshot` data (e.g. Kite) unless `allow_depth_snapshot=True`; results are then flagged
  `data["snapshot_based"] = True`;
* mixed data classes or granularities; events out of time order;
* NSE reconstructed books whose provenance does not state the modify-quantity reading
  (`"total"` or `"remaining"`; `reconstruct_book` records it in `Provenance.extra`, together with
  "queue priority: unverified" and "stop activation: experimental");
* data failing the quality gate (`quality="gate"`, the default). `quality="report"` keeps the run
  but attaches the failing report; `"off"` must be explicit (required for streamed sources, which
  should be gated where they are stored).

## Evidence

* On one contract with `unknown_aggressor="both_sides"` the engine reproduces `TickBacktester`'s
  fills, order states, fees and net P&L exactly - taker, maker, latency + slippage + thin book,
  halt + book clear, stale quotes (`tests/test_execution.py`).
* Futures and options with different lot sizes, cross-instrument isolation, streamed replay equal
  to the merged frame, every rejection path, IOC, stops, fee models, determinism and per-contract
  random streams are tested on hand-built books; NSE's official sample runs end to end through
  book reconstruction into execution.

## Performance

Synthetic data, order-book imbalance taker on every contract, each case in a fresh process,
Windows 10, 8 logical cores, 8 GB RAM, Python 3.11.9, 18 Dec 2026. The machine carried other
load during the runs, so absolute speed varied between runs by up to 2x; compare rows within a
run, not across runs.

| Engine | Contracts | Events | Events / s | Fills | Input frame | Peak process memory |
|---|---|---|---|---|---|---|
| `TickBacktester` | 1 | 37,288 | 7,381 | 113 | 10 MB | 127 MB |
| Multi, merged frame | 1 | 37,288 | 7,062 | 113 | 18 MB | 132 MB |
| Multi, merged frame | 5 | 186,440 | 7,358 | 565 | 91 MB | 297 MB |
| Multi, streamed replay | 5 | 186,440 | 7,547 | 565 | 91 MB | 566 MB |
| Multi, merged frame | 20 | 745,760 | 7,651 | 2,260 | 363 MB | 865 MB |
| Multi, streamed replay | 20 | 745,760 | 9,830 | 2,260 | 363 MB | 1,351 MB |
| Multi, merged frame | 50 | 1,864,400 | 14,071 | 5,650 | 908 MB | 1,901 MB |
| Multi, streamed replay | 50 | 1,864,400 | 8,158 | 5,650 | 908 MB | 3,231 MB |

An earlier run on a less loaded machine measured 13,215 events/s (`TickBacktester`), 16,168
(multi, 1 contract), 15,896 (multi, 5 contracts) and 12,228 (streamed, 5 contracts).

Reading the results:

* **Same engine cost.** On one contract the multi-instrument engine runs at the speed of
  `TickBacktester` and produces the same 113 fills.
* **No per-contract overhead.** Throughput does not fall as contracts are added; work grows with
  the number of events, not with the number of books.
* **Memory grows with the input.** Peak memory is about 2x the labelled input frame in frame
  mode. The streamed rows are *higher* here because this benchmark builds the streamed sources
  from in-memory copies of the frame and the replay merge buffers chunks; streaming saves memory
  only when sources are read lazily from the event store (`store_sources`).

Hotspots (cProfile, 5 contracts): the shared matcher's `np.nan_to_num` on every quote's size
rows and the demo strategy's `np.nansum` feature update dominate; the multi-instrument loop
itself adds little over `TickBacktester` (same throughput on one contract). Neither hotspot was
optimised: an equivalent rewrite must keep the golden hashes identical.

Reproduce: `python scripts/benchmark_execution.py` (synthetic data; each case in a fresh process).

## Limitations

* No exchange queue-position model; no market impact; stop orders experimental.
* Book quality equals the input's: NSE reconstructed books inherit the reconstruction rules and
  their unverified parts (modify quantity, stop activation, priority).
* One portfolio currency per run; no margin model in this engine.
* Pure-Python event loop: throughput is in the table above.
* No licensed tick data has been run through it; results on synthetic or sample data
  demonstrate the mechanics, not real-market performance.
