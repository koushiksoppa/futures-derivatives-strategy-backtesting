# Strategy Methodology

All bar strategies live in `fdsb/trading/strategy.py`. Each returns a `Signal(direction,
stop, target)`. Sizing, risk checks and execution are done by the engine. Indicator inputs use
`signal_close` (back-adjusted across rolls) when present, otherwise `close`.

| Strategy | Intuition | Entry | Exit | Stop / target |
|---|---|---|---|---|
| `ma_crossover` | Time-series persistence in futures returns (trend following) | fast EMA > slow EMA (short below, if allowed) | opposite crossover | stop = close - 3 x ATR(20), set at the entry decision |
| `momentum` | Past N-bar return predicts the next period's sign | trailing return > threshold (short below -threshold, if allowed) | sign flips / inside band | 3 x ATR stop |
| `mean_reversion` | Short-horizon over-reaction and liquidity provision | z-score of price vs N-bar mean < -entry_z (short above +entry_z) | z back above -exit_z | 3 x ATR stop; target = the rolling mean |
| `vwap_reversion` (intraday) | Price tends to revert toward session VWAP, the institutional execution benchmark | close more than k rolling deviations below VWAP (short above) | back within 0.25 deviations | stop at 4 deviations; target = VWAP; flat by session end |
| `depth_imbalance` | Order-book pressure predicts short-term moves | EWMA of (bid_sz - ask_sz)/(bid_sz + ask_sz) > threshold | below threshold | - |

* **VWAP** is cumulative from each session's first bar (causal). The session start is explicit:
  17:00 CT for CME Globex (the session crosses midnight), 09:15 IST for NSE. The strategy raises
  `DataRequirementError` without real volume.
* **Depth imbalance** requires genuine depth (Kite "full" ticks or CME MBP). It refuses
  candle-only data. The tick-level version (`fdsb.tick.strategies.ImbalanceStrategy`) runs on
  MBP books.

## Position sizing (`BacktestConfig.sizing`)
* `vol_target` (default): lots = equity x target_vol / (price x annualised vol x lot_size x
  multiplier).
* `risk`: lots = equity x risk_per_trade / (|close - stop| x lot_size x multiplier).
* `fixed`.
* All modes are capped by `max_lots` and the risk limits.

## Bias controls
* **Look-ahead:** `prepare` may only use rolling / expanding / shifted operations.
  Truncation tests (`test_strategies_are_causal`) recompute every strategy on cut-off data
  and require identical signals.
* **Execution timing:** decisions at bar close, fills at the next bar open or later
  (`latency_bars >= 1` is enforced).
* **Re-entry:** after a stop or target, the same direction is not re-entered until the
  signal changes.
* **Survivorship:** single instruments (NIFTY, ES), so no constituent selection.
  Selection bias remains: textbook strategy families chosen a priori.
* **Parameter selection:** train period only. Validation is reported, and the test period is
  reported once (`fdsb.trading.evaluation`). A unit test builds data where the test-optimal
  parameter differs from the train-optimal one, and checks that the train choice wins.

## Periods used in `reports/india_nifty_strategies.md`
| Period | Dates |
|---|---|
| Train | 2010-01-01 to 2018-12-31 |
| Validation | 2019-01-01 to 2021-12-31 |
| Test | 2022-01-01 to 2026-12 |

Intraday studies split the ~60 available sessions chronologically: 50% train, 25%
validation, 25% test.
