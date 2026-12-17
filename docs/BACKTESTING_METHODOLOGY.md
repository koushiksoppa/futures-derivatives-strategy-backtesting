# Backtesting Methodology

The project has three engines, one per data granularity. They share contract specifications,
cost models and metrics.

| Engine | Data | Module | Fill model |
|---|---|---|---|
| Daily portfolio engine | daily OHLC, 19 futures | `fdsb.engine` | signal at close, fill next open + slippage ticks + sqrt impact; daily variation margin |
| Candle backtester | any bar interval, single contract or rolled series | `fdsb.trading.backtest` | next-bar open +/- (slippage + half spread); participation cap -> partial fills; intrabar stops |
| Tick engine | tick / MBP / MBO events | `fdsb.tick.engine` | five timestamps; fills against the book live at order arrival; depth walking; resting limits; F_LAST gating |

## Candle backtester: event order per bar
1. **Bar open.** Session flatten (by clock). The no-trading window is [`flatten_time`,
   `session_open`), so sessions may cross midnight (CME: flat 15:00 CT, reopen 17:00 CT).
   Working market orders execute at the open, capped by `max_participation` x the
   **previous** bar's volume (the current bar's volume is unknown at its open); any remainder
   keeps working.
2. **Intrabar exits.** Stops use the bar's high and low, filling at the open if it gaps
   through. Targets fill at the target, or at the open if better. If both are touched in one
   bar, the **stop** is assumed to have filled first (conservative).
3. **Bar close.** Mark to market. A scheduled roll uses both contracts' closes. The risk
   manager updates daily-loss and drawdown, which can trigger the kill switch.
4. **Decision.** The strategy sees bars 0..i. The order is sized, validated, risk-checked and
   queued for bar i + `latency_bars`. A working order is kept, and its execution clock is not
   reset, while the strategy still needs an order on the same side (entries, exits and
   reversals). A contract roll cancels a working order, so the strategy re-decides one bar
   later.

Guarantees, each covered by unit tests:
* `ts_exec > ts_decision` for every strategy fill;
* no same-bar fills;
* exact cash accounting for slippage, spread and fees;
* partial fills;
* rolls priced on both contracts;
* the kill switch flattens and blocks new risk;
* mixed real/synthetic input is rejected.

## Conservative assumptions where data is insufficient
* **Candles have no queue or book:** market fills pay slippage plus half an assumed spread.
  Limit and target fills need the price to *trade* at the level.
* **Stop and target in the same bar:** the stop is assumed first.
* **Volume participation** defaults to a cap of 10% of bar volume.
* **Tick engine with real data:** no fills on snapshot, stale or halted books; prints *at* a
  resting limit fill only with `touch_fill_prob` (default 0); replayed data cannot reflect
  our own impact.

## Costs
* **NSE:** `ZerodhaFuturesCharges`, dated defaults (see NSE_INTEGRATION.md).
* **CME:** `PerContractCharges` (commission + optional exchange fee).
* **Spread and slippage:** in ticks, with sensitivity studies in the reports.

## Evaluation protocol (`fdsb.trading.evaluation`)
* chronological train / validation / test with fixed boundaries;
* grid search scored on train only (minimum trade count);
* test reported once, next to buy-and-hold;
* metrics on **net** returns, `periods_per_year` annualisation documented per report.
* **Disclosures:**
  * Returns are stamped at the bar close, so the last bar of a period counts in the next
    period.
  * Positions carry across period boundaries.
  * Trade statistics are by entry date and exclude open positions.
  * If no parameter set meets `min_trades`, the choice falls back to all sets.
  * The buy-and-hold benchmark is unlevered and cost-free, so compare it by Sharpe.
  * Monte Carlo starts from equity at the start of the test period and includes the open
    position marked to market.

Reported metrics: CAGR, volatility, Sharpe, Sortino, max drawdown, Calmar, win rate, profit
factor, average trade, expectancy, VaR, CVaR, exposure.

## Statistical validation (`fdsb.simulation`)
* Trade-sequence Monte Carlo (shuffle / bootstrap), drawdown distribution and risk of ruin,
  validated against the closed-form gambler's-ruin result.
* Moving and stationary block bootstrap confidence intervals.
* Sensitivity sweeps over slippage, latency, transaction costs and parameters.
* Execution stress (tick engine).
