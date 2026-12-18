# Known Limitations

## Data
* **No licensed tick data has been ingested.** The CME loader is verified only on Databento's
  public sample records (4 per schema). The Kite adapter is verified only against mocked
  responses.
* **NIFTY results use proxies:**
  * The `^NSEI` cash index (daily) has no futures basis, roll cost at expiry, open interest or
    futures-specific gaps.
  * `NIFTYBEES.NS` (ETF, 5-minute) uses ETF prices and equity-intraday charges.
  * Genuine NIFTY futures candles with OI need Kite credentials.
* The NIFTY lot size of 65 (current) and the 2026 Zerodha charges (STT 0.05% on sells) are
  applied to the whole proxy history. Historical lot sizes and STT rates differed (STT was
  lower), so costs before 2026 are overstated (conservative).
* Yahoo `ES=F` is a raw-spliced continuous front month: quarterly roll gaps appear as price
  moves.
* Yahoo intraday history is limited to about 60 sessions, far too short for statistical
  conclusions.
* Synthetic tick data has a planted signal. Edges measured on it are by construction.

## Execution modelling
* **Candle fills** use next-bar opens plus assumed slippage and spread. There is no book, no
  queue, and no impact beyond a participation cap.
* **Tick engine:** no queue position, hidden liquidity or implied liquidity, and no impact of
  our own trades on later prices. Replayed data does not know about our orders.
* **Kite ticks** are periodic snapshots of 5-level aggregated depth (MBP-5), not every trade
  and not order-level. The aggressor side is unknown.
* **Margin** is a flat percentage of notional, not SPAN.
* **Costs** are dated defaults (2026-12-17). Exchange fees for CME are not modelled by
  default.

## Evaluation conventions
* The return of the last bar of a period is attributed to the next period (returns are stamped
  at the bar close).
* Positions carry across period boundaries.
* Trade statistics exclude positions still open at the end.
* If no parameter set has enough train trades, the choice falls back to all sets.
* The buy-and-hold benchmark is unlevered and cost-free, so it is comparable by Sharpe, not
  CAGR.
* A contract roll cancels a working order (one-bar delay before the strategy re-decides).

## Statistics
* Daily test periods are about 5 years. Bootstrap intervals for Sharpe are wide (roughly
  +/-0.9), so small differences between strategies are not significant.
* The three daily strategy families were chosen a priori (textbook), which introduces
  selection bias.
* Monte Carlo trade resampling assumes independent trades. Stress ranges are assumptions,
  not calibrated distributions.

## Risk engine (T6)
* **Models.** GBM paths (no jumps, constant volatility within a path) and GARCH(1,1) with
  normal innovations only (no Student-t or asymmetric GARCH). On real ES data every normal VaR
  model has too many 99 % exceptions (see `reports/risk_engine.md`).
* **Implied volatility.** One flat implied volatility per underlying (or per contract key);
  stress vol shifts are parallel. No surface, skew or term-structure dynamics; Monte Carlo VaR
  holds implied volatility constant.
* **Horizon effects.** Cash, positions and rates are constant over the horizon; no margin
  calls, financing, rebalancing or intra-horizon hedging. Square-root-of-time scaling is
  offered for parametric estimates only.
* **Historical inputs** are Yahoo front-month closes, not roll-adjusted: roll gaps appear as
  returns in calibration, bootstrap, backtests and historical scenarios.
* **No option history.** Option-portfolio examples use synthetic NIFTY inputs; no historical
  option chain is bundled, so option VaR has not been backtested.
* **Delta-normal VaR** for options is a labelled approximation (no gamma or vega).
* **Statistical power.** Kupiec / Christoffersen tests have low power on short samples; the
  Hill estimator depends on the choice of k.
* **Accounting** uses average cost; FIFO / tax lots are not modelled. Multi-currency
  portfolios are not aggregated (one currency per snapshot).
* **Bootstrap speed.** Each bootstrap path draws a history-length index series and keeps the
  first `horizon` steps (reuse of the existing generators): about 2.5 s for 10,000 paths x 252
  steps on a 3,000-day history. A horizon-length generator would be ~10x faster but changes
  seeded outputs.
* **Not yet implemented** (planned for T7, not started): PSR / DSR, PBO, Newey-West standard
  errors and portfolio allocation.

## Engineering
* Strategies are single-instrument or multi-leg; portfolio risk aggregation is post-trade
  (`fdsb.risk.PortfolioSnapshot`), not a pre-trade limit.
* The tick engine runs at about 50 µs/event in pure Python, so months of MBP-10 data will be
  slow without vectorisation or a compiled core.
* NSE holidays are not built in: pass the published list or rely on missing data.
* The status schema is the authority for CME halts; the session clock alone does not know
  holidays.
* Paper trading uses fixed lots (no volatility sizing) and a 500-bar strategy history (EWMA
  indicators differ slightly from a full-history backtest); the first tick after a reset adds
  no volume.
* Kite `exchange_timestamp` has 1-second resolution: tick times, and therefore paper latency
  on real ticks, are only accurate to the second.
* The Kite client enforces rate limits per client object, not per API key. Order caps
  (400/minute, 5,000/day) and order reconciliation after `OrderStateUnknown` are not
  implemented, because live trading is disabled.
* Paper trading: the last bar of a session completes only when the next session's first
  tick arrives, so a decision can be made at 09:15 from the previous day's final bar. It is
  causal but stale across the overnight gap; a session-boundary bar close is a planned
  refinement.
* `KiteTicker` has not been run against the real endpoint. Behaviour under Kite's real
  disconnect patterns is unverified.
* Live order placement, order reconciliation and postback handling are intentionally not
  enabled or tested.
