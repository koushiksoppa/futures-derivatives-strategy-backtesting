# Interview Preparation

Every answer below refers to code that exists in this repository and to numbers produced by its
reports. Where something is mocked, proxied or synthetic, the answer says so. Saying that
plainly is part of a good answer.

---

## A. Project explanation

**Problem statement.** Build a futures research and trading platform that can take a strategy
idea from raw market data to a statistically honest verdict, and then run it in paper trading.
The work covers ingesting and validating exchange data, simulating execution realistically
(latency, spread, partial fills, fees), evaluating out of sample, quantifying uncertainty, and
enforcing risk limits, for both a US and an Indian futures market.

**Why quantitative trading?** It is an applied statistics problem with an unforgiving feedback
loop. Most apparent edges come from bias: look-ahead, overfitting, ignored costs, or optimistic
fills. A platform that removes those biases is the actual product; strategies are inputs.

**Architecture (one minute version).**
* Adapters turn vendor data into two common formats: tick events and candles.
  * `fdsb.tick.databento` handles CME.
  * `fdsb.india` and `fdsb.brokers.kite` handle NSE.
* A market-agnostic core (`fdsb.trading`) holds contracts, costs, orders, risk, strategies, a
  candle backtester, evaluation and paper trading.
* Separate engines handle tick-level replay (`fdsb.tick.engine`) and the original daily
  portfolio studies (`fdsb.engine`).
* Statistical validation lives in `fdsb.simulation`.
* Strategies never execute, and brokers never decide. See ARCHITECTURE.md.

**Data sources.**
* Databento GLBX.MDP3 for ES: the loader is implemented and verified on public sample
  records; no licensed dataset has been bought.
* Zerodha Kite Connect for NIFTY: implemented and tested with mocks; no credentials yet.
* Yahoo Finance public data: daily futures and index data, 5-minute ES and NIFTYBEES.
* A documented synthetic generator for tick-level engine testing.

**Why CME ES?** It is one of the most liquid futures contracts in the world, with a 0.25-point
tick ($12.50), a deep book, a clean contract specification and high-quality vendor tick data
(Databento MBP-10/MBO). It is the natural benchmark for microstructure work.

**Why NIFTY futures?** NIFTY 50 is India's benchmark index future on NSE, accessible to a
retail account through Zerodha. It tests the platform's portability:
* different sessions (09:15-15:30 IST);
* lot sizes that change by circular (75 to 65 from January 2026);
* monthly expiries read from the instrument master;
* a percentage-based cost structure with STT, stamp duty and GST.

**Why Databento?** It offers normalised, nanosecond-timestamped CME MDP 3.0 data across MBP-10,
MBO, trades, definitions, statistics and status, in one binary format (DBN), with free cost
estimation endpoints. It also exposes flags (F_LAST, F_SNAPSHOT, F_MAYBE_BAD_BOOK) that let you
reconstruct books correctly.

**Why Zerodha Kite Connect?** It is the most widely used retail API in India, with a REST API
for instruments, historical candles with open interest, quotes and orders, plus a binary
WebSocket with 5-level depth. That is everything needed for paper trading now and a controlled
live deployment later.

---

## B. Technical explanation

**Event-driven backtesting.** The engine processes events in time order and lets the strategy
act only on what has already happened. In the tick engine (`fdsb/tick/engine.py`), each event
goes through three steps:
1. Orders whose arrival time is earlier than the event execute against the book as it was at
   arrival.
2. The event updates the book.
3. The strategy sees the result.

Every fill records five timestamps: event, observe, submit, arrival and execution. In the
candle backtester, decisions happen at the bar close and fills at the next bar's open or
later. A unit test shows that a signal using same-day information earns nothing once lagged.

**MBP vs MBO.**
* **MBP (market by price)** gives aggregated size at each price level, e.g. 10 levels in
  Databento MBP-10, or 5 levels in Kite "full" ticks.
* **MBO (market by order)** gives every individual order event (add, cancel, modify, fill)
  with an order id, so you can reconstruct queue position.

I never claim MBO information from MBP or candle data. Kite ticks are periodic MBP-5 snapshots,
not trade-by-trade. One CME-specific detail I implemented: in Databento MBO, Trade and Fill
records do not change the book, because CME sends the book change separately. Applying both
would double-count every execution. A size-down Modify keeps queue priority; a price change or
size increase loses it (`fdsb/tick/book.py`).

**Market microstructure.** This is the study of how prices form from orders: spreads, depth,
order flow and the cost of trading. Features implemented (`fdsb/tick/features.py`):
spread, mid, microprice, L1 and depth imbalance, order-flow imbalance (Cont-Kukanov-Stoikov),
trade-flow imbalance, realized volatility, effective spread, depth and volume.

**Order-book imbalance.** It is (bid size - ask size) / (bid size + ask size), in [-1, 1]. When
bids outweigh asks, the next mid move tends to be up. On the synthetic data the out-of-sample
5-second rank IC was 0.26. That signal was planted by the generator, so it validates the
pipeline, not a real edge.

**Microprice.** It is (bid x ask_size + ask x bid_size) / (bid_size + ask_size): a mid-price
weighted toward the side with *less* size, because that side is more likely to be consumed.
It is a better short-term fair value than the mid.

**Slippage.** The difference between the decision price and the fill price. It is modelled as:
* candles: next-open plus N ticks plus half the spread;
* ticks: walking displayed depth;
* daily engine: square-root impact.

The NIFTY (index proxy) sensitivity study (fixed 5-lot sizing) shows test CAGR falling monotonically from
0.50% at zero slippage to 0.12% at 4 index points.

**Latency.** Time between the market event and your order reaching the exchange. In the tick
study the taker strategy's out-of-sample P&L fell from $19.8k at 0-1 ms to $6.1k at 1 second,
because the information was already priced in. Implementing the latency sweep on candles also
exposed a real bug, now fixed (and a final review found that reversal orders had the same
problem; also fixed with a regression test). Re-issuing the same exit decision every bar reset the working
order's execution clock, so with 2+ bars of latency the exit never filled. A regression test
now covers it.

**Market vs limit orders.**
* A market order crosses the spread and fills now, at an uncertain price.
* A limit order fixes the price but may not fill. Its fills are adversely selected: you get
  filled when the price moves through you.

The engine only fills resting limits on a trade *through* the price, or when the book crosses
it. Prints exactly *at* the price fill only with a configurable probability (default 0),
because without MBO data the queue position is unknown.

**Partial fills.** In the tick engine, market orders walk the displayed depth, and anything
unfilled is cancelled (IOC). In the candle backtester, fills are capped at 10% of bar volume
and the remainder keeps working. In the paper broker, fills consume the 5 depth levels and the
remainder carries to later ticks. Each case has tests.

**Monte Carlo simulation.** I resample the sequence of trade P&Ls to get a distribution of
outcomes instead of one equity curve (`fdsb/simulation/monte_carlo.py`).
* *Shuffling* keeps the final P&L fixed and isolates path risk (drawdowns).
* *Bootstrapping* also varies the outcome.

Risk of ruin is defined explicitly as the probability of touching an equity floor. The code is
validated against the closed-form gambler's-ruin probability: (q/p)^n = 0.1317 for p = 0.6,
n = 5. The main limitation is that resampling assumes independent trades.

**Bootstrap confidence intervals.** Resampling returns with replacement gives the sampling
distribution of a metric. Block bootstraps resample consecutive blocks to keep serial
dependence and volatility clustering:
* the moving block bootstrap uses fixed-length blocks;
* the stationary bootstrap (Politis-Romano) uses geometric block lengths.

Example: the trend system's Sharpe of 0.33 over 14 years of real daily returns has a 95%
interval of about -0.15 to 0.83. A single backtest number hides that.

**Sharpe ratio.** Mean excess return divided by its standard deviation, annualised by
sqrt(periods per year). For futures, P&L is already an excess return, so the risk-free rate
is 0. Its standard error is roughly 1/sqrt(years), which is why 5 years of data cannot separate
0.6 from 0.0.

**Maximum drawdown.** The largest peak-to-trough fall of the compounded equity curve. It is
path-dependent, which is why I also report its Monte Carlo and bootstrap distributions.

**Risk of ruin.** The probability that equity hits a stated floor at any point. In this
project it is always a Monte Carlo estimate under an explicit definition (for example, losing
30% of capital).

**Black-Scholes overview.** It assumes lognormal prices, continuous hedging and constant
volatility. The option price is the cost of the replicating portfolio; for a call,
S N(d1) - K e^{-rT} N(d2). This project uses **Black-76**, the futures version,
F e^{-rT} N(d1) - K e^{-rT} N(d2) with d1 = [ln(F/K) + sigma^2 T/2] / (sigma sqrt T), because the
underlying is a futures price (`fdsb/options/black76.py`). Implied volatility is found with
Brent's method.

**Greeks** (as implemented, and tested against finite differences):
* **Delta** = dV/dF, the hedge ratio: e^{-rT} N(d1) for a call.
* **Gamma** = d²V/dF², the convexity: e^{-rT} φ(d1) / (F sigma sqrt T). Short gamma loses on
  large moves.
* **Theta** = dV/dt, the time decay (per year in code). Short options collect it.
* **Vega** = dV/dsigma (per 1.00 vol in code), the sensitivity to implied volatility.

In the S&P volatility-premium study the delta-hedged short straddle earned +$23.4m of theta
against -$19.0m of gamma. The worst days were 16 Mar 2020, 12 Mar 2020 and 5 Feb 2018, which
were gamma and vega shocks.

**Risk engine (T6, `fdsb.risk`, `fdsb.volatility`, `fdsb.simulation.paths`).**
* *Accounting first.* Every engine run can be reconciled: cash + marked positions = equity, and
  equity - initial = realized + unrealized - fees, per contract. Risk snapshots refuse runs that
  do not reconcile.
* *One valuation function.* `leg_value` (Black-76 / intrinsic) is shared by T5 analytics, Monte
  Carlo pricing, Monte Carlo VaR and stress tests, so a scenario P&L and a Greek can never
  disagree because of two pricing codes.
* *P vs Q.* Real-world (P) paths with a stated drift source are for VaR and drawdowns;
  risk-neutral (Q) paths (futures drift 0) are for pricing. Mixing them raises `MeasureError`.
* *VaR methods.* Historical, parametric (normal / Student-t), delta-normal (labelled an
  approximation for options) and Monte Carlo full revaluation. On a synthetic short strangle the
  1-day 99 % delta-normal VaR is about 1.1k INR against 13.4k by full revaluation - gamma risk.
* *Volatility.* EWMA and GARCH(1,1) by maximum likelihood, checked against Hull's worked
  examples. On real ES data GARCH has the best out-of-sample QLIKE (1.52 vs 1.58 EWMA, 1.70
  rolling), but every normal 99 % VaR model fails Kupiec (43-51 exceptions where 20 were
  expected): volatility updating fixes clustering, not fat tails.
* *Validation without extra packages.* Hull's VaR / EWMA / GARCH examples, Jorion's Kupiec
  regions, a hand-counted Christoffersen example, exact GBM moments and Black-76 for Monte Carlo
  prices.

---

## C. Python explanation

* **NumPy:** vectorised features and Monte Carlo. A whole 10,000 x 1,263 path matrix comes
  from one integer-index draw and a `cumsum`. Strided block indices are used for the bootstrap.
* **Pandas:** time-series alignment, rolling and ewm indicators (causal by construction),
  resampling, and grouping by session.
  * *Pitfall I hit:* pandas 3 infers second or microsecond resolution for parsed timestamps, so
    `astype("int64")` produced 1970 dates. I fixed it with `.as_unit("ns")`.
  * *Pitfall I hit:* Databento's `flags` and `size` columns collide with DataFrame attributes,
    so they must be accessed as `df["flags"]`.
* **DuckDB:** SQL directly over hive-partitioned Parquet (`trade_date=` / `instrument=`), so
  months of ticks can be queried with partition pruning and no load into memory.
* **PyArrow:** Parquet I/O with zstd compression and predicate push-down filters.
* **Matplotlib:** headless (Agg) report figures, regenerated deterministically. Reports
  regenerate byte-identically in a clean environment; changes to a report only happen when the
  underlying code changes (for example the formatting fix in `tick_engine.md` or the review
  fixes to the VWAP study).
* **Pytest:** 356 tests. They use hand-built fixtures with known answers, mocked HTTP and
  WebSocket objects, byte-packed binary fixtures, and causality tests that recompute signals
  on truncated data. Tests that need optional data skip with an explicit reason.
* **Data structures in the engines:**
  * heap of pending orders keyed by arrival time;
  * dicts for live and resting orders;
  * NumPy arrays for book levels (one row per event);
  * L3 book: per-price `dict` of order id -> size, where insertion order is queue priority,
    plus a per-price total for O(1) level sizes;
  * frozen dataclasses for contracts, specs and configs;
  * enums for order types and states.
* **Event processing:** a single loop over sorted events, with explicit checks for F_LAST
  packets, CLEAR, STATUS and stale books.
* **Performance:**
  * the tick engine runs at about 50 µs/event in pure Python (fine for sessions, slow for
    months);
  * the candle backtester handles 17 years of daily bars in about 0.05 s;
  * all features are vectorised, and Black-76 uses `scipy.special.ndtr` instead of
    `norm.cdf`, which made one study 50x faster.
  * I profile before optimising. The next step for months of MBP-10 would be Numba or a
    compiled core for the book loop.

---

## D. Practical interview questions

**How did you collect the data?**
* Daily futures and index data, and 5-minute ES and NIFTYBEES bars, come from Yahoo Finance via
  `yfinance`. These are public, stored as raw CSV snapshots, and labelled as proxies where
  relevant.
* CME tick data would come from Databento DBN files under my licence. A free metadata script
  quotes the cost first.
* NIFTY futures candles with OI, and live ticks, would come from the Kite Connect REST and
  WebSocket APIs with my credentials. The client handles documented rate limits, retries,
  chunking and session expiry.
* None of the licensed data has been purchased yet.

**How did you clean it?**
* Timestamps are normalised to UTC nanoseconds (units inferred and forced).
* Rows are sorted stably and exact duplicates removed. Crossed, locked, non-positive,
  non-monotone and empty books are rejected; for candles, OHLC inconsistency and negative
  volume or OI.
* Out-of-session, missing-bar and sequence-gap counts are reported.
* Stale books (snapshot, post-gap, halted, old quotes) are flagged, not deleted.
* Nothing is ever forward-filled into the data or invented.

**How did you avoid look-ahead bias?**
* Strategies may only use rolling or shifted features, and truncation tests enforce it.
* Fills happen strictly after the decision: next bar open, or after an order-arrival latency
  in the tick engine.
* There are no fills on the event that triggered the order, and no decisions on half-applied
  exchange packets (F_LAST).
* Instrument specifications are looked up "as of" the trade date.
* Parameters are chosen on the train period only; a unit test proves a test-optimal parameter
  cannot win.

**How did you backtest?**
* Tick engine for ES microstructure (synthetic so far, real-format verified).
* Candle backtester for NIFTY and ES strategies: vol-targeted lots, Zerodha or CME costs,
  slippage and spread, participation-capped partial fills, intrabar stops (stop assumed before
  target), session flattening, explicit two-leg rolls, risk manager and kill switch.
* Daily portfolio engine for multi-asset trend and spread studies.

**How did you model transaction costs?**
* NIFTY: `ZerodhaFuturesCharges`, transcribed from Zerodha's charges page with a date
  (brokerage min(0.03%, Rs 20), STT 0.05% sell, NSE 0.00183%, SEBI, stamp 0.002% buy, IPFT,
  GST 18%), with an exact-value unit test.
* CME: per-contract commission.
* Spread and slippage are added in ticks, plus volume participation.
* Every assumption has a sensitivity table. Doubling NIFTY charges takes the momentum
  strategy's test CAGR from +0.41% to -0.22%.

**How did you validate the strategy?** Chronological train / validation / test, with the test
period reported once, next to buy & hold. Then bootstrap intervals, trade-sequence Monte Carlo,
and sensitivity to slippage, latency, costs and parameters. The honest result:
* On the NIFTY index proxy, no strategy beat buy & hold out of sample (best test Sharpe 0.63
  vs 0.65).
* On ES, MA crossover had 0.71 vs 0.52, but on 8 trades.
* All confidence intervals include zero.
* Intraday VWAP reversion was barely positive in train on ES (Sharpe 0.84, profit factor 1.04)
  and lost money in validation (-6.9) and test (-9.6).

**What happens when latency increases?** Edge decays because the signal is priced in before you
arrive. In the tick study, net P&L fell from $19.8k (≤1 ms) to $16.5k (100 ms) to $6.1k (1 s).
In the candle study, extra bars of latency change which trades you get. There, the effect was
noisy rather than monotonic, which is itself informative about how fragile the signal is.

**How do you handle contract expiry?**
* Contracts come from a dated instrument master (Kite dump) or Databento definitions.
* `select_contract` picks the nearest expiry at least N days away and returns the reason.
* `build_contract_series` keeps raw prices for execution and a back-adjusted `signal_close`
  for indicators.
* The backtester rolls at the roll bar's close using *both* contracts' real prices, with
  costs on both legs.
* Different expiries are never silently merged; tests cover the adjustment and a missing roll
  price.

**How would you deploy through Zerodha?**
1. Daily login: request_token, checksum, access token kept in an environment variable.
2. Download and snapshot the instrument dump, then select the contract.
3. Subscribe to the KiteTicker in full mode.
4. Run the PaperTrader on live ticks for weeks.
5. Calibrate slippage and latency from the logs.
6. Replace the flat margin with Kite's margin API, and add order reconciliation and postbacks.
7. Get a review.
8. Only then enable `KiteLiveBroker` with tiny size.

**How do you prevent accidental live orders?**
* `PaperTrader` refuses LIVE mode.
* `KiteLiveBroker` cannot even be constructed unless three independent switches are set:
  `allow_live=True` in code, `FDSB_TRADING_MODE=LIVE`, and
  `FDSB_LIVE_CONFIRM=I_UNDERSTAND_REAL_MONEY`.
* No code path connects the live broker to the paper trader.
* The risk manager has a latching kill switch (loss limits, kill file, error count).
* Credentials live only in environment variables and are masked in every repr and error.

**What are the limitations of your project?** See KNOWN_LIMITATIONS.md. In short:
* No licensed tick data or Kite connectivity yet; NIFTY results use an index proxy.
* The fill models cannot know queue position or our own market impact.
* The margin model is a flat percentage.
* Test periods are short, so intervals are wide.
* The pure-Python tick loop is too slow for months of MBP-10 without optimisation.
* Risk models use GBM / normal GARCH and a flat implied volatility; no option history to backtest option VaR.

---

## Numbers worth remembering (from the reports)

| Topic | Number |
|---|---|
| Tests | 356 passing (Python 3.11.9); some need the public Databento / NSE samples |
| NIFTY index-proxy test Sharpe (MA / momentum / mean reversion / buy & hold) | 0.63 / 0.13 / 0.37 / 0.65 |
| ES test Sharpe (same order) | 0.71 / 0.67 / 0.00 / 0.52 |
| NIFTY index-proxy momentum test Sharpe, 95% stationary bootstrap | -0.96 to +1.20 |
| NIFTY index-proxy momentum Monte Carlo (from test-start equity) | P(loss) 45.7%, P(-30%) 17.1% |
| ES intraday VWAP Sharpe (train / validation / test) | 0.84 / -6.9 / -9.6 |
| Trend system (19 futures) Sharpe 95% bootstrap | about -0.15 to 0.83 |
| Tick engine latency decay (synthetic) | $19.8k (≤1 ms) to $6.1k (1 s) |
| Short-straddle Greek attribution | theta +$23.4m, gamma -$19.0m |
| ES GARCH(1,1), 2015-2026 | alpha 0.174, beta 0.796, persistence 0.970 |
| ES 99 % VaR backtest exceptions (2004 days, 20 expected) | historical 34, EWMA 46, GARCH 43 |
| Futures book 99 % VaR, 1 day / 10 days (historical) | about $16.5k / $42.9k |
| Short-strangle 1-day 99 % VaR: delta-normal vs full revaluation | 1.1k vs 13.4k INR |
| Zerodha futures STT | 0.05% sell side (as of 2026-12-17) |
| NIFTY lot size | 65 from the Jan-2026 series (75 before) |
