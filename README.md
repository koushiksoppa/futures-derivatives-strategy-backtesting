# Futures & Derivatives Strategy Backtesting

A futures research, backtesting and **paper-trading** platform for two markets:
**CME E-mini S&P 500 (ES)** via Databento GLBX.MDP3, and **NSE NIFTY 50 futures** via Zerodha
Kite Connect. Market-specific adapters feed a shared engine: one strategy interface, one risk
manager, one order model and one evaluation protocol. Live trading is disabled.

> **Status (honest summary).** The research engines, strategies, risk management, Monte Carlo,
> paper trading and both market adapters are implemented and covered by 280 tests. Results so
> far use real **public** data (Yahoo Finance daily and 5-minute, including a NIFTY *index*
> proxy) and clearly labelled **synthetic** tick data. No licensed Databento tick data and no
> Kite credentials were available, so the CME tick loader is verified on Databento's public
> sample records only, and the Kite adapter against mocked responses only. No strategy shows a
> statistically convincing out-of-sample edge (see results 9).

**Documentation:**
[Architecture](docs/ARCHITECTURE.md) | [Data provenance](docs/DATA_PROVENANCE.md) |
[CME integration](docs/CME_INTEGRATION.md) | [NSE integration](docs/NSE_INTEGRATION.md) |
[Kite setup](docs/KITE_SETUP.md) | [Strategies](docs/STRATEGY_METHODOLOGY.md) |
[Backtesting](docs/BACKTESTING_METHODOLOGY.md) | [Risk](docs/RISK_MANAGEMENT.md) |
[Testing](docs/TESTING.md) | [Paper trading](docs/PAPER_TRADING.md) |
[Limitations](docs/KNOWN_LIMITATIONS.md) | [Tick engine](docs/TICK_ENGINE.md) |
[Interview preparation](docs/INTERVIEW_PREPARATION.md)

The original research framework for **futures and options on futures** is event-driven.
It simulates trading at the level of individual contracts (multipliers, tick sizes, commissions,
slippage, market impact, daily variation margin, margin limits) and uses that engine to study
four strategy families:

1. **Multi-asset trend following** across 19 futures (equity indices, rates, energy, metals,
   agriculture, FX)
2. **Inter-market spread mean reversion** (Treasury curve, gold/silver, S&P/Nasdaq, corn/wheat,
   EUR/GBP)
3. **Options volatility risk premium**: Black-76 pricing, Greeks and delta-hedged short straddles,
   with daily Greek P&L attribution
4. **Tick-by-tick microstructure**: order-book imbalance signals, latency and fee sensitivity,
   time/tick/volume/dollar bars

Since v1.1 / v2.0 it also includes:

5. **An event-driven tick-by-tick engine** (`fdsb.tick`): standard L1 / L2 (MBP-N) / L3 (MBO)
   event schema, data validation, Parquet + DuckDB storage, market and limit orders, multi-level
   depth consumption, partial fills, five-stage order timestamps, latency, slippage and fees
6. **Monte Carlo and statistical risk simulation** (`fdsb.simulation`): trade-sequence Monte
   Carlo, risk of ruin, moving / stationary block bootstrap confidence intervals, and execution
   stress testing

7. **CME Databento integration** (`fdsb.tick.databento`): DBN loader for mbp-10, trades, mbo,
   definition, statistics and status; F_LAST packet gating, CLEAR / STATUS / snapshot handling,
   CME L3 semantics, dated symbology, CME sessions
8. **NSE adapter and Zerodha Kite Connect** (`fdsb.india`, `fdsb.brokers.kite`): dated instrument
   master, expiry-aware contract selection and explicit rolls, NSE sessions, Zerodha charges,
   Kite REST (historical with OI, instruments, quotes), a WebSocket ticker (binary parser,
   reconnects) and a guarded live broker
9. **Candle strategies with chronological evaluation** (`fdsb.trading`): MA crossover, momentum,
   mean reversion, VWAP reversion and depth imbalance; train / validation / test protocol, risk
   manager with kill switch, sensitivity analysis
10. **Paper trading** (`fdsb.trading.paper`): the same strategy and risk path as the backtester,
    a depth-aware paper broker, JSONL execution log and kill switch. PAPER mode only.

It also covers **contract roll mechanics** (back-adjusted and ratio-adjusted continuous
contracts) and shows why naive continuous series produce misleading backtests.

---

## Architecture

```
                 ┌──────────────┐  MarketEvent   ┌────────────┐  SignalEvent (target contracts)
  bars (OHLCV) ─►│  Backtester  │───────────────►│  Strategy  │──────────────┐
                 └──────┬───────┘                └────────────┘              ▼
                        │ mark-to-market                               ┌────────────┐
                        │ (variation margin)                           │ Portfolio  │ margin cap,
                        ▼                                              │            │ position buffer
                 ┌──────────────┐   FillEvent    ┌──────────────┐ Order└─────┬──────┘
                 │  Portfolio   │◄───────────────│  Execution   │◄──────────┘
                 └──────────────┘                └──────────────┘
                                   next-bar open + slippage ticks + sqrt impact + commission
```

* **Contract-level P&L.** P&L is contracts × price change × multiplier, settled daily. It never
  uses percentage returns, so the engine handles WTI crude settling at **-$37.63 on 20 April 2020**
  correctly (there is a unit test for it).
* **No look-ahead.** Decisions are made at the close of bar *t* and filled at the open of bar
  *t + latency*. A causality test recomputes every signal on truncated data and checks it is
  identical.
* **Execution costs.** Slippage is 1 tick plus a square-root market-impact term in order size
  relative to 20-day volume, and commission is $2 per contract per side.
* **Risk controls.** Positions are sized to a volatility target (EWMA dollar volatility per
  contract, with an instrument diversification multiplier). The whole book is scaled down if
  initial margin would exceed 50% of equity, and a 10% position buffer suppresses small trades.

## Quick start (Windows PowerShell)

Tested on **Python 3.11.9**.

```powershell
cd futures-derivatives-strategy-backtesting   # your clone of the repository
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-lock.txt
pip install -e . --no-deps
pip install -r requirements-databento.txt   # optional (after -e): Databento reader
python scripts\fetch_databento_samples.py  # optional: public Apache-2.0 samples for 4 tests
pytest -q                                   # 280 tests
python -m fdsb india                        # NIFTY vs ES candle strategies  -> reports\india_nifty_strategies.md
python -m fdsb paper                        # paper-trading demo (synthetic) -> reports\paper_trading_demo.md
python -m fdsb all                          # every report (~13 minutes)
```

Equivalent POSIX commands:

```bash
python -m venv .venv
source .venv/bin/activate                 # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements-lock.txt      # exact, tested dependency versions
pip install -e . --no-deps                # makes `python -m fdsb` importable
```

`requirements.txt` / `pyproject.toml` hold minimum versions (`pip install -e ".[dev]"` resolves
them yourself). Historical research and backtesting need no broker packages: `requests` and
`websockets` are only for the optional Kite live adapter (`pip install -e ".[kite]"`). Without the editable install, prefix commands with `PYTHONPATH=src`.

```bash
python -m fdsb trend          # multi-asset trend following                (~30 s)
python -m fdsb spreads        # inter-market spreads
python -m fdsb options        # volatility risk premium (Black-76)
python -m fdsb ticks          # tick-level microstructure (vectorised study)
python -m fdsb rolls          # continuous-contract construction
python -m fdsb tickengine     # event-driven tick backtest, features, latency (~5 min)
python -m fdsb montecarlo     # Monte Carlo, bootstrap, execution stress     (~8 min; run tickengine first)
python -m fdsb all            # everything above, in order -> reports/*.md (~15 min)
python -m fdsb download       # refresh the daily data snapshot
python -m fdsb india          # NIFTY 50 vs ES candle strategies (~15 s)
python -m fdsb paper          # paper-trading demo on synthetic Kite-format ticks (~20 s)
pytest                        # 280 tests (some need the public Databento / NSE samples - see below)
```

---

## Results

### 1. Multi-asset trend following (2013-2026, 15% vol target, net of costs)

| | Trend (EWMA ensemble) | Donchian 55/20 | Long-only risk parity | S&P 500 futures |
|---|---|---|---|---|
| CAGR | 4.6% | -0.3% | 2.2% | 11.8% |
| Sharpe | 0.33 | 0.04 | 0.21 | 0.74 |
| Max drawdown | -41.4% | -36.2% | -47.2% | -34.5% |
| Correlation to S&P 500 | **0.02** | -0.07 | 0.46 | 1.00 |

**Crisis alpha**: cumulative return during stress periods.

| | Trend | Donchian | S&P 500 futures |
|---|---|---|---|
| COVID crash (Feb-Mar 2020) | **+18.6%** | +13.9% | -34.1% |
| 2022 inflation / rate shock | **+39.5%** | +10.5% | -18.4% |
| Q4 2018 sell-off | -5.0% | +3.8% | -19.8% |

The trend system is uncorrelated with equities on average and pays off in prolonged sell-offs,
which is the reason managed-futures strategies are held. Its stand-alone Sharpe is modest,
consistent with the industry's weak 2013-2019 period. Execution matters: each extra tick of
slippage costs about 0.8% of CAGR (5.4% at 0 ticks, 2.1% at 4 ticks).

![Trend](reports/figures/trend_equity.png)

### 2. Options on futures - volatility risk premium (2010-2026)

ATM implied vol (0.9 × VIX) exceeded subsequently realised 21-day S&P 500 volatility on
**75% of days**, by 1.8 vol points on average. A monthly short ATM straddle programme
(short notional = 50% of equity) results:

| | Delta-hedged | Unhedged | S&P 500 |
|---|---|---|---|
| CAGR | 1.7% | 2.6% | 11.2% |
| Sharpe | **0.68** | 0.47 | 0.70 |
| Max drawdown | -7.0% | -12.8% | -33.9% |
| Skew | **-4.9** | -0.3 | -0.4 |

**Greek P&L attribution (delta-hedged, $m):** theta **+23.4**, gamma **-19.0**, vega -0.7,
costs -1.7, delta/hedge cancel (+1.5 / -1.5). The premium comes from time decay exceeding
the cost of realised moves. Delta hedging removes direction but not crash risk: the worst days
(16 Mar 2020, 12 Mar 2020, 5 Feb 2018 "Volmageddon") are gamma and vega shocks. The report also
includes a sensitivity grid over the IV/VIX assumption and position size.

![Greek attribution](reports/figures/greek_attribution.png)

### 3. Tick-level microstructure (synthetic order book)

On 1M+ quote and trade events, an order-book-imbalance strategy that crosses the spread was
calibrated on session 1 and tested on sessions 2-5:

| Latency | 0 ms | 100 ms | 500 ms | 1 s |
|---|---|---|---|---|
| Avg gross edge (ticks) | 1.73 | 1.57 | 1.40 | 1.04 |
| Net $ / trade | 20.9 | 19.0 | 16.8 | 12.3 |

The edge decays steadily as latency grows, because the information in the book is already
priced by the time a slow order arrives. Activity-based bars give near-Gaussian returns
(Jarque-Bera 4.2 for dollar bars vs 44.7 for 1-minute time bars).

> The tick data is **synthetic**, from a fully documented generator
> (`fdsb/microstructure/ticks.py`). These numbers demonstrate the backtesting mechanics, not a
> real-market edge. `load_ticks()` accepts real bid/ask/trade files in the same format.

### 4. Roll mechanics and continuous contracts

On a synthetic contango term structure (cost of carry with a mean-reverting convenience yield):

| | Points |
|---|---|
| Actual P&L from holding and rolling the front contract | -4.26 |
| Back-adjusted continuous series | **-4.26** |
| Raw splice (what free "continuous" feeds provide) | +7.72 |
| Spot price change | +7.08 |

A raw splice books the roll gaps as profit. Here it reports a gain where the trader actually
lost money to negative roll yield.

### 5. Inter-market spreads

Five dollar-neutral spreads with rolling hedge ratios produced no robust edge after costs
(equal-weight portfolio Sharpe -0.16). The cause traces back to section 4: Yahoo's front-month
series are raw splices, so quarterly roll gaps (rates, equity indices, FX) appear as fake spread
dislocations. Rebuilding on back-adjusted per-contract data is the obvious next step.

---

### 6. Event-driven tick engine (synthetic order book, out of sample)

Four 2-hour synthetic sessions (596k MBP-5 quote and trade events, labelled `synthetic=True`).
Strategy parameters were chosen on session 1; sessions 2-4 are out of sample. The strategy
trades the EWMA of L1 order-book imbalance, 1 ES contract, $2/contract/side.

| | Taker (market orders) | Maker (join touch, limit) |
|---|---|---|
| Round trips | 1,263 | 975 |
| Net P&L | $19,790 | $9,838 |
| Win rate / profit factor | 57.9% / 1.62 | 53.5% / 1.36 |
| Fees | $5,054 | $3,900 |
| Limit-order fill ratio | - | 50.3% |

| Order latency | 0-1 ms | 100 ms | 500 ms | 1 s |
|---|---|---|---|---|
| Net P&L (taker) | $19,790 | $16,488 | $12,345 | $6,138 |

Out of sample, L1 imbalance has a 5-second rank IC of 0.26 against the future mid change. The
edge exists **by construction** of the generator, so these numbers verify the engine and the
workflow; they are not evidence of a real-market edge. Every fill records `ts_event`,
`ts_observe`, `ts_submit`, `ts_arrival` and `ts_exec`. See
[reports/tick_engine.md](reports/tick_engine.md) and [docs/TICK_ENGINE.md](docs/TICK_ENGINE.md).

### 7. Monte Carlo and statistical risk

* **Block bootstrap on real data.** The trend system's Sharpe of 0.33 (3,507 daily returns) has a
  95% stationary-bootstrap interval of **-0.15 to 0.83**, and 9.3% of resamples have a Sharpe at
  or below zero. Its -41% max drawdown has an interval of -67% to -25%. Fourteen years of data
  cannot statistically separate this system from zero skill, which a single backtest number
  hides.
* **Trade-sequence Monte Carlo** (synthetic taker trades, $50k capital, 10,000 paths). The
  5th-percentile terminal P&L is $14.7k and the 95th-percentile drawdown is -$1.6k. Adding one
  extra tick of cost per round trip raises the probability of ending with a loss from 0% to
  9.9%. Risk of ruin, defined as touching a 30% loss, is 0% in every case.
* **Execution stress** (synthetic session 2). One tick of extra slippage, or a spread 1 tick
  wider, turns +$8.8k into -$1.7k. 15 of 20 random degraded-execution scenarios lose money. The
  edge is thinner than the spread.

See [reports/monte_carlo_risk.md](reports/monte_carlo_risk.md).

### 8. Real ES tick-data integration (CME Globex MDP 3.0 via Databento): Phase 1

`fdsb.tick.databento` reads Databento DBN files (mbp-10, trades, mbo, definition,
statistics, status) for individual ES expiries into the tick schema. It preserves exchange
and capture timestamps, venue sequence numbers, instrument ids with dated symbology, flags,
contract expiry and CME trade dates. The engine never acts on half-applied exchange events
(F_LAST), handles book clears and trading halts, and refuses stale books. Real and synthetic
data are stored and replayed separately.

**Status:** the loader is verified only for format compatibility, on Databento's public
sample records (ESH1, 2020-12-28). No licensed ES dataset has been ingested, so there is no
real-market tick validation yet. Licensed data is never committed. To run the fixture tests,
and for the free cost-quote procedure:

```bash
pip install -r requirements-databento.txt   # after pip install -e . (see note in that file)
python scripts/fetch_databento_samples.py      # public Apache-2.0 samples -> git-ignored folder
pytest tests/test_databento.py
```

Details: [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md).

NSE historical F&O order and trade files (NSE Data & Analytics) are parsed by
`fdsb.india.nse_hist`, built from NSE's specification v1.19 and checked on NSE's official
sample (600,000 genuine records). The sample is not committed; fetch it for the tests with
`python scripts/fetch_nse_samples.py`. `fdsb.india.nse_book` rebuilds per-contract order
books from those files (0 crossed books and a 100% passive-price check on the sample). No
licensed NSE dataset has been ingested yet. Details:
[docs/NSE_HISTORICAL_DATA.md](docs/NSE_HISTORICAL_DATA.md).

### 9. NIFTY 50 vs CME ES: candle strategies (real public data, net of costs)

Daily bars 2010-2026. Parameters chosen on **train** (2010-2018) only, checked on
**validation** (2019-2021), reported once on **test** (2022-2026). Volatility-targeted lot
sizing; Zerodha charges (NIFTY) or $2/contract (ES); slippage and spread assumptions; risk
limits with a drawdown kill switch. NIFTY uses the **cash index as a futures proxy**.

| Test-period Sharpe | MA crossover | Momentum | Mean reversion | Buy & hold |
|---|---|---|---|---|
| NIFTY 50 (index proxy) | 0.63 | 0.13 | 0.37 | **0.65** |
| CME ES (front month) | **0.71** | 0.67 | 0.00 | 0.52 |

* **NIFTY (index proxy):** no strategy beats buy & hold.
* **ES:** trend strategies edge buy & hold, but on only 8-25 trades.
* **Uncertainty:** for the NIFTY (index proxy) momentum strategy, the 95% stationary-bootstrap
  interval on test Sharpe is **-0.96 to +1.20**.
* **Conclusion:** none of these differences is statistically meaningful.
* **Robustness:** sensitivity tables (fixed 5-lot sizing, to isolate one variable) show
  returns falling monotonically with slippage and charges.
* **Intraday VWAP reversion:** real ES and NIFTYBEES 5-minute data, ~60 sessions, VWAP reset at
  each session open (17:00 CT for CME, 09:15 IST for NSE). It **loses money out of sample** in
  both markets. ES is barely positive in train (Sharpe 0.84, profit factor 1.04), then negative in
  validation (-6.9) and test (-9.6). NIFTYBEES is negative in every period (test -4.6).
* **Monte Carlo (NIFTY proxy momentum, test trades + open position, from test-start equity):**
  45.7% probability of a loss and 17.1% probability of touching -30%.

Full tables, train/validation/test, Monte Carlo and monthly returns:
[reports/india_nifty_strategies.md](reports/india_nifty_strategies.md).

### 10. Paper trading (synthetic ticks, PAPER mode)

* **Path tested:** Kite-format ticks (5-level depth) -> bar builder -> same strategy and risk
  path as the backtester -> depth-aware paper broker with 50 ms latency -> JSONL log.
* **Demo:** two synthetic sessions, 20 paper fills, no new entries from the 15:20 cut-off, flat at session end, no live orders
  possible.
* **Next step:** with Kite credentials the same trader runs on the live WebSocket feed (still
  paper execution). See [docs/PAPER_TRADING.md](docs/PAPER_TRADING.md) and
  [reports/paper_trading_demo.md](reports/paper_trading_demo.md).

## Data and limitations

* `data/raw/futures_*.csv`: daily OHLCV for 19 front-month futures from Yahoo Finance (2010-2026).
  `vix_spx.csv` holds the S&P 500 index and VIX.
* Yahoo continuous futures are **not roll-adjusted**. Trend results are affected less (roll gaps
  are small relative to multi-week trends) than spreads. Use the `rolls` module with
  per-contract data for production research.
* Margins in `contracts.py` are indicative round numbers.
* The options study uses VIX-derived implied vol and the index level as the underlying, not
  traded option quotes. Assumptions are parameters, and their sensitivity is reported.
* Tick data is synthetic (see above). The tick engine does not model queue position, hidden
  liquidity or the impact of our own trades on later prices; replayed snapshots do not know
  about our orders (see [docs/TICK_ENGINE.md](docs/TICK_ENGINE.md)).
* Monte Carlo trade resampling assumes independent trades; stress-test ranges are assumptions,
  not calibrated probabilities.

## Project structure

```
src/fdsb/
├── contracts.py              # contract specs: multiplier, tick, margin, commission (CME/CBOT/NYMEX/COMEX/NSE)
├── data.py                   # data snapshot + Yahoo Finance download
├── rolls.py                  # roll schedules, back/ratio-adjusted continuous series, term-structure model
├── engine/                   # events, execution simulator, portfolio accounting, backtest loop
├── strategies/               # vol-target sizing, EWMA trend ensemble, Donchian, spread mean reversion
├── options/                  # Black-76 price/Greeks/implied vol, short-straddle VRP study
├── microstructure/           # tick generator/loader, bar sampling, imbalance strategy + latency sweep
├── tick/                     # tick-by-tick engine
│   ├── schema.py             #   standard L1/L2/L3 event schema + vendor provenance columns
│   ├── databento.py          #   Databento DBN (CME MDP 3.0) loader, field mapping, ingestion
│   ├── instruments.py        #   dated definitions, symbology, front-month rule
│   ├── sessions.py           #   CME trade date and session phases (America/Chicago)
│   ├── storage.py            #   real / synthetic separated Parquet store + manifests
│   ├── validation.py         #   timestamp normalisation, duplicates, ordering, invalid quotes
│   ├── io.py                 #   Parquet, DuckDB, CSV ingestion, labelled synthetic adapter
│   ├── book.py               #   L3 market-by-order reconstruction (CME semantics) -> MBP-N
│   ├── engine.py             #   event loop, market/limit orders, latency, fills, accounting
│   ├── features.py           #   spread, microprice, imbalance, OFI, trade flow, realized vol
│   ├── research.py           #   chronological predictive-power evaluation
│   └── strategies.py         #   order-book imbalance strategy (taker / maker)
├── events/                   # market-independent event layer (labels, contract identity, provenance,
│                             #   raw store, provider adapters, exchange calendars, exchange-aware
│                             #   Parquet/DuckDB store, data-quality report and gate, chronological
│                             #   multi-source replay) - docs/EVENT_DATA.md
├── simulation/               # monte_carlo.py, bootstrap.py, execution_stress.py
├── trading/                  # market-agnostic core: contracts, candles, costs, orders, risk,
│                             #   bar strategies, candle backtester, evaluation, paper trading, replay
├── india/                    # NSE: historical order/trade adapter, order-book reconstruction,
│                             #   instrument master, F&O contract master (CE/PE, dated specs, tokens,
│                             #   chains), exchange calendar, sessions, Kite candles, contract series, proxies
├── brokers/kite/             # Kite Connect: credentials, REST, WebSocket ticker, guarded live broker
├── analytics/metrics.py      # CAGR, Sharpe, Sortino, Calmar, drawdown, VaR/CVaR, win rate, profit factor
├── reporting/                # charts + markdown reports
├── pipelines.py              # end-to-end studies (daily data)
├── pipelines_tick.py         # tick engine + Monte Carlo studies
├── pipelines_india.py        # NIFTY / ES candle strategies, paper-trading demo
└── __main__.py               # CLI
tests/                        # 280 tests: engines, causality, Black-76, rolls, tick engine, simulation,
                              #   Databento, trading core, NSE adapter, Kite (mocked), paper trading,
                              #   event layer, NSE calendar / contracts, event store, data quality,
                              #   NSE historical data adapter, Databento / vendor CSV / Kite adapters,
                              #   replay, NSE order-book reconstruction
scripts/                      # fetch public Databento samples and NSE's official F&O sample, free cost quotation
docs/TICK_ENGINE.md           # design notes: framework choice, schema, fill model, limitations
docs/DATA_PROVENANCE.md       # data sources, licensing, real/synthetic separation, ingestion
reports/                      # generated reports and figures (reports/data = cached tick results)
```

## Related

[quant-trading-analytics-platform](https://github.com/koushiksoppa/quant-trading-analytics-platform):
equity factor research, statistical arbitrage, portfolio construction and ML stock selection on
the NIFTY 50 universe.

---

## Author

**Koushik Soppa**
Aspiring Quantitative Researcher | Data Analyst | Trading Systems
GitHub: https://github.com/koushiksoppa

## License

MIT - see [LICENSE](LICENSE).
