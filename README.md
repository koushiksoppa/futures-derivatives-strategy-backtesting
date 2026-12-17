# Futures & Derivatives Strategy Backtesting

An event-driven backtesting and research framework for **futures and options on futures**.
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

## Quick start

```bash
pip install -e .              # or: pip install -r requirements.txt
python -m fdsb trend          # multi-asset trend following
python -m fdsb spreads        # inter-market spreads
python -m fdsb options        # volatility risk premium (Black-76)
python -m fdsb ticks          # tick-level microstructure
python -m fdsb rolls          # continuous-contract construction
python -m fdsb all            # everything -> reports/*.md  (~30 s)
python -m fdsb download       # refresh the data snapshot
pytest                        # 17 unit tests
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

## Data and limitations

* `data/raw/futures_*.csv`: daily OHLCV for 19 front-month futures from Yahoo Finance (2010-2026).
  `vix_spx.csv` holds the S&P 500 index and VIX.
* Yahoo continuous futures are **not roll-adjusted**. Trend results are affected less (roll gaps
  are small relative to multi-week trends) than spreads. Use the `rolls` module with
  per-contract data for production research.
* Margins in `contracts.py` are indicative round numbers.
* The options study uses VIX-derived implied vol and the index level as the underlying, not
  traded option quotes. Assumptions are parameters, and their sensitivity is reported.
* Tick data is synthetic (see above).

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
├── analytics/metrics.py      # Sharpe, Sortino, Calmar, VaR/CVaR, crisis-period analysis
├── reporting/                # charts + markdown reports
├── pipelines.py              # end-to-end studies
└── __main__.py               # CLI
tests/test_fdsb.py            # engine accounting, causality, Black-76 vs finite differences, rolls, ticks
reports/                      # generated reports and figures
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
