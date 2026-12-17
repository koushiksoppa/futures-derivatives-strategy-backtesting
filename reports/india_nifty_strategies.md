# Candle Strategies: NIFTY 50 vs CME E-mini S&P 500

**Data class: REAL, public (Yahoo Finance).** NIFTY results use the NIFTY 50 *index* as a proxy for NIFTY futures - genuine futures candles with open interest require Kite Connect credentials, which were not available. No synthetic data appears in this report.

Protocol: every parameter set runs over the full history; parameters are chosen on the **train** period only (2010-01-01 to 2018-12-31), checked on **validation** (2019-01-01 to 2021-12-31) and reported once on **test** (2022-01-01 onwards). Sizing: 15% volatility target in whole lots, risk limits (10 lots, 4x gross, 60% margin use at 12% margin, 35% drawdown kill switch). Signals at the daily close, fills at the next open.

Evaluation details: returns are stamped at the bar *close*, so the return of the last bar of a period is attributed to the next period; positions carry across period boundaries (no forced exit); trade statistics are assigned by entry date and exclude positions still open; if no parameter set has >= 5 train trades the choice falls back to all sets. The buy-and-hold benchmark is unlevered and cost-free, so compare it by Sharpe, not CAGR. Today's Zerodha charges (STT 0.05% on sells) and today's NIFTY lot size (65) are applied to the whole history, which is conservative for costs before 2026.


## NIFTY 50 (index proxy)

Data validation: rows_in=4164, rows_out=4164, duplicates=0, out_of_order=0, invalid_timestamps=0, ohlc_inconsistent=0, nonpositive_prices=0, negative_volume=0, negative_oi=0, outside_session=0, missing_bars=0


## NIFTY 50 (index proxy) - ma_crossover

| Field | Value |
|---|---|
| Instrument | NIFTY 50 (index proxy) |
| Exchange | NSE (index) |
| Date range | 2010-01-04 to 2026-12-16 (4,164 bars) |
| Data source | Yahoo Finance ^NSEI daily (index level used as a futures proxy) |
| Data class | **REAL** (public) |
| Strategy | ma_crossover, chosen on train: {'fast': 10, 'slow': 100, 'allow_short': False} |
| Execution | next-day open; slippage 1.0 index point + half of an assumed 0.5-point spread per side; lot size 65 (NIFTY, Jan-2026 series) applied to the whole history; multiplier Rs1/point |
| Fees | Zerodha futures charges as of 2026-12-17 (brokerage min(0.03%, Rs20), STT 0.05% sell, NSE txn 0.00183%, SEBI Rs10/cr, stamp 0.002% buy, IPFT, GST 18%) |
| Limitations | see Limitations section |


|  | train | validation | test | test: buy & hold |
|---|---|---|---|---|
| CAGR | 4.66% | 11.62% | 6.01% | 8.40% |
| Volatility | 8.49% | 9.77% | 10.04% | 13.85% |
| Sharpe | 0.579 | 1.175 | 0.631 | 0.651 |
| Sortino | 0.837 | 1.719 | 0.888 | 0.929 |
| Max Drawdown | -18.77% | -8.12% | -14.56% | -16.47% |
| Calmar | 0.248 | 1.432 | 0.413 | 0.510 |
| Trades | 17.000 | 5.000 | 12.000 | - |
| Win Rate | 41.18% | 40.00% | 33.33% | - |
| Profit Factor | 2.672 | 9.802 | 2.477 | - |
| Avg Trade | 141419.211 | 574542.888 | 258269.972 | - |
| Expectancy | 141419.211 | 574542.888 | 258269.972 | - |
| VaR 99% | 1.57% | 1.59% | 1.74% | 2.20% |
| Exposure | 65.52% | 82.54% | 66.99% | 99.92% |

Top of the train-period grid (18 parameter sets, 18 with >= 5 train trades). Validation is shown for transparency; it did not influence the choice:

|  | train_Sharpe | train_trades | validation_Sharpe | validation_trades |
|---|---|---|---|---|
| (10, 100, False) | 0.579 | 17.000 | 1.175 | 5.000 |
| (50, 100, False) | 0.478 | 9.000 | 0.997 | 3.000 |
| (50, 150, False) | 0.344 | 8.000 | 1.118 | 3.000 |
| (20, 200, False) | 0.321 | 11.000 | 1.228 | 2.000 |
| (50, 150, True) | 0.313 | 9.000 | -0.718 | 0.000 |
| (50, 200, False) | 0.284 | 9.000 | 1.073 | 2.000 |


## NIFTY 50 (index proxy) - momentum

| Field | Value |
|---|---|
| Instrument | NIFTY 50 (index proxy) |
| Exchange | NSE (index) |
| Date range | 2010-01-04 to 2026-12-16 (4,164 bars) |
| Data source | Yahoo Finance ^NSEI daily (index level used as a futures proxy) |
| Data class | **REAL** (public) |
| Strategy | momentum, chosen on train: {'lookback': 20, 'allow_short': False} |
| Execution | next-day open; slippage 1.0 index point + half of an assumed 0.5-point spread per side; lot size 65 (NIFTY, Jan-2026 series) applied to the whole history; multiplier Rs1/point |
| Fees | Zerodha futures charges as of 2026-12-17 (brokerage min(0.03%, Rs20), STT 0.05% sell, NSE txn 0.00183%, SEBI Rs10/cr, stamp 0.002% buy, IPFT, GST 18%) |
| Limitations | see Limitations section |


|  | train | validation | test | test: buy & hold |
|---|---|---|---|---|
| CAGR | 3.10% | 12.46% | 0.81% | 8.40% |
| Volatility | 8.26% | 9.04% | 9.20% | 13.85% |
| Sharpe | 0.412 | 1.345 | 0.134 | 0.651 |
| Sortino | 0.567 | 1.955 | 0.182 | 0.929 |
| Max Drawdown | -16.10% | -8.93% | -26.68% | -16.47% |
| Calmar | 0.193 | 1.395 | 0.030 | 0.510 |
| Trades | 97.000 | 36.000 | 56.000 | - |
| Win Rate | 40.21% | 38.89% | 39.29% | - |
| Profit Factor | 1.402 | 3.015 | 0.909 | - |
| Avg Trade | 15786.553 | 74856.447 | -9317.790 | - |
| Expectancy | 15786.553 | 74856.447 | -9317.790 | - |
| VaR 99% | 1.49% | 1.54% | 1.68% | 2.20% |
| Exposure | 62.70% | 72.80% | 62.50% | 99.92% |

Top of the train-period grid (8 parameter sets, 8 with >= 5 train trades). Validation is shown for transparency; it did not influence the choice:

|  | train_Sharpe | train_trades | validation_Sharpe | validation_trades |
|---|---|---|---|---|
| (20, False) | 0.412 | 97.000 | 1.345 | 36.000 |
| (250, False) | 0.346 | 22.000 | 0.847 | 6.000 |
| (120, False) | 0.345 | 44.000 | -0.864 | 11.000 |
| (60, False) | 0.253 | 56.000 | 1.341 | 14.000 |
| (250, True) | -0.504 | 17.000 | - | 0.000 |
| (120, True) | -0.545 | 9.000 | - | 0.000 |


## NIFTY 50 (index proxy) - mean_reversion

| Field | Value |
|---|---|
| Instrument | NIFTY 50 (index proxy) |
| Exchange | NSE (index) |
| Date range | 2010-01-04 to 2026-12-16 (4,164 bars) |
| Data source | Yahoo Finance ^NSEI daily (index level used as a futures proxy) |
| Data class | **REAL** (public) |
| Strategy | mean_reversion, chosen on train: {'lookback': 20, 'entry_z': 2.5, 'allow_short': False} |
| Execution | next-day open; slippage 1.0 index point + half of an assumed 0.5-point spread per side; lot size 65 (NIFTY, Jan-2026 series) applied to the whole history; multiplier Rs1/point |
| Fees | Zerodha futures charges as of 2026-12-17 (brokerage min(0.03%, Rs20), STT 0.05% sell, NSE txn 0.00183%, SEBI Rs10/cr, stamp 0.002% buy, IPFT, GST 18%) |
| Limitations | see Limitations section |


|  | train | validation | test | test: buy & hold |
|---|---|---|---|---|
| CAGR | 0.32% | 2.43% | 1.99% | 8.40% |
| Volatility | 3.51% | 4.41% | 5.72% | 13.85% |
| Sharpe | 0.108 | 0.566 | 0.372 | 0.651 |
| Sortino | 0.159 | 0.854 | 0.626 | 0.929 |
| Max Drawdown | -9.40% | -4.09% | -5.52% | -16.47% |
| Calmar | 0.034 | 0.593 | 0.360 | 0.510 |
| Trades | 12.000 | 5.000 | 9.000 | - |
| Win Rate | 58.33% | 80.00% | 77.78% | - |
| Profit Factor | 1.246 | 2.666 | 2.256 | - |
| Avg Trade | 11739.493 | 74883.764 | 61463.989 | - |
| Expectancy | 11739.493 | 74883.764 | 61463.989 | - |
| VaR 99% | 0.77% | 0.65% | 0.95% | 2.20% |
| Exposure | 5.59% | 5.28% | 8.17% | 99.92% |

Top of the train-period grid (12 parameter sets, 10 with >= 5 train trades). Validation is shown for transparency; it did not influence the choice:

|  | train_Sharpe | train_trades | validation_Sharpe | validation_trades |
|---|---|---|---|---|
| (20, 2.5, False) | 0.108 | 12.000 | 0.566 | 5.000 |
| (10, 2.5, False) | -0.112 | 2.000 | - | 0.000 |
| (20, 1.5, False) | -0.121 | 54.000 | 0.774 | 18.000 |
| (10, 2.0, False) | -0.124 | 44.000 | 1.731 | 19.000 |
| (20, 2.0, False) | -0.125 | 32.000 | 0.286 | 11.000 |
| (10, 2.0, True) | -0.160 | 89.000 | 1.288 | 33.000 |

![](figures/india_nifty_test_equity.png)


## CME ES (continuous front month)

Data validation: rows_in=4265, rows_out=4265, duplicates=0, out_of_order=0, invalid_timestamps=0, ohlc_inconsistent=0, nonpositive_prices=0, negative_volume=0, negative_oi=0, outside_session=0, missing_bars=0


## CME ES (continuous front month) - ma_crossover

| Field | Value |
|---|---|
| Instrument | CME ES (continuous front month) |
| Exchange | CME Globex |
| Date range | 2010-01-04 to 2026-12-15 (4,265 bars) |
| Data source | Yahoo Finance ES=F daily (continuous front month; roll gaps not adjusted) |
| Data class | **REAL** (public) |
| Strategy | ma_crossover, chosen on train: {'fast': 10, 'slow': 100, 'allow_short': False} |
| Execution | next-day open; 1 tick slippage + half of a 1-tick spread per side; $50 per point |
| Fees | $2.00 per contract per side (exchange fees not modelled) |
| Limitations | see Limitations section |


|  | train | validation | test | test: buy & hold |
|---|---|---|---|---|
| CAGR | 4.62% | 8.83% | 5.99% | 7.80% |
| Volatility | 7.71% | 8.32% | 8.73% | 17.48% |
| Sharpe | 0.624 | 1.060 | 0.710 | 0.517 |
| Sortino | 0.852 | 1.418 | 1.014 | 0.744 |
| Max Drawdown | -10.48% | -8.77% | -13.71% | -25.02% |
| Calmar | 0.440 | 1.007 | 0.437 | 0.312 |
| Trades | 16.000 | 5.000 | 8.000 | - |
| Win Rate | 50.00% | 40.00% | 50.00% | - |
| Profit Factor | 3.473 | 12.581 | 5.548 | - |
| Avg Trade | 31197.344 | 68302.800 | 92207.188 | - |
| Expectancy | 31197.344 | 68302.800 | 92207.188 | - |
| VaR 99% | 1.44% | 1.71% | 1.49% | 3.11% |
| Exposure | 77.05% | 87.98% | 73.78% | 99.84% |

Top of the train-period grid (18 parameter sets, 13 with >= 5 train trades). Validation is shown for transparency; it did not influence the choice:

|  | train_Sharpe | train_trades | validation_Sharpe | validation_trades |
|---|---|---|---|---|
| (50, 100, True) | 0.655 | 1.000 | -0.020 | 2.000 |
| (10, 100, False) | 0.624 | 16.000 | 1.060 | 5.000 |
| (20, 150, False) | 0.623 | 8.000 | 0.853 | 2.000 |
| (50, 150, False) | 0.611 | 4.000 | 0.708 | 2.000 |
| (10, 200, False) | 0.605 | 9.000 | 1.014 | 2.000 |
| (20, 100, False) | 0.599 | 12.000 | 1.181 | 2.000 |


## CME ES (continuous front month) - momentum

| Field | Value |
|---|---|
| Instrument | CME ES (continuous front month) |
| Exchange | CME Globex |
| Date range | 2010-01-04 to 2026-12-15 (4,265 bars) |
| Data source | Yahoo Finance ES=F daily (continuous front month; roll gaps not adjusted) |
| Data class | **REAL** (public) |
| Strategy | momentum, chosen on train: {'lookback': 120, 'allow_short': False} |
| Execution | next-day open; 1 tick slippage + half of a 1-tick spread per side; $50 per point |
| Fees | $2.00 per contract per side (exchange fees not modelled) |
| Limitations | see Limitations section |


|  | train | validation | test | test: buy & hold |
|---|---|---|---|---|
| CAGR | 6.17% | -2.46% | 6.50% | 7.80% |
| Volatility | 7.28% | 7.99% | 10.24% | 17.48% |
| Sharpe | 0.859 | -0.271 | 0.666 | 0.517 |
| Sortino | 1.187 | -0.329 | 0.944 | 0.744 |
| Max Drawdown | -9.43% | -17.61% | -14.53% | -25.02% |
| Calmar | 0.655 | -0.140 | 0.448 | 0.312 |
| Trades | 23.000 | 8.000 | 25.000 | - |
| Win Rate | 56.52% | 25.00% | 32.00% | - |
| Profit Factor | 5.334 | 0.332 | 2.912 | - |
| Avg Trade | 30946.565 | -15416.220 | 23242.680 | - |
| Expectancy | 30946.565 | -15416.220 | 23242.680 | - |
| VaR 99% | 1.40% | 2.38% | 1.80% | 3.11% |
| Exposure | 76.47% | 34.74% | 74.90% | 99.84% |

Top of the train-period grid (8 parameter sets, 7 with >= 5 train trades). Validation is shown for transparency; it did not influence the choice:

|  | train_Sharpe | train_trades | validation_Sharpe | validation_trades |
|---|---|---|---|---|
| (120, False) | 0.859 | 23.000 | -0.271 | 8.000 |
| (120, True) | 0.669 | 5.000 | -1.172 | 9.000 |
| (60, False) | 0.603 | 54.000 | 1.141 | 13.000 |
| (250, True) | 0.539 | 3.000 | 0.838 | 7.000 |
| (60, True) | 0.357 | 9.000 | 0.459 | 14.000 |
| (20, False) | 0.336 | 103.000 | 0.934 | 28.000 |


## CME ES (continuous front month) - mean_reversion

| Field | Value |
|---|---|
| Instrument | CME ES (continuous front month) |
| Exchange | CME Globex |
| Date range | 2010-01-04 to 2026-12-15 (4,265 bars) |
| Data source | Yahoo Finance ES=F daily (continuous front month; roll gaps not adjusted) |
| Data class | **REAL** (public) |
| Strategy | mean_reversion, chosen on train: {'lookback': 20, 'entry_z': 1.5, 'allow_short': False} |
| Execution | next-day open; 1 tick slippage + half of a 1-tick spread per side; $50 per point |
| Fees | $2.00 per contract per side (exchange fees not modelled) |
| Limitations | see Limitations section |


|  | train | validation | test | test: buy & hold |
|---|---|---|---|---|
| CAGR | 3.89% | 4.12% | -0.26% | 7.80% |
| Volatility | 4.89% | 5.50% | 7.22% | 17.48% |
| Sharpe | 0.806 | 0.762 | -0.000 | 0.517 |
| Sortino | 1.209 | 1.110 | -0.000 | 0.744 |
| Max Drawdown | -6.61% | -8.20% | -12.90% | -25.02% |
| Calmar | 0.589 | 0.503 | -0.020 | 0.312 |
| Trades | 60.000 | 13.000 | 32.000 | - |
| Win Rate | 81.67% | 76.92% | 68.75% | - |
| Profit Factor | 2.062 | 2.457 | 0.989 | - |
| Avg Trade | 6812.759 | 13983.171 | -200.243 | - |
| Expectancy | 6812.759 | 13983.171 | -200.243 | - |
| VaR 99% | 1.10% | 1.32% | 1.61% | 3.11% |
| Exposure | 15.75% | 8.32% | 18.20% | 99.84% |

Top of the train-period grid (12 parameter sets, 12 with >= 5 train trades). Validation is shown for transparency; it did not influence the choice:

|  | train_Sharpe | train_trades | validation_Sharpe | validation_trades |
|---|---|---|---|---|
| (20, 1.5, False) | 0.806 | 60.000 | 0.762 | 13.000 |
| (10, 2.0, False) | 0.519 | 56.000 | 0.184 | 16.000 |
| (10, 1.5, False) | 0.503 | 90.000 | 0.506 | 24.000 |
| (20, 2.0, False) | 0.409 | 39.000 | 0.199 | 9.000 |
| (10, 2.0, True) | 0.365 | 86.000 | -0.091 | 25.000 |
| (20, 2.0, True) | 0.336 | 72.000 | -0.209 | 20.000 |

![](figures/india_es_test_equity.png)


## Comparison: NIFTY 50 vs CME ES (test period, net of costs)

|  | params | train Sharpe | validation Sharpe | test Sharpe | test CAGR | test MaxDD | test trades | buy&hold test Sharpe |
|---|---|---|---|---|---|---|---|---|
| ('NIFTY 50 (index proxy)', 'ma_crossover') | {'fast': 10, 'slow': 100, 'allow_short': False} | 0.579 | 1.175 | 0.631 | 6.01% | -14.56% | 12.000 | 0.651 |
| ('NIFTY 50 (index proxy)', 'momentum') | {'lookback': 20, 'allow_short': False} | 0.412 | 1.345 | 0.134 | 0.81% | -26.68% | 56.000 | 0.651 |
| ('NIFTY 50 (index proxy)', 'mean_reversion') | {'lookback': 20, 'entry_z': 2.5, 'allow_short': False} | 0.108 | 0.566 | 0.372 | 1.99% | -5.52% | 9.000 | 0.651 |
| ('CME ES (continuous front month)', 'ma_crossover') | {'fast': 10, 'slow': 100, 'allow_short': False} | 0.624 | 1.060 | 0.710 | 5.99% | -13.71% | 8.000 | 0.517 |
| ('CME ES (continuous front month)', 'momentum') | {'lookback': 120, 'allow_short': False} | 0.859 | -0.271 | 0.666 | 6.50% | -14.53% | 25.000 | 0.517 |
| ('CME ES (continuous front month)', 'mean_reversion') | {'lookback': 20, 'entry_z': 1.5, 'allow_short': False} | 0.806 | 0.762 | -0.000 | -0.26% | -12.90% | 32.000 | 0.517 |

![](figures/india_train_val_test_sharpe.png)


## Robustness: NIFTY 50 (index proxy) - momentum {'lookback': 20, 'allow_short': False}

Selected for the robustness study by *validation* Sharpe among the three train-chosen strategies (the test period was not used). All numbers below are test-period, net. Sensitivity runs use **fixed sizing (5 lots)** so each table isolates one variable: with volatility-targeted integer lots, a cost change alters equity and therefore later lot counts, which makes the comparison path-dependent (non-monotonic).

Slippage (index points = ticks x 0.05):

| slippage_ticks | CAGR | Sharpe | Max Drawdown | Trades |
|---|---|---|---|---|
| 0 | 0.50% | 0.101 | -23.43% | 56.000 |
| 10 | 0.45% | 0.096 | -23.66% | 56.000 |
| 20 | 0.41% | 0.090 | -23.89% | 56.000 |
| 40 | 0.31% | 0.079 | -24.35% | 56.000 |
| 80 | 0.12% | 0.058 | -25.32% | 56.000 |

![](figures/india_slippage_sensitivity.png)

Latency (bars between decision and fill):

| latency_bars | CAGR | Sharpe | Max Drawdown | Trades |
|---|---|---|---|---|
| 1 | 0.41% | 0.090 | -23.89% | 56.000 |
| 2 | 3.10% | 0.419 | -18.58% | 29.000 |
| 3 | 1.22% | 0.188 | -16.98% | 23.000 |

Transaction charges (multiplier on every Zerodha charge):

| charges multiplier | CAGR | Sharpe | Max Drawdown |
|---|---|---|---|
| 0.0 | 0.99% | 0.161 | -21.80% |
| 1.0 | 0.41% | 0.090 | -23.89% |
| 2.0 | -0.22% | 0.020 | -26.13% |
| 3.0 | -0.91% | -0.050 | -28.55% |

Reconciliation of test-period P&L (closed trades alone do not explain the equity change):

|  | value |
|---|---|
| equity at test start (Rs) | 9,226,128 |
| equity at end (Rs) | 9,581,797 |
| change | 355,669 |
| closed trades entered in test | -521,796 |
| open position at end, marked to last close | 877,466 |
| carry-in (position opened before the test period) | 0 |

Trade-sequence Monte Carlo on the 56 closed test-period trades plus the open position marked to market (10,000 bootstrap paths). Starting capital = equity at the start of the test period (Rs 9,226,128, the base on which these positions were sized); ruin = equity touching 70% of that (Rs 6,458,289). Carry-in P&L is excluded.

|  | value |
|---|---|
| simulations | 10000 |
| trades_per_path | 57 |
| mean_terminal_pnl | 351880.873 |
| prob_loss | 45.69% |
| risk_of_ruin | 17.14% |
| mean_max_drawdown | -2371727.597 |
| terminal_pnl_p01 | -4900022.824 |
| terminal_pnl_p05 | -3466738.184 |
| terminal_pnl_p50 | 253801.278 |
| terminal_pnl_p95 | 4489685.768 |
| terminal_pnl_p99 | 6301400.586 |
| max_drawdown_p50 | -2163405.542 |
| max_drawdown_p95 | -4370833.685 |
| max_drawdown_p99 | -5616373.311 |

![](figures/india_mc_distribution.png)

Stationary block bootstrap (L = 20 days, 2,000 resamples, 95%) of test-period daily returns:

|  | estimate | boot_mean | boot_std | ci_low | ci_high |
|---|---|---|---|---|---|
| Sharpe | 0.134 | 0.133 | 0.543 | -0.963 | 1.197 |
| CAGR | 0.008 | 0.009 | 0.050 | -0.086 | 0.111 |
| Max Drawdown | -0.267 | -0.228 | 0.082 | -0.416 | -0.108 |

![](figures/india_monthly_returns.png)


## Intraday: VWAP reversion on real 5-minute bars


## ES=F 5m (CME futures)

| Field | Value |
|---|---|
| Instrument | ES=F 5m (CME futures) |
| Exchange | CME Globex |
| Date range | 2026-10-08 to 2026-12-17 (13,439 bars) |
| Data source | Yahoo Finance ES=F 5-minute |
| Data class | **REAL** (public) |
| Strategy | vwap_reversion {'k': 2.5, 'dev_n': 24, 'allow_short': True, 'session_tz': 'America/Chicago', 'session_start': '17:00'} |
| Execution | next 5-min bar open, 1 tick slippage + half-tick spread, <=10% of the previous bar's volume; VWAP and session from 17:00 local, flat 15:00-17:00 local |
| Fees | $2/contract/side |
| Limitations | real futures, ~60 sessions; CME session 17:00-15:00 CT incl. overnight hours; only ~3 weeks of test data - far too short for statistical conclusions |


Chronological split by time: first 50% train, next 25% validation, last 25% test.

|  | train | validation | test |
|---|---|---|---|
| CAGR | 2.07% | -25.93% | -31.18% |
| Sharpe | 0.841 | -6.879 | -9.557 |
| Max Drawdown | -1.14% | -2.04% | -2.01% |
| Trades | 99.000 | 45.000 | 43.000 |
| Win Rate | 64.65% | 55.56% | 44.19% |
| Profit Factor | 1.040 | 0.581 | 0.430 |
| Avg Trade | 13.097 | -304.187 | -410.970 |
| Expectancy | 13.097 | -304.187 | -410.970 |


## NIFTYBEES.NS 5m (ETF)

| Field | Value |
|---|---|
| Instrument | NIFTYBEES.NS 5m (ETF) |
| Exchange | NSE |
| Date range | 2026-09-21 to 2026-12-17 (4,495 bars) |
| Data source | Yahoo Finance NIFTYBEES.NS 5-minute |
| Data class | **REAL** (public) |
| Strategy | vwap_reversion {'k': 2.5, 'dev_n': 12, 'allow_short': True, 'session_tz': 'Asia/Kolkata', 'session_start': '09:15'} |
| Execution | next 5-min bar open, 1 tick slippage + half-tick spread, <=10% of the previous bar's volume; VWAP and session from 09:15 local, flat 15:15-09:15 local |
| Fees | Zerodha equity-intraday charges (2026-12-17) |
| Limitations | real ETF, ~60 sessions; ETF intraday charges; only ~3 weeks of test data - far too short for statistical conclusions |


Chronological split by time: first 50% train, next 25% validation, last 25% test.

|  | train | validation | test |
|---|---|---|---|
| CAGR | -13.97% | -10.62% | -17.12% |
| Sharpe | -3.796 | -2.535 | -4.601 |
| Max Drawdown | -2.76% | -2.28% | -1.34% |
| Trades | 46.000 | 26.000 | 24.000 |
| Win Rate | 50.00% | 53.85% | 54.17% |
| Profit Factor | 0.616 | 0.758 | 0.614 |
| Avg Trade | -385.392 | -251.506 | -451.568 |
| Expectancy | -385.392 | -251.506 | -451.568 |


## Interpretation

* CME ES (continuous front month) / ma_crossover: test Sharpe 0.71 (beats buy & hold 0.52); train 0.62, validation 1.06.
* CME ES (continuous front month) / momentum: test Sharpe 0.67 (beats buy & hold 0.52); train 0.86, validation -0.27.
* NIFTY 50 (index proxy) / ma_crossover: test Sharpe 0.63 (does not beat buy & hold 0.65); train 0.58, validation 1.17.
* NIFTY 50 (index proxy) / mean_reversion: test Sharpe 0.37 (does not beat buy & hold 0.65); train 0.11, validation 0.57.
* NIFTY 50 (index proxy) / momentum: test Sharpe 0.13 (does not beat buy & hold 0.65); train 0.41, validation 1.34.
* CME ES (continuous front month) / mean_reversion: test Sharpe -0.00 (does not beat buy & hold 0.52); train 0.81, validation 0.76.

A positive back-test is not evidence of an edge. Every test-period Sharpe above should be read together with its bootstrap interval: with ~5 years of daily data the 95% interval for a Sharpe ratio is roughly +/-0.9 wide, so differences between strategies of a few tenths are not statistically meaningful.


## Limitations

* NIFTY results use the cash index as a **proxy** for NIFTY futures: real futures add basis, roll costs at each monthly expiry and different overnight gaps. The lot size of 65 and the 2026 Zerodha charges are applied to the whole history.
* ES daily data is Yahoo's continuous front month (raw splice): quarterly roll gaps appear as price moves.
* Slippage and spread are assumptions (sensitivity shown); no market-impact model at daily frequency.
* Intraday studies cover ~60 sessions only.
* Survivorship bias does not apply (single instruments), but selection bias does: these three strategy families were chosen a priori as textbook examples.
