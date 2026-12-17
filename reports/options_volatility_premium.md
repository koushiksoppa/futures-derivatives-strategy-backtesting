# Options on Futures - Volatility Risk Premium

Black-76 pricing with VIX-derived implied volatility. Every 21 trading days sell 1-month ATM S&P 500 straddles (short notional = 50% of equity, $50 multiplier), hold to expiry, optionally delta-hedge daily with E-mini futures. Costs: 0.5 vol-pt half spread on entry, 1 tick per hedge contract. ATM vol assumed = 0.9 x VIX (VIX embeds put skew); sensitivity to that assumption is shown below.


## Implied vs realised volatility

ATM implied vol exceeded subsequently realised 21-day vol on 75% of days; average premium 1.8 vol points.

![](figures/iv_vs_rv.png)


## Strategy performance

|  | Short straddle, delta-hedged | Short straddle, unhedged | S&P 500 |
|---|---|---|---|
| CAGR | 1.68% | 2.61% | 11.17% |
| Volatility | 2.48% | 5.78% | 17.24% |
| Sharpe | 0.683 | 0.474 | 0.701 |
| Sortino | 0.794 | 0.656 | 0.983 |
| Max Drawdown | -6.96% | -12.81% | -33.92% |
| Calmar | 0.241 | 0.204 | 0.329 |
| Skew | -4.880 | -0.270 | -0.360 |
| Excess Kurtosis | 55.285 | 22.374 | 12.543 |
| VaR 99% (1d) | 0.58% | 1.20% | 3.14% |
| CVaR 99% (1d) | 0.98% | 1.70% | 4.41% |
| Best Month | 1.78% | 4.27% | 12.68% |
| Worst Month | -4.07% | -4.24% | -12.51% |
| Corr to benchmark | 0.595 | 0.507 | - |

![](figures/straddle_equity.png)


## Greek P&L attribution (delta-hedged)

Theta (time decay collected) is the engine of returns; gamma (losses from realised moves) is the cost; vega captures mark-to-market from changes in implied vol. Delta and hedge offset each other when hedged daily.

|  | Total P&L ($m) |
|---|---|
| theta | 23.387 |
| gamma | -19.019 |
| vega | -0.742 |
| delta | 1.455 |
| hedge | -1.455 |
| costs | -1.743 |
| residual | 1.361 |

![](figures/greek_attribution.png)


## Tail risk - worst days

|  | Daily return | S&P 500 | VIX |
|---|---|---|---|
| 2020-03-16 | -0.027 | -0.120 | 82.690 |
| 2020-03-12 | -0.023 | -0.095 | 75.470 |
| 2018-02-05 | -0.019 | -0.041 | 37.320 |
| 2020-06-11 | -0.018 | -0.059 | 40.790 |
| 2025-04-03 | -0.015 | -0.048 | 30.020 |
| 2011-08-08 | -0.014 | -0.067 | 48.000 |
| 2011-08-04 | -0.013 | -0.048 | 31.660 |
| 2024-12-18 | -0.013 | -0.029 | 27.620 |


## Sensitivity of Sharpe to assumptions

![](figures/straddle_sensitivity.png)

| ATM vol / VIX | 0.25 | 0.5 | 1.0 |
|---|---|---|---|
| 0.8 | -0.348 | -0.347 | -0.344 |
| 0.9 | 0.683 | 0.683 | 0.683 |
| 1.0 | 1.594 | 1.592 | 1.587 |
