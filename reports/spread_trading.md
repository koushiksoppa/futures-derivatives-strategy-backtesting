# Inter-Market Spread Mean Reversion

Each spread is long one contract and short a rolling hedge ratio of the other, estimated on dollar price changes (120d). Enter when the 40d z-score of the dollar spread exceeds +/-2, exit at 0, stop at +/-4. Each spread risks 10% annualised volatility of equity. Same execution model as the trend study.

|  | 5Y vs 10Y Treasury (curve) | Gold vs Silver | S&P 500 vs Nasdaq-100 | Corn vs Wheat | EUR vs GBP | Equal-weight portfolio |
|---|---|---|---|---|---|---|
| CAGR | -1.64% | -1.10% | -0.85% | -1.53% | 0.28% | -0.67% |
| Volatility | 8.82% | 8.92% | 8.10% | 8.40% | 8.28% | 3.80% |
| Sharpe | -0.143 | -0.080 | -0.064 | -0.141 | 0.075 | -0.159 |
| Sortino | -0.198 | -0.110 | -0.089 | -0.195 | 0.107 | -0.219 |
| Max Drawdown | -47.99% | -38.20% | -21.93% | -38.50% | -35.98% | -18.70% |
| Calmar | -0.034 | -0.029 | -0.039 | -0.040 | 0.008 | -0.036 |
| Skew | -0.487 | -0.475 | -0.317 | -0.343 | 0.011 | -0.195 |
| Excess Kurtosis | 37.575 | 17.031 | 7.605 | 61.364 | 3.865 | 6.450 |
| VaR 99% (1d) | 1.52% | 1.67% | 1.55% | 1.56% | 1.48% | 0.63% |
| CVaR 99% (1d) | 3.06% | 2.46% | 2.10% | 2.47% | 1.85% | 0.94% |
| Best Month | 8.78% | 7.66% | 7.00% | 8.14% | 5.36% | 3.37% |
| Worst Month | -6.57% | -11.98% | -11.77% | -10.91% | -8.09% | -3.16% |
| Fills | 310.000 | 372.000 | 368.000 | 323.000 | 301.000 | - |

![](figures/spread_equity.png)


## Correlation between spread strategies

|  | 5Y vs 10Y Treasury (curve) | Gold vs Silver | S&P 500 vs Nasdaq-100 | Corn vs Wheat | EUR vs GBP |
|---|---|---|---|---|---|
| 5Y vs 10Y Treasury (curve) | 1.000 | -0.022 | -0.022 | 0.006 | 0.009 |
| Gold vs Silver | -0.022 | 1.000 | 0.019 | -0.001 | 0.004 |
| S&P 500 vs Nasdaq-100 | -0.022 | 0.019 | 1.000 | 0.000 | 0.007 |
| Corn vs Wheat | 0.006 | -0.001 | 0.000 | 1.000 | 0.015 |
| EUR vs GBP | 0.009 | 0.004 | 0.007 | 0.015 | 1.000 |
