# Multi-Asset Futures Trend Following

19 liquid futures across equity indices, rates, energy, metals, agriculture and FX, 2013-01-08 to 2026-12-15. Event-driven simulation: signals at the close, fills at the next open with 1 tick slippage plus square-root impact, $2/contract/side commission, daily variation margin, margin capped at 50% of equity, 15% annualised volatility target, 10% position buffer. Returns are excess returns (collateral interest not included).


## Performance

|  | Trend (EWMA ensemble) | Donchian 55/20 breakout | Long-only risk parity | S&P 500 futures (1x) |
|---|---|---|---|---|
| CAGR | 4.58% | -0.29% | 2.15% | 11.83% |
| Volatility | 18.67% | 11.86% | 17.02% | 17.00% |
| Sharpe | 0.333 | 0.035 | 0.210 | 0.743 |
| Sortino | 0.466 | 0.049 | 0.292 | 1.038 |
| Max Drawdown | -41.37% | -36.17% | -47.19% | -34.45% |
| Calmar | 0.111 | -0.008 | 0.046 | 0.343 |
| Skew | -0.252 | -0.068 | -0.276 | -0.446 |
| Excess Kurtosis | 3.348 | 3.233 | 1.492 | 14.403 |
| VaR 99% (1d) | 3.43% | 2.16% | 2.82% | 3.00% |
| CVaR 99% (1d) | 4.40% | 2.62% | 3.67% | 4.54% |
| Best Month | 24.41% | 12.49% | 11.64% | 12.95% |
| Worst Month | -10.16% | -8.27% | -15.54% | -12.92% |
| Corr to benchmark | 0.018 | -0.072 | 0.460 | 1.000 |

![](figures/trend_equity.png)


## Calendar-year returns

| Year | Trend (EWMA ensemble) | Donchian 55/20 breakout | Long-only risk parity | S&P 500 futures (1x) |
|---|---|---|---|---|
| 2013 | 0.278 | 0.080 | -0.146 | 0.265 |
| 2014 | 0.063 | 0.025 | -0.187 | 0.115 |
| 2015 | -0.116 | -0.114 | -0.174 | -0.008 |
| 2016 | -0.093 | -0.014 | 0.070 | 0.099 |
| 2017 | -0.014 | -0.065 | 0.385 | 0.197 |
| 2018 | 0.048 | 0.143 | -0.095 | -0.064 |
| 2019 | -0.041 | -0.071 | 0.306 | 0.290 |
| 2020 | 0.510 | 0.241 | 0.299 | 0.160 |
| 2021 | 0.162 | -0.047 | 0.034 | 0.269 |
| 2022 | 0.253 | 0.057 | -0.241 | -0.189 |
| 2023 | -0.164 | 0.023 | 0.048 | 0.248 |
| 2024 | -0.022 | -0.075 | 0.037 | 0.231 |
| 2025 | -0.017 | -0.056 | 0.311 | 0.161 |
| 2026 | -0.021 | -0.103 | -0.079 | 0.001 |


## Crisis alpha - cumulative return in stress periods

Trend following's appeal is its tendency to profit in prolonged sell-offs ("crisis alpha") while staying uncorrelated to equities on average.

|  | Trend (EWMA ensemble) | Donchian 55/20 breakout | Long-only risk parity | S&P 500 futures (1x) |
|---|---|---|---|---|
| 2011 Euro crisis (Jul-Sep 2011) | - | - | - | - |
| 2015 China deval (Aug 2015) | -4.48% | -1.95% | -3.30% | -6.16% |
| Q4 2018 sell-off | -4.98% | 3.75% | -6.91% | -19.78% |
| COVID crash (Feb-Mar 2020) | 18.60% | 13.90% | -15.03% | -34.10% |
| 2022 inflation / rate shock | 39.50% | 10.53% | -29.33% | -18.40% |
| Apr 2025 tariff shock | -2.74% | -0.55% | -1.50% | -1.17% |


## Trend P&L by asset class ($m, gross, approximate)

![](figures/trend_pnl_by_class.png)


## Trading costs and leverage

|  | Trend (EWMA ensemble) | Donchian 55/20 breakout | Long-only risk parity |
|---|---|---|---|
| Contracts traded | 142504.000 | 60896.000 | 39810.000 |
| Commission ($) | 285008.000 | 121792.000 | 79620.000 |
| Slippage ($) | 1925178.669 | 892913.804 | 523917.285 |
| Avg margin / equity | 0.140 | 0.108 | 0.169 |
| Avg gross notional / equity | 3.049 | 2.134 | 3.509 |


## Sensitivity to execution slippage

|  | 0 tick(s) | 1 tick(s) | 2 tick(s) | 4 tick(s) |
|---|---|---|---|---|
| CAGR | 5.38% | 4.58% | 3.86% | 2.11% |
| Sharpe | 0.374 | 0.333 | 0.296 | 0.205 |
| Max Drawdown | -40.16% | -41.37% | -41.73% | -44.67% |
