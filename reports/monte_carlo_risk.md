# Monte Carlo & Statistical Risk Simulation

**Data classification.** Sections A and C use trades from the SYNTHETIC tick backtest (`reports/tick_engine.md`). Section B uses REAL daily returns of the multi-asset futures trend system (Yahoo Finance continuous contracts, 2013-2026).


## A. Trade-sequence Monte Carlo (synthetic tick trades)

Trade P&L sums differ slightly from the engine's net P&L in `tick_engine.md` when a position is still open at the end of the data (marked to mid there, but not a completed round trip here).

1263 taker and 975 maker out-of-sample round trips, 10,000 paths each, starting capital $50,000, 1 contract per trade (additive P&L). **Ruin** = equity touching $35,000 (a 30% loss) at any point. *Shuffle* re-orders the actual trades (terminal P&L fixed, path risk only); *bootstrap* resamples trades with replacement. Both assume independent, exchangeable trades and so ignore streaks / regime clustering.

|  | taker / shuffle | taker / bootstrap | maker / shuffle | maker / bootstrap | taker / bootstrap, -1 tick per trade |
|---|---|---|---|---|---|
| method | shuffle | bootstrap | shuffle | bootstrap | bootstrap |
| simulations | 10000 | 10000 | 10000 | 10000 | 10000 |
| trades_per_path | 1263 | 1263 | 975 | 975 | 1263 |
| mean_terminal_pnl | 19673.000 | 19691.944 | 9837.500 | 9849.396 | 3904.444 |
| prob_loss | 0.00% | 0.00% | 0.00% | 0.01% | 9.94% |
| risk_of_ruin | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| mean_max_drawdown | -1057.362 | -1070.493 | -1314.536 | -1349.852 | -2460.620 |
| terminal_pnl_p01 | 19673.000 | 12672.875 | 9837.500 | 3587.500 | -3114.625 |
| terminal_pnl_p05 | 19673.000 | 14735.500 | 9837.500 | 5461.875 | -1052.000 |
| terminal_pnl_p50 | 19673.000 | 19698.000 | 9837.500 | 9850.000 | 3910.500 |
| terminal_pnl_p95 | 19673.000 | 24648.000 | 9837.500 | 14250.000 | 8860.500 |
| terminal_pnl_p99 | 19673.000 | 26673.250 | 9837.500 | 16000.000 | 10885.750 |
| max_drawdown_p50 | -1011.000 | -1019.000 | -1254.000 | -1268.000 | -2260.500 |
| max_drawdown_p95 | -1527.025 | -1605.500 | -1949.550 | -2160.500 | -4311.525 |
| max_drawdown_p99 | -1862.540 | -2005.010 | -2352.005 | -2736.005 | -5572.010 |

![](figures/mc_fan_taker.png)

![](figures/mc_distributions.png)


## B. Block bootstrap confidence intervals (REAL daily futures returns)

Trend-following system, 3,507 daily net returns. 2,000 resamples, 95% percentile intervals; block methods use L = 20 days (stationary: mean block length). Probability that the bootstrapped Sharpe is <= 0 (stationary): **9.3%**.

|  | ('iid', 'estimate') | ('iid', 'ci_low') | ('iid', 'ci_high') | ('moving', 'estimate') | ('moving', 'ci_low') | ('moving', 'ci_high') | ('stationary', 'estimate') | ('stationary', 'ci_low') | ('stationary', 'ci_high') |
|---|---|---|---|---|---|---|---|---|---|
| Sharpe | 0.333 | -0.211 | 0.845 | 0.333 | -0.133 | 0.815 | 0.333 | -0.152 | 0.834 |
| CAGR | 0.046 | -0.056 | 0.150 | 0.046 | -0.040 | 0.144 | 0.046 | -0.044 | 0.151 |
| Volatility | 0.187 | 0.180 | 0.194 | 0.187 | 0.176 | 0.198 | 0.187 | 0.175 | 0.199 |
| Max Drawdown | -0.414 | -0.734 | -0.269 | -0.414 | -0.677 | -0.252 | -0.414 | -0.674 | -0.250 |
| Sortino | 0.466 | -0.286 | 1.229 | 0.466 | -0.180 | 1.176 | 0.466 | -0.207 | 1.200 |
| Calmar | 0.111 | -0.082 | 0.512 | 0.111 | -0.070 | 0.509 | 0.111 | -0.068 | 0.524 |
| CVaR 99% | 0.044 | 0.039 | 0.048 | 0.044 | 0.039 | 0.048 | 0.044 | 0.039 | 0.048 |

Sensitivity of the interval width to the resampling scheme. Block methods preserve volatility clustering and serial dependence that i.i.d. resampling destroys; whether that widens or narrows an interval depends on the sign and size of the dependence. Here the block Sharpe intervals are -10% to -3% the width of the i.i.d. interval - i.e. daily trend returns carry little exploitable serial dependence. The dominant message is the width itself: over 13.9 years, a Sharpe of 0.33 is not statistically distinguishable from zero at 95% under any scheme.


## Sharpe ratio

|  | estimate | boot_std | ci_low | ci_high | ci_width |
|---|---|---|---|---|---|
| iid | 0.333 | 0.268 | -0.211 | 0.845 | 1.056 |
| moving (L=5) | 0.333 | 0.253 | -0.154 | 0.831 | 0.986 |
| stationary (L=5) | 0.333 | 0.265 | -0.177 | 0.848 | 1.025 |
| moving (L=20) | 0.333 | 0.241 | -0.133 | 0.815 | 0.948 |
| stationary (L=20) | 0.333 | 0.251 | -0.152 | 0.834 | 0.986 |
| moving (L=60) | 0.333 | 0.251 | -0.166 | 0.807 | 0.973 |
| stationary (L=60) | 0.333 | 0.244 | -0.142 | 0.808 | 0.951 |

![](figures/bootstrap_sharpe_ci.png)


## Max drawdown

|  | estimate | boot_std | ci_low | ci_high | ci_width |
|---|---|---|---|---|---|
| iid | -0.414 | 0.122 | -0.734 | -0.269 | 0.466 |
| moving (L=5) | -0.414 | 0.115 | -0.701 | -0.266 | 0.435 |
| stationary (L=5) | -0.414 | 0.119 | -0.711 | -0.259 | 0.451 |
| moving (L=20) | -0.414 | 0.112 | -0.677 | -0.252 | 0.425 |
| stationary (L=20) | -0.414 | 0.113 | -0.674 | -0.250 | 0.424 |
| moving (L=60) | -0.414 | 0.109 | -0.677 | -0.264 | 0.413 |
| stationary (L=60) | -0.414 | 0.107 | -0.677 | -0.269 | 0.408 |

![](figures/bootstrap_mdd_ci.png)

Synthetic tick strategy, 1-minute net returns (stationary bootstrap, annualised with 98,280 minutes/year - an extrapolation from a few sessions):

|  | estimate | boot_mean | boot_std | ci_0.025 | ci_0.975 |
|---|---|---|---|---|---|
| Sharpe (ann.) | 105.954 | 106.996 | 16.426 | 76.170 | 139.405 |
| Max Drawdown | -0.020 | -0.018 | 0.005 | -0.029 | -0.009 |


## C. Execution stress (synthetic session 2, out of sample)

One knob varied at a time around the base case (1 ms latency, no extra slippage, $2 commission, recorded spreads and depth). These are sensitivity tests, not a calibrated probability model of real execution conditions.

| label | varied | net_pnl | gross_pnl | fees | round_trips | win_rate | avg_trade_pnl | partial_fills | limit_fill_ratio |
|---|---|---|---|---|---|---|---|---|---|
| base | base | 8811.750 | 10493.750 | 1682.000 | 420 | 59.76% | 20.911 | 0 | - |
| latency_ms = 0 | latency_ms | 8786.750 | 10468.750 | 1682.000 | 420 | 59.76% | 20.851 | 0 | - |
| latency_ms = 10 | latency_ms | 8511.750 | 10193.750 | 1682.000 | 420 | 59.29% | 20.196 | 0 | - |
| latency_ms = 100 | latency_ms | 7452.750 | 9118.750 | 1666.000 | 416 | 58.65% | 17.815 | 0 | - |
| latency_ms = 500 | latency_ms | 6729.000 | 8325.000 | 1596.000 | 399 | 56.64% | 16.865 | 0 | - |
| slippage_ticks = 0.5 | slippage_ticks | 3555.500 | 5237.500 | 1682.000 | 420 | 53.10% | 8.411 | 0 | - |
| slippage_ticks = 1 | slippage_ticks | -1700.750 | -18.750 | 1682.000 | 420 | 46.43% | -4.089 | 0 | - |
| fee_mult = 0 | fee_mult | 10493.750 | 10493.750 | 0.000 | 420 | 59.76% | 24.911 | 0 | - |
| fee_mult = 2 | fee_mult | 7129.750 | 10493.750 | 3364.000 | 420 | 59.76% | 16.911 | 0 | - |
| fee_mult = 4 | fee_mult | 3765.750 | 10493.750 | 6728.000 | 420 | 53.10% | 8.911 | 0 | - |
| spread_widen_ticks = 1 | spread_widen_ticks | -1700.750 | -18.750 | 1682.000 | 420 | 46.43% | -4.089 | 0 | - |
| liquidity_scale = 0.25 | liquidity_scale | 8808.625 | 10490.625 | 1682.000 | 420 | 59.76% | 20.903 | 0 | - |

![](figures/stress_tornado_taker.png)

Maker variant. Fill probability and spread widening dominate; latency changes of a few hundred dollars on a single session are within run-to-run noise (different orders get filled), not evidence that latency helps:

| label | varied | net_pnl | gross_pnl | fees | round_trips | win_rate | avg_trade_pnl | partial_fills | limit_fill_ratio |
|---|---|---|---|---|---|---|---|---|---|
| base | base | 3708.500 | 5012.500 | 1304.000 | 326 | 53.68% | 11.376 | 0 | 48.22% |
| latency_ms = 10 | latency_ms | 3771.000 | 5075.000 | 1304.000 | 326 | 53.68% | 11.567 | 0 | 48.22% |
| latency_ms = 100 | latency_ms | 4148.500 | 5412.500 | 1264.000 | 316 | 54.11% | 13.128 | 0 | 46.75% |
| passive_fill_prob = 0.75 | passive_fill_prob | 3552.500 | 4812.500 | 1260.000 | 315 | 53.33% | 11.278 | 0 | 45.72% |
| passive_fill_prob = 0.5 | passive_fill_prob | 2712.500 | 3912.500 | 1200.000 | 300 | 53.00% | 9.042 | 0 | 41.96% |
| fee_mult = 2 | fee_mult | 2404.500 | 5012.500 | 2608.000 | 326 | 53.68% | 7.376 | 0 | 48.22% |
| spread_widen_ticks = 1 | spread_widen_ticks | -3487.000 | -2875.000 | 612.000 | 153 | 41.18% | -22.791 | 0 | 14.70% |

20 random scenarios drawn uniformly from: latency 0-250 ms, slippage 0-1 tick, fees 0.5-3x, spread widening 0-1 tick, liquidity 25-100% (assumed ranges):

|  | count | mean | std | min | 5% | 50% | 95% | max |
|---|---|---|---|---|---|---|---|---|
| net P&L ($) | 20.000 | -3810.605 | 4073.177 | -11077.202 | -10411.147 | -3830.611 | 1741.192 | 1995.944 |

Scenarios with negative net P&L: 15 of 20. Consistency check: widening the spread by 1 tick costs the taker exactly the same as 1 tick of slippage on every market order (both add one tick to entry and exit).
