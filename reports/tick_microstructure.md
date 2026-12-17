# Tick-by-Tick Microstructure Backtest

**Synthetic data.** 1,731,395 quote/trade events over 5 sessions from the documented generator in `fdsb/microstructure/ticks.py` (E-mini-like contract: 0.25 tick, $12.50 tick value). The generator plants a persistent order-flow process that is only *noisily* visible in the order book - so these results demonstrate the research and execution mechanics, not a real edge. Swap in real data with `load_ticks()`.


## Which book features predict the next mid-price move?

Correlation of each feature with the future mid-price change (training session).

|  | 0.5s | 1s | 5s | 10s | 30s | 60s |
|---|---|---|---|---|---|---|
| imbalance | 0.217 | 0.263 | 0.256 | 0.196 | 0.110 | 0.079 |
| imbalance_ewm | 0.304 | 0.368 | 0.358 | 0.271 | 0.152 | 0.110 |
| microprice_edge | 0.193 | 0.233 | 0.227 | 0.174 | 0.098 | 0.070 |
| trade_flow | 0.203 | 0.249 | 0.246 | 0.182 | 0.094 | 0.064 |


## Parameter selection on session 1 only

Net P&L ($k) by entry threshold and holding time at zero latency. Selected: threshold 0.4, hold 10s. Sessions 2-5 are out of sample.

![](figures/tick_param_grid.png)


## Out-of-sample: edge vs latency

Orders are filled at the quote live *latency* ms after the decision. Faster information decay means slower traders get the move after it happened.

| latency_ms | trades | hit_rate | avg_gross_ticks | gross_pnl | net_pnl | net_per_trade | t_stat |
|---|---|---|---|---|---|---|---|
| 0 | 5911.000 | 57.77% | 1.730 | 127825.000 | 123687.300 | 20.925 | 19.539 |
| 1 | 5853.000 | 57.73% | 1.678 | 122787.500 | 118690.400 | 20.279 | 18.703 |
| 10 | 5848.000 | 57.58% | 1.681 | 122875.000 | 118781.400 | 20.311 | 18.682 |
| 50 | 5820.000 | 57.47% | 1.648 | 119925.000 | 115851.000 | 19.906 | 18.200 |
| 100 | 5785.000 | 56.65% | 1.574 | 113825.000 | 109775.500 | 18.976 | 17.170 |
| 250 | 5677.000 | 56.21% | 1.470 | 104287.500 | 100313.600 | 17.670 | 15.599 |
| 500 | 5515.000 | 54.80% | 1.401 | 96587.500 | 92727.000 | 16.814 | 14.397 |
| 1000 | 5198.000 | 52.96% | 1.039 | 67487.500 | 63848.900 | 12.283 | 9.803 |

![](figures/latency_curve.png)


## Out-of-sample: edge vs fees (10 ms latency)

| fee $/contract/side | trades | hit_rate | avg_gross_ticks | gross_pnl | net_pnl | net_per_trade | t_stat |
|---|---|---|---|---|---|---|---|
| 0.0 | 5848.000 | 57.58% | 1.681 | 122875.000 | 122875.000 | 21.011 | 19.326 |
| 0.35 | 5848.000 | 57.58% | 1.681 | 122875.000 | 118781.400 | 20.311 | 18.682 |
| 1.0 | 5848.000 | 57.58% | 1.681 | 122875.000 | 111179.000 | 19.011 | 17.486 |
| 2.5 | 5848.000 | 57.58% | 1.681 | 122875.000 | 93635.000 | 16.011 | 14.727 |


## Bar sampling: time vs activity clocks

Activity-based bars (tick/volume/dollar) give returns closer to Gaussian (lower Jarque-Bera) than clock-time bars because sampling follows information flow.

|  | bars | Jarque-Bera | Excess kurtosis | Lag-1 autocorr | Std of bar count/hour |
|---|---|---|---|---|---|
| time (1 min) | 1950.000 | 44.698 | 0.644 | 0.003 | 10.651 |
| tick (500 trades) | 1386.000 | 2.752 | -0.182 | 0.061 | 15.433 |
| volume (2,000 lots) | 991.000 | 5.088 | -0.350 | 0.065 | 10.973 |
| dollar ($10m) | 965.000 | 4.246 | -0.304 | 0.060 | 10.741 |
