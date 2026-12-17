# Futures Roll Mechanics & Continuous Contracts

Synthetic monthly contract chain under cost of carry, F(t,T) = S·exp((r + storage − convenience yield)·(T−t)), here in contango. The position rolls 5 trading days before each expiry (69 rolls).

|  | Points |
|---|---|
| Actual rolled P&L | -4.258 |
| Back-adjusted series P&L | -4.258 |
| Raw splice P&L | 7.719 |
| Spot change | 7.084 |

The back-adjusted series reproduces the P&L actually earned by rolling; the raw splice (what free continuous feeds provide) includes fake roll gaps. The difference between spot and rolled futures P&L is the negative roll yield of a contango market.

![](figures/continuous_contracts.png)
