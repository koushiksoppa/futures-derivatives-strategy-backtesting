# Benchmarks

Measured on one laptop: Intel Core i5-8265U (4 cores / 8 threads, 1.6 GHz), 8 GB RAM,
Windows 10, Python 3.11.9, CPU only. Synthetic inputs only. Each case runs in a fresh Python
process; time is the measured call only (setup excluded); memory is the **process peak** as
reported by the operating system, so it includes the interpreter, numpy / pandas / scipy and
the inputs (baseline about 120 MB). Numbers vary by roughly +-10 % between runs (one bootstrap
case came out at 4.7 s once and at 2.55 s in three reruns).

Execution and options benchmarks: [EXECUTION_ENGINE.md](EXECUTION_ENGINE.md),
[OPTIONS_STRATEGIES.md](OPTIONS_STRATEGIES.md).

## Risk engine (T6) - `python scripts/benchmark_risk.py`

### GBM path generation (correlated, P measure)

"terminal" = paths generated in blocks of 1,000 and discarded (only terminal prices kept);
"paths" = every step kept in memory (float64: paths x (steps + 1) x assets x 8 bytes).

| Paths | Assets | Steps | Terminal: s | Terminal: peak MB | Paths kept: s | Paths kept: peak MB |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 1 | 10 | 0.001 | 120 | 0.001 | 121 |
| 1,000 | 5 | 252 | 0.040 | 149 | 0.073 | 169 |
| 1,000 | 20 | 252 | 0.152 | 236 | 0.302 | 314 |
| 10,000 | 1 | 252 | 0.081 | 128 | 0.146 | 149 |
| 10,000 | 5 | 10 | 0.018 | 122 | 0.025 | 128 |
| 10,000 | 5 | 252 | 0.438 | 159 | 0.767 | 266 |
| 10,000 | 20 | 10 | 0.079 | 128 | 0.161 | 147 |
| 10,000 | 20 | 252 | 1.790 | 276 | 3.273 | 701 |
| 100,000 | 1 | 10 | 0.033 | 121 | 0.058 | 130 |
| 100,000 | 1 | 252 | 0.761 | 129 | 1.620 | 324 |
| 100,000 | 5 | 10 | 0.180 | 126 | 0.240 | 170 |
| 100,000 | 5 | 252 | 4.895 | 163 | - | - |
| 100,000 | 20 | 10 | 0.719 | 142 | 1.295 | 312 |
| 100,000 | 20 | 252 | 19.354 | 290 | - | - |

"-": not run (2.0 GB and 4.0 GB of paths). `keep_paths=True` is refused above 1.5 GB by
default; terminal-only generation stays below 300 MB at every size, so the 8 GB budget is never
approached. Use reducers (e.g. `portfolio_drawdown_reducer`) for path statistics at large sizes.

### Other cases

| Case | Size | Seconds | Peak MB |
|---|---|---:|---:|
| stationary bootstrap, terminal only | 10,000 paths x 252 steps x 5 assets (3,000-day history) | 2.55 | 157 |
| stationary bootstrap, paths kept | same | 2.61 | 264 |
| MC option price (Q, antithetic) | 100,000 / 1,000,000 paths | 0.017 / 0.273 | 123 / 143 |
| MC iron-condor value (4 legs) | 100,000 / 1,000,000 paths | 0.014 / 0.240 | 123 / 151 |
| MC VaR, full revaluation of a 4-leg condor | 100,000 / 1,000,000 paths | 0.058 / 0.671 | 150 / 218 |
| GARCH(1,1) maximum-likelihood fit | 1,000 / 3,000 / 10,000 observations | 0.58 / 1.39 / 4.73 | 122 |
| rolling GARCH / EWMA / historical forecasts | 3,000 days, 2,000 forecasts, refit every 250 | 8.76 | 123 |
| historical VaR / ES with order-statistic CI | 1,000,000 P&L values | 0.066 | 181 |
| stress grid, 21 price x 11 vol, 4-leg condor | 231 full revaluations | 0.090 | 122 |
| `python -m fdsb risk` (whole report) | - | about 15 | - |

### Observations

* GBM cost is linear in paths x steps x assets; correlation adds a k x k matrix product per step.
* The bootstrap is index-bound: each path draws a full history-length index series (3,000)
  and keeps the first 252 steps, reusing the existing `fdsb.simulation.bootstrap` generators. A
  horizon-length generator would be about 10x faster but would change seeded outputs; it has not
  been done (see KNOWN_LIMITATIONS.md).
* GARCH fits use several starting points (robustness over speed); the rolling evaluation is
  dominated by its refits.
