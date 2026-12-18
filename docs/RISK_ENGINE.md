# Risk engine: simulation, volatility, VaR / ES and stress (T6)

Portfolio risk measurement on top of the execution engine (T4) and the options toolkit (T5).
Formulas and their sources: [METHODOLOGY_MATH.md](METHODOLOGY_MATH.md). Timings and memory:
[BENCHMARKS.md](BENCHMARKS.md). Worked report: [`reports/risk_engine.md`](../reports/risk_engine.md)
(`python -m fdsb risk`).

`fdsb.risk` is **post-trade measurement**. Pre-trade limits and the kill switch stay in
`fdsb.trading.risk` ([RISK_MANAGEMENT.md](RISK_MANAGEMENT.md)).

## Architecture

```
fdsb.options.payoff.leg_value      one valuation function for every leg (Black-76 / intrinsic)
        │                          used by T5 analytics, MC pricing, MC VaR and stress tests
        ▼
fdsb.risk.accounting   Ledger, reconcile()     cash / realized / unrealized / fees from fills
fdsb.risk.portfolio    Holding, PortfolioSnapshot   positions -> values, scenario P&L, exposures
fdsb.risk.var          historical, parametric (normal / t), delta-normal, Monte Carlo VaR / ES
fdsb.risk.backtest     Kupiec POF, Christoffersen independence, conditional coverage
fdsb.risk.stress       price / vol / time / combined grids, historical and custom scenarios
fdsb.risk.tail         tail report, Hill index, drawdown distributions, path drawdown reducer

fdsb.simulation.paths        PathSpec, simulate_gbm (P or Q), simulate_bootstrap (P), PathSet
fdsb.simulation.calibration  calibrate_gbm (drift, vol, correlation and drift s.e.)
fdsb.simulation.pricing      mc_option_value, mc_strategy_value (Q only)
fdsb.simulation.validation   validate_gbm, validate_bootstrap
fdsb.simulation.convergence  running estimates, quantile CIs, batch means, seed stability

fdsb.volatility        historical_vol, ewma_variance, fit_garch / garch_forecast / simulate_garch,
                       rolling_forecasts (causal), evaluate_forecasts (MSE, QLIKE, Mincer-Zarnowitz)
```

None of these modules imports `fdsb.india` or `fdsb.brokers` (tested in
`tests/test_dependency_isolation.py`). No new dependencies: numpy, pandas and scipy only.

## Conventions

* **Loss convention.** VaR and ES are **positive numbers = losses**. P&L is positive = gain.
* **Quantiles.** Historical VaR uses numpy's `linear` quantile, matching the existing
  `fdsb.analytics.metrics.value_at_risk` (tested equal); other definitions can be selected.
* **Horizon.** Every `RiskEstimate` states its horizon and units. Square-root-of-time scaling
  (`scale_horizon`) is offered for parametric estimates only.
* **Time to expiry.** ACT/365 calendar days between the snapshot date and the expiry date.
* **Measures.** P (real-world) paths are for risk; Q (risk-neutral) paths are for pricing. Every
  `PathSet` carries its measure and `require_measure` raises `MeasureError` on misuse:
  `monte_carlo_var` refuses Q paths, `mc_option_value` refuses P paths. A P spec must state
  where its drift comes from (`drift_source`); a Q spec sets futures drift to 0 and spot drift to
  r - q.

## Input validation

Non-finite numbers never enter a path, a likelihood, a VaR or a stress P&L silently:

| API | Rejected with `ValueError` |
|---|---|
| `PathSpec` | NaN / +-inf in `s0`, `vol`, `drift`, `horizon_years`; non-integer or non-positive `steps` / `n_paths`; a correlation matrix that is non-numeric, non-finite, wrong-sized, non-symmetric, without a unit diagonal, with entries outside [-1, 1] or not positive semi-definite |
| `simulate_bootstrap` | +-inf returns (NaN rows are still dropped and counted in the provenance); non-finite or non-positive `s0`; non-integer `horizon_steps` / `n_paths` |
| `fit_garch` | any NaN / +-inf return (rejected, not dropped: dropping would splice the variance recursion); starting values that are non-finite, negative or non-stationary (alpha + beta >= 1); non-boolean `demean`; non-integer `min_obs` |
| `garch_variance`, `garch_loglik` | non-finite returns or parameters. Finite parameters that give a non-positive variance still return -inf from `garch_loglik`, so optimisers can probe outside the constraints |
| `garch_forecast`, `simulate_garch` | non-integer horizon / `n` / `burn`; non-finite or out-of-range omega, alpha, beta, mu |
| `parametric_var`, `scale_horizon`, `delta_normal_var` | non-finite `mu`, `sigma`, `df`, `level`, `periods`; `periods` <= 0; a covariance matrix that is non-finite or does not match `names` |
| `Scenario` | non-finite or non-numeric price shocks, vol shocks or `days_forward`; negative `days_forward` |

P&L-sample estimators (`historical_var`, `parametric_var_from_pnl`, `tail_report`) keep their
documented behaviour of ignoring non-finite observations, and require at least two finite
values. Regression tests: `tests/test_input_validation.py`.

## Accounting reconciliation

`reconcile(result, specs, initial_capital)` rebuilds an average-cost ledger from the engine's
fills and checks, contract by contract and for the portfolio:

| Check | Identity |
|---|---|
| positions | ledger lots = engine positions |
| fees | ledger fees = sum of fill fees |
| equity | cash + sum(position x mark x lot size x multiplier) = final engine equity |
| P&L decomposition | equity - initial = realized + unrealized - fees |
| round trip | when flat: total P&L = realized - fees |
| marks | every open position has a mark (missing mark = failure, never zero) |

`PortfolioSnapshot.from_multi_result` refuses a run that does not reconcile.

## Path generation

* **GBM** - exact log-normal discretisation, correlated by a Cholesky factor (eigen square root
  when the correlation matrix is singular but positive semi-definite; indefinite matrices are
  refused). Optional antithetic variates.
* **Historical bootstrap** - whole rows of joint historical returns (contemporaneous correlation
  kept), i.i.d., moving-block or stationary blocks (serial dependence kept), reusing the index
  generators of `fdsb.simulation.bootstrap`.
* **Reproducibility and memory.** Paths are generated in blocks of 1,000 with
  `SeedSequence(seed, spawn_key=(block,))`, so results do not depend on chunking. By default only
  terminal values are kept; `reducers` compute per-path statistics (e.g. maximum drawdown)
  block by block; `keep_paths=True` is refused above a memory budget (1.5 GB by default).
* **Validation.** `validate_gbm` tests the terminal log-return mean, variance, normality,
  E[S_T] and pairwise correlations against their exact values (antithetic sets: exact-mean
  check). `validate_bootstrap` checks the h-step mean against h x the historical mean.

## Pricing (Q)

`mc_option_value` / `mc_strategy_value` discount the expiry value (`leg_value` at T = 0) and
report standard error and confidence interval (antithetic standard error from pair means).
Tests: every price within 4 standard errors of Black-76, put-call parity on common paths,
standard error proportional to 1 / sqrt(n), smaller standard error with antithetic variates.

## Volatility models

* EWMA (RiskMetrics), causal: the variance for day t uses returns up to t - 1.
* GARCH(1,1), normal innovations, maximum likelihood on returns scaled by 100 (SLSQP, several
  starting points, alpha + beta < 1 enforced), standard errors from the numerical Hessian.
  Warnings are raised, not hidden: parameter on a bound, unusable Hessian, persistence >= 0.999
  (near-integrated), non-convergence. At least 250 observations are required.
* `rolling_forecasts` refits GARCH only on data before each forecast date.

## VaR and expected shortfall

| Method | Use | Caveat |
|---|---|---|
| historical | P&L sample | only the tail the sample contains; confidence interval from order statistics |
| parametric normal / Student-t | mean and volatility | normal understates fat tails |
| delta-normal | linear book, quick check | **approximation** for options (no gamma, no vega) - labelled |
| Monte Carlo full revaluation | any book, P paths | implied vol held constant; cash constant |

## VaR backtesting

`exceptions(losses, var)` then `kupiec_pof`, `christoffersen`, `conditional_coverage`.
Validated against published Kupiec non-rejection regions and a hand-computed Christoffersen
example. Both tests have low power on short samples.

## Stress testing and tails

* `Scenario(name, price_shocks, vol_shocks, days_forward, source)`: relative price moves per
  underlying (all expiries move together), absolute implied-vol shifts per underlying or `"*"`,
  optional time decay. Underlyings a scenario does not mention are listed as unshocked.
* `price_grid`, `vol_grid`, `combined_grid`, `stress_matrix` (equal to T5 `scenario_pnl` for a
  single strategy - tested), `historical_scenarios` (compounded returns over named periods such
  as `STRESS_PERIODS`, labelled with the data source).
* `tail_report` (VaR / ES at several levels, exceedances, skew, kurtosis), `hill_tail_index`,
  `drawdown_distribution` (reuses `equity_drawdowns`), `portfolio_drawdown_reducer` (revalues an
  option book at every simulated step without storing paths).

## Example

```python
import pandas as pd
from fdsb.options import strategy as st
from fdsb.risk.portfolio import PortfolioSnapshot
from fdsb.risk.var import monte_carlo_var
from fdsb.risk.stress import stress_matrix
from fdsb.simulation.paths import PathSpec, simulate_gbm

strangle = st.short_strangle("NIFTY", "2027-01-07", 25300, 26700, lots=2, lot_size=65)
snap = PortfolioSnapshot.from_strategies([strangle], pd.Timestamp("2026-12-17"))
spec = PathSpec(("NIFTY",), (26000.0,), (0.14,), (0.0,), 1 / 252, 1, 20_000, "P", seed=1,
                drift_source="assumed zero drift")
monte_carlo_var(snap, simulate_gbm(spec), {"NIFTY": 26000.0}, {"NIFTY": 0.14}, level=0.99)
stress_matrix(snap, {"NIFTY": 26000.0}, {"NIFTY": 0.14}, ["NIFTY"], (-0.04, 0, 0.04), (0, 0.05))
```

## Limitations

See [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md#risk-engine-t6). In short: GBM / normal GARCH
innovations (no jumps, no Student-t GARCH), flat implied volatility per underlying with no
surface dynamics, cash constant over the horizon, no margin or financing simulation, and
historical inputs are Yahoo front-month closes that are not roll-adjusted.
