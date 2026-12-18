"""Value at Risk and Expected Shortfall (CVaR) - historical, parametric and Monte Carlo.

Loss convention (everywhere): L = -P&L, so a positive number is a loss.

    VaR_a = inf { l : P(L <= l) >= a }          ES_a = E[ L | L >= VaR_a ]

for confidence level a (0.95, 0.99, ...). Results are in currency when given P&L in currency
and in return units when given returns.

historical   empirical a-quantile of the observed / simulated losses. ``quantile_method``
             "linear" (numpy default; identical to ``fdsb.analytics.metrics.value_at_risk``)
             or "inverted_cdf" (the order statistic L_(ceil(n a))). ES = mean of losses >= VaR.
             Assumes the window is representative of the next period; the tail rests on few
             points (a 99 % VaR from 250 observations uses the 2-3 worst).
parametric   normal: VaR = -mu + z_a sigma, ES = -mu + sigma phi(z_a) / (1 - a).
             Student-t (df > 2, unit-variance scaling): VaR = -mu + sigma s t_a,
             ES = -mu + sigma s f(t_a) (df + t_a^2) / ((df - 1)(1 - a)), s = sqrt((df - 2) / df).
             Valid for P&L that is (close to) normal - linear portfolios; for options use
             Monte Carlo full revaluation or ``delta_normal_var`` (labelled an approximation).
             ``scale_horizon`` applies the square-root-of-time rule (i.i.d., zero mean) - stated
             as an assumption on the result.
monte carlo  full revaluation of a ``PortfolioSnapshot`` on P-measure scenarios (T5 valuation),
             with a distribution-free confidence interval for the VaR. Its accuracy is that of
             the scenario model.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from fdsb.risk.portfolio import PortfolioSnapshot
from fdsb.simulation.convergence import quantile_ci
from fdsb.simulation.paths import PathSet, require_measure


@dataclass(frozen=True)
class RiskEstimate:
    method: str
    level: float
    var: float
    es: float
    n: int | None = None
    horizon: str = "1 period"
    units: str = "currency"
    ci: tuple | None = None                 # VaR confidence interval (Monte Carlo / historical)
    assumptions: tuple = field(default=())
    loss_convention: str = "positive = loss"


def _check_level(level):
    if not (np.isfinite(level) and 0 < level < 1):
        raise ValueError("confidence level must be in (0, 1)")


def _check_finite(**values):
    for name, v in values.items():
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not np.isfinite(v):
            raise ValueError(f"{name} must be a finite number (no NaN or +/-inf)")


def historical_var(pnl, level: float = 0.99, quantile_method: str = "linear", units: str = "currency",
                   horizon: str = "1 period", ci_level: float | None = 0.95) -> RiskEstimate:
    _check_level(level)
    p = np.asarray(pnl, dtype=float)
    p = p[np.isfinite(p)]
    if p.size < 2:
        raise ValueError("need at least two P&L observations")
    losses = -p
    var = float(np.quantile(losses, level, method=quantile_method))
    tail = losses[losses >= var]
    es = float(tail.mean()) if tail.size else var
    ci = quantile_ci(losses, level, ci_level)[1:] if ci_level else None
    return RiskEstimate("historical", level, var, es, int(p.size), horizon, units, ci,
                        (f"empirical {quantile_method} quantile", "the window represents the horizon"))


def parametric_var(mu: float, sigma: float, level: float = 0.99, dist: str = "normal", df: float | None = None,
                   units: str = "currency", horizon: str = "1 period") -> RiskEstimate:
    """VaR / ES of P&L with mean ``mu`` and standard deviation ``sigma``."""
    _check_level(level)
    _check_finite(mu=mu, sigma=sigma)
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    if dist == "normal":
        z = stats.norm.ppf(level)
        var, es = -mu + z * sigma, -mu + sigma * stats.norm.pdf(z) / (1 - level)
        assume = ("normal P&L",)
    elif dist == "t":
        if df is None:
            raise ValueError("Student-t needs df > 2")
        _check_finite(df=df)
        if df <= 2:
            raise ValueError("Student-t needs df > 2")
        s = np.sqrt((df - 2) / df)
        t = stats.t.ppf(level, df)
        var = -mu + sigma * s * t
        es = -mu + sigma * s * stats.t.pdf(t, df) * (df + t * t) / ((df - 1) * (1 - level))
        assume = (f"Student-t P&L, df={df:g}, scaled to standard deviation sigma",)
    else:
        raise ValueError("dist must be 'normal' or 't'")
    return RiskEstimate(f"parametric ({dist})", level, float(var), float(es), None, horizon, units, None, assume)


def parametric_var_from_pnl(pnl, level=0.99, dist="normal", df=None, units="currency") -> RiskEstimate:
    p = np.asarray(pnl, dtype=float)
    p = p[np.isfinite(p)]
    if p.size < 2:
        raise ValueError("need at least two finite P&L observations")
    est = parametric_var(float(p.mean()), float(p.std(ddof=1)), level, dist, df, units)
    return RiskEstimate(est.method, est.level, est.var, est.es, int(p.size), est.horizon, units, None,
                        est.assumptions + ("mean and standard deviation estimated from the sample",))


def scale_horizon(est: RiskEstimate, periods: float) -> RiskEstimate:
    """Square-root-of-time scaling of a zero-mean parametric estimate (i.i.d. assumption)."""
    if not est.method.startswith("parametric"):
        raise ValueError("square-root-of-time scaling is only applied to parametric estimates")
    _check_finite(periods=periods)
    if periods <= 0:
        raise ValueError("periods must be positive")
    _check_finite(var=est.var, es=est.es)
    f = np.sqrt(periods)
    return RiskEstimate(est.method, est.level, est.var * f, est.es * f, est.n, f"{periods:g} periods", est.units, None,
                        est.assumptions + (f"sqrt-of-time scaling x{f:.4f} (i.i.d., zero mean)",))


def delta_normal_var(snapshot: PortfolioSnapshot, prices, vols, cov_returns, names, level=0.99, r=0.0) -> RiskEstimate:
    """Linear (delta) approximation: dV = sum delta_notional_i * r_i, r ~ N(0, cov) per period.

    ``cov_returns`` is the covariance of the underlyings' period returns, in the order of
    ``names``. For options this ignores gamma and vega - an APPROXIMATION, labelled as such."""
    exp = snapshot.exposures(prices, vols, r)
    d = np.array([exp.loc[n, "delta_notional"] if n in exp.index else 0.0 for n in names])
    cov = np.asarray(cov_returns, dtype=float)
    if cov.shape != (len(names), len(names)) or not np.all(np.isfinite(cov)):
        raise ValueError("cov_returns must be a finite square matrix matching names")
    sigma = float(np.sqrt(d @ cov @ d))
    est = parametric_var(0.0, sigma, level)
    has_opt = any(h.kind == "OPT" for h in snapshot.holdings)
    note = ("delta-normal: linear in returns, zero mean",) + \
           (("APPROXIMATION for options: gamma and vega ignored",) if has_opt else ())
    return RiskEstimate("delta-normal", level, est.var, est.es, None, "1 period", "currency", None, note)


def monte_carlo_var(snapshot: PortfolioSnapshot, pathset: PathSet, base_prices, vols=None, level=0.99, r=0.0,
                    price_map: dict | None = None) -> RiskEstimate:
    """Full revaluation of the snapshot at the path set's terminal prices (P measure only).

    ``price_map`` maps snapshot price keys (underlying or (underlying, expiry)) to path-set
    names; by default each underlying is simulated under its own name. A simulated price
    moves every price key of that underlying by the same relative amount."""
    require_measure(pathset, "P", "VaR")
    scen = {}
    for key, base in base_prices.items():
        name = (price_map or {}).get(key, key[0] if isinstance(key, tuple) else key)
        if name not in pathset.names:
            raise KeyError(f"no simulated path for {name!r}")
        i = pathset.names.index(name)
        scen[key] = base * pathset.terminal[:, i] / pathset.s0[i]
    days = pathset.horizon_years * 365.0
    pnl = snapshot.scenario_pnl(base_prices, scen, vols, r, days_forward=days)
    est = historical_var(pnl, level, units="currency", horizon=f"{days:.2f} calendar days")
    return RiskEstimate("monte carlo (full revaluation)", level, est.var, est.es, est.n, est.horizon, "currency", est.ci,
                        (f"P-measure scenarios: {pathset.method}", "implied volatility held constant",
                         "options revalued with T5 Black-76", "cash constant over the horizon"))
