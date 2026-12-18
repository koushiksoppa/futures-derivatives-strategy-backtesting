"""GARCH(1,1) with Gaussian quasi-maximum likelihood.

Model (eps_t = r_t - mu, mu = sample mean when ``demean`` else 0):

    sigma^2_t = omega + alpha * eps^2_{t-1} + beta * sigma^2_{t-1}
    log L     = -1/2 * sum_t [ log(2 pi) + log sigma^2_t + eps^2_t / sigma^2_t ]

Constraints: omega > 0, alpha >= 0, beta >= 0, alpha + beta < 1 (covariance stationarity);
unconditional variance omega / (1 - alpha - beta). The recursion starts at the sample variance
of eps (a common, documented choice).

Estimation and its failure cases
--------------------------------
* Returns are scaled by 100 internally (variances ~1 instead of ~1e-4) for numerical
  stability; omega and the log-likelihood are converted back (log L = log L_scaled + n log 100).
* SLSQP with bounds and the stationarity inequality, from several starting points; the best
  converged likelihood is kept and the spread across starts is reported.
* Standard errors from a finite-difference Hessian of the negative log-likelihood (NaN with a
  warning when the Hessian is not positive definite, typically at a boundary).
* Warnings, never silent: fewer than 250 returns; a parameter at its bound; persistence
  alpha + beta >= 0.999 (near-integrated, forecasts revert extremely slowly); optimiser not
  converged; starts disagreeing.

Forecasts:  sigma^2_{T+1} = omega + alpha eps^2_T + beta sigma^2_T,
            sigma^2_{T+h} = V_L + (alpha + beta)^(h-1) (sigma^2_{T+1} - V_L),   V_L = omega / (1 - alpha - beta)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize

SCALE = 100.0
LOG2PI = np.log(2 * np.pi)
DEFAULT_STARTS = ((0.05, 0.90), (0.10, 0.80), (0.15, 0.60), (0.03, 0.95), (0.20, 0.30))


def _finite(name, x) -> np.ndarray:
    try:
        a = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be numeric") from None
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite (no NaN or +/-inf)")
    return a


def _scalars(**values):
    for name, v in values.items():
        if isinstance(v, bool) or _finite(name, v).ndim != 0:
            raise ValueError(f"{name} must be a finite scalar")


def _check_inputs(eps, omega, alpha, beta, sigma2_0) -> np.ndarray:
    e = _finite("eps", eps)
    if e.ndim != 1 or e.size == 0:
        raise ValueError("eps must be a non-empty one-dimensional series")
    _scalars(omega=omega, alpha=alpha, beta=beta, sigma2_0=sigma2_0)
    return e


def _variance(e, omega, alpha, beta, sigma2_0) -> np.ndarray:
    s2 = np.empty(len(e))
    s2[0] = sigma2_0
    for t in range(1, len(e)):
        s2[t] = omega + alpha * e[t - 1] ** 2 + beta * s2[t - 1]
    return s2


def _loglik(e, omega, alpha, beta, sigma2_0) -> float:
    """Unchecked log-likelihood used inside the optimiser (-inf for an invalid variance path)."""
    s2 = _variance(e, omega, alpha, beta, sigma2_0)
    if np.any(s2 <= 0) or not np.all(np.isfinite(s2)):
        return -np.inf
    return float(-0.5 * np.sum(LOG2PI + np.log(s2) + e ** 2 / s2))


def garch_variance(eps, omega, alpha, beta, sigma2_0) -> np.ndarray:
    """Conditional variances sigma^2_t for t = 0..n-1 (sigma^2_0 given). Inputs must be finite."""
    return _variance(_check_inputs(eps, omega, alpha, beta, sigma2_0), omega, alpha, beta, sigma2_0)


def garch_loglik(eps, omega, alpha, beta, sigma2_0) -> float:
    """Gaussian log-likelihood. Non-finite inputs raise; finite parameters that give a
    non-positive variance return -inf (so optimisers can probe outside the constraints)."""
    return _loglik(_check_inputs(eps, omega, alpha, beta, sigma2_0), omega, alpha, beta, sigma2_0)


def _check_starts(starts) -> tuple:
    try:
        pairs = tuple((float(a), float(b)) for a, b in starts)
    except (TypeError, ValueError):
        raise ValueError("starts must be (alpha, beta) pairs") from None
    if not pairs:
        raise ValueError("starts must contain at least one (alpha, beta) pair")
    for a, b in pairs:
        if not (np.isfinite(a) and np.isfinite(b) and a >= 0 and b >= 0 and a + b < 1):
            raise ValueError(f"invalid start (alpha={a}, beta={b}): need finite alpha, beta >= 0, alpha + beta < 1")
    return pairs


@dataclass
class GarchFit:
    omega: float
    alpha: float
    beta: float
    mu: float
    loglik: float
    n: int
    converged: bool
    persistence: float
    uncond_var: float
    se: dict
    sigma2: np.ndarray
    last_eps: float
    warnings: list = field(default_factory=list)
    starts: pd.DataFrame | None = None

    def summary(self) -> dict:
        return {"omega": self.omega, "alpha": self.alpha, "beta": self.beta, "persistence": self.persistence,
                "uncond_vol_per_period": float(np.sqrt(self.uncond_var)) if np.isfinite(self.uncond_var) else np.nan,
                "loglik": self.loglik, "n": self.n, "converged": self.converged, "warnings": "; ".join(self.warnings)}


def _hessian(f, x, h=1e-4):
    k = len(x)
    H = np.empty((k, k))
    for i in range(k):
        for j in range(k):
            ei, ej = np.eye(k)[i] * h, np.eye(k)[j] * h
            H[i, j] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h * h)
    return H


def fit_garch(returns, demean: bool = True, starts=DEFAULT_STARTS, min_obs: int = 250) -> GarchFit:
    r = _finite("returns", pd.Series(returns, dtype=float).to_numpy())   # NaN / inf rejected, not dropped:
    if not isinstance(demean, (bool, np.bool_)):                           # dropping would splice the recursion
        raise ValueError("demean must be True or False")
    if isinstance(min_obs, bool) or not isinstance(min_obs, (int, np.integer)) or min_obs < 1:
        raise ValueError("min_obs must be a positive integer")
    starts = _check_starts(starts)
    n = len(r)
    if n < 20:
        raise ValueError("GARCH needs at least 20 returns (250+ recommended)")
    mu = float(r.mean()) if demean else 0.0
    e = (r - mu) * SCALE
    v0 = float(e.var())
    if v0 <= 0:
        raise ValueError("returns have zero variance")
    nll = lambda p: -_loglik(e, p[0], p[1], p[2], v0)                         # noqa: E731
    cons = [{"type": "ineq", "fun": lambda p: 1 - 1e-6 - p[1] - p[2]}]
    bounds = [(1e-8 * v0, 10 * v0), (0.0, 1.0), (0.0, 1.0)]
    rows, best = [], None
    for a0, b0 in starts:
        x0 = np.array([v0 * (1 - a0 - b0), a0, b0])
        res = optimize.minimize(nll, x0, method="SLSQP", bounds=bounds, constraints=cons,
                                options={"maxiter": 500, "ftol": 1e-10})
        rows.append({"start_alpha": a0, "start_beta": b0, "omega": res.x[0] / SCALE ** 2, "alpha": res.x[1],
                     "beta": res.x[2], "loglik": -res.fun + n * np.log(SCALE), "converged": bool(res.success)})
        if res.success and (best is None or res.fun < best.fun):
            best = res
    starts_df = pd.DataFrame(rows)
    warnings = []
    if best is None:                                     # report the best attempt, flagged as not converged
        best = optimize.minimize(nll, np.array([v0 * 0.05, 0.05, 0.9]), method="SLSQP", bounds=bounds,
                                 constraints=cons)
        warnings.append("optimiser did not converge from any starting point")
    om, a, b = best.x
    conv = bool(best.success)
    ok = starts_df[starts_df["converged"]]
    if len(ok) > 1 and (ok["loglik"].max() - ok["loglik"].min()) > 1e-3 * max(1.0, abs(ok["loglik"].max())):
        warnings.append("starting points reached different optima (best one kept)")
    if n < min_obs:
        warnings.append(f"only {n} returns (estimates are imprecise below {min_obs})")
    if a + b >= 0.999:
        warnings.append(f"persistence alpha + beta = {a + b:.4f} >= 0.999 (near-integrated)")
    if a < 1e-6 or b < 1e-6:
        warnings.append("a parameter is at its lower bound (zero)")
    H = _hessian(nll, best.x)
    se = {"omega": np.nan, "alpha": np.nan, "beta": np.nan}
    try:
        cov = np.linalg.inv(H)
        if np.all(np.diag(cov) > 0):
            sd = np.sqrt(np.diag(cov))
            se = {"omega": sd[0] / SCALE ** 2, "alpha": sd[1], "beta": sd[2]}
        else:
            warnings.append("Hessian not positive definite: standard errors unavailable")
    except np.linalg.LinAlgError:
        warnings.append("Hessian singular: standard errors unavailable")
    pers = a + b
    omega = om / SCALE ** 2
    s2 = _variance(e, om, a, b, v0) / SCALE ** 2
    loglik = float(-best.fun + n * np.log(SCALE))      # back to original return units
    return GarchFit(omega, a, b, mu, loglik, n, conv, pers,
                    omega / (1 - pers) if pers < 1 else np.inf, se, s2, float(e[-1] / SCALE), warnings, starts_df)


def garch_forecast(fit: GarchFit, horizon: int) -> np.ndarray:
    """Per-period variance forecasts sigma^2_{T+1} .. sigma^2_{T+h} (in return units squared)."""
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    s2_next = fit.omega + fit.alpha * fit.last_eps ** 2 + fit.beta * fit.sigma2[-1]
    h = np.arange(horizon)
    if fit.persistence >= 1:
        return s2_next + fit.omega * h
    return fit.uncond_var + fit.persistence ** h * (s2_next - fit.uncond_var)


def simulate_garch(omega, alpha, beta, n, seed=0, burn=1000, mu=0.0) -> np.ndarray:
    """Gaussian GARCH(1,1) returns (for tests); starts at the unconditional variance."""
    _scalars(omega=omega, alpha=alpha, beta=beta, mu=mu)
    if not (omega > 0 and alpha >= 0 and beta >= 0):
        raise ValueError("simulation needs omega > 0, alpha >= 0 and beta >= 0")
    if alpha + beta >= 1:
        raise ValueError("simulation needs alpha + beta < 1")
    for name, v, lo in (("n", n, 1), ("burn", burn, 0)):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < lo:
            raise ValueError(f"{name} must be an integer >= {lo}")
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n + burn)
    s2 = omega / (1 - alpha - beta)
    out = np.empty(n + burn)
    for t in range(n + burn):
        out[t] = np.sqrt(s2) * z[t]
        s2 = omega + alpha * out[t] ** 2 + beta * s2
    return out[burn:] + mu
