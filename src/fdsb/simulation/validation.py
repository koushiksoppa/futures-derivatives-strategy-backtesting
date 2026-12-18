"""Statistical validation of simulated paths against the model that generated them.

For GBM over horizon T the terminal log return of asset i is normal with mean
(mu_i - sigma_i^2 / 2) T and variance sigma_i^2 T, E[S_T] = S_0 exp(mu_i T), and log returns of
assets i, j have correlation R_ij. ``validate_gbm`` tests each of these on a ``PathSet``:

mean        z = (mean - m) / (s / sqrt(n))
variance    chi-square: (n - 1) s^2 / v ~ chi2(n - 1) (two-sided)
normality   Kolmogorov-Smirnov of the standardised log returns against N(0, 1)
E[S_T]      z-test of the mean terminal price
correlation Fisher z = atanh(r), standard error 1 / sqrt(n - 3)

A test passes when its p-value exceeds ``alpha`` (default 0.001: with many tests a few
p-values below 5% are expected by chance). Antithetic path sets break independence: their
log-return mean is exact by construction (checked as such), E[S_T] is tested on pair
averages, and the correlation test is skipped.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from fdsb.simulation.paths import PathSet, antithetic_pair_means


def validate_gbm(pathset: PathSet, alpha: float = 1e-3) -> pd.DataFrame:
    if pathset.method != "gbm":
        raise ValueError("validate_gbm checks GBM path sets")
    prov = pathset.provenance
    T = pathset.horizon_years
    X = pathset.log_returns()
    n, k = X.shape
    anti = bool(prov.get("antithetic"))
    rows = []
    for i, name in enumerate(pathset.names):
        mu, sig = prov["drift"][name], prov["vol"][name]
        x = X[:, i]
        m_th, v_th = (mu - 0.5 * sig ** 2) * T, sig ** 2 * T
        if sig == 0:
            ok = np.allclose(x, m_th)
            rows.append({"asset": name, "test": "deterministic path", "statistic": float(np.abs(x - m_th).max()),
                         "p_value": 1.0 if ok else 0.0, "passed": ok})
            continue
        if anti:
            # each antithetic pair averages to the model mean exactly (Z and -Z): check exactness
            dev = float(np.abs(antithetic_pair_means(x) - m_th).max())
            z, p_mean = dev, 1.0 if dev <= 1e-9 * max(1.0, abs(m_th) + np.sqrt(v_th)) else 0.0
        else:
            z = (x.mean() - m_th) / (x.std(ddof=1) / np.sqrt(n))
            p_mean = 2 * stats.norm.sf(abs(z))
        chi = (n - 1) * x.var(ddof=1) / v_th
        p_var = 2 * min(stats.chi2.cdf(chi, n - 1), stats.chi2.sf(chi, n - 1))
        ks = stats.kstest((x - m_th) / np.sqrt(v_th), "norm")
        ST = pathset.terminal[:, i]
        stm = antithetic_pair_means(ST) if anti else ST
        z_s = (stm.mean() - pathset.s0[i] * np.exp(mu * T)) / (stm.std(ddof=1) / np.sqrt(len(stm)))
        p_s = 2 * stats.norm.sf(abs(z_s))
        for test, stat, p in (("log-return mean", z, p_mean), ("log-return variance", chi, p_var),
                              ("normality (KS)", ks.statistic, ks.pvalue), ("E[S_T]", z_s, p_s)):
            rows.append({"asset": name, "test": test, "statistic": float(stat), "p_value": float(p),
                         "passed": bool(p > alpha)})
    corr = np.asarray(prov.get("corr")) if prov.get("corr") is not None else None
    if k > 1 and corr is not None and not anti:
        r = np.corrcoef(X.T)
        for i in range(k):
            for j in range(i + 1, k):
                if np.std(X[:, i]) == 0 or np.std(X[:, j]) == 0:
                    continue
                zf = (np.arctanh(np.clip(r[i, j], -0.999999, 0.999999))
                      - np.arctanh(np.clip(corr[i, j], -0.999999, 0.999999))) * np.sqrt(n - 3)
                p = 2 * stats.norm.sf(abs(zf))
                rows.append({"asset": f"{pathset.names[i]}~{pathset.names[j]}", "test": "correlation",
                             "statistic": float(zf), "p_value": float(p), "passed": bool(p > alpha)})
    return pd.DataFrame(rows)


def validate_bootstrap(pathset: PathSet, historical_log_returns: pd.DataFrame, alpha: float = 1e-3) -> pd.DataFrame:
    """Mean of the simulated h-step log return equals h x the historical mean (circular bootstrap)."""
    if pathset.method == "gbm":
        raise ValueError("validate_bootstrap checks bootstrap path sets")
    X = pathset.log_returns()
    hist = historical_log_returns.dropna(how="any")[list(pathset.names)].to_numpy(float)
    rows = []
    for i, name in enumerate(pathset.names):
        target = pathset.steps * hist[:, i].mean()
        x = X[:, i]
        z = (x.mean() - target) / (x.std(ddof=1) / np.sqrt(len(x)))
        p = 2 * stats.norm.sf(abs(z))
        rows.append({"asset": name, "test": "h-step mean = h x historical mean", "statistic": float(z),
                     "p_value": float(p), "passed": bool(p > alpha)})
    return pd.DataFrame(rows)
