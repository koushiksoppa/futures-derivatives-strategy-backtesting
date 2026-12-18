"""Out-of-sample comparison of volatility forecasts.

``rolling_forecasts`` produces one-step-ahead variance forecasts for every period from
``start`` on, each using only returns before that period:

historical  sample variance of the previous ``hist_window`` returns
ewma        the EWMA recursion (``ewma.py``)
garch       GARCH(1,1) refitted every ``refit_every`` periods on all returns so far; between
            refits the fitted parameters are rolled forward with the realised returns

``evaluate_forecasts`` scores forecasts f_t against a realised proxy (squared return) with
MSE, QLIKE = mean(proxy/f - log(proxy/f) - 1) (robust to the noise of the proxy, Patton 2011)
and the Mincer-Zarnowitz regression proxy = a + b f (unbiased forecasts: a = 0, b = 1).
Squared returns are a very noisy proxy: rankings are evidence, not proof, and nothing here
claims that one model forecasts better in general.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fdsb.volatility.ewma import ewma_variance
from fdsb.volatility.garch import fit_garch


def rolling_forecasts(returns: pd.Series, start: int, hist_window: int = 60, lam: float = 0.94,
                      refit_every: int = 250, garch: bool = True) -> pd.DataFrame:
    r = pd.Series(returns, dtype=float).dropna()
    x = r.to_numpy()
    n = len(x)
    if not hist_window <= start < n:
        raise ValueError("start must be at least hist_window and inside the sample")
    out = pd.DataFrame(index=r.index[start:])
    out["realised_sq"] = x[start:] ** 2
    out["historical"] = [x[t - hist_window:t].var(ddof=1) for t in range(start, n)]
    ew = ewma_variance(r, lam, init_window=min(30, start))
    out["ewma"] = ew.iloc[start:].to_numpy()
    if garch:
        g = np.full(n - start, np.nan)
        fit, s2, mu = None, None, 0.0
        for i, t in enumerate(range(start, n)):
            if fit is None or (t - start) % refit_every == 0:
                fit = fit_garch(x[:t])                       # data strictly before t
                mu = fit.mu
                s2 = fit.omega + fit.alpha * (x[t - 1] - mu) ** 2 + fit.beta * fit.sigma2[-1]
            g[i] = s2
            s2 = fit.omega + fit.alpha * (x[t] - mu) ** 2 + fit.beta * s2   # roll forward with r_t (known after t)
        out["garch"] = g
    return out


def evaluate_forecasts(table: pd.DataFrame, proxy: str = "realised_sq") -> pd.DataFrame:
    y = table[proxy].to_numpy(float)
    rows = {}
    for col in table.columns:
        if col == proxy:
            continue
        f = table[col].to_numpy(float)
        ok = np.isfinite(f) & (f > 0) & np.isfinite(y)
        fo, yo = f[ok], y[ok]
        ratio = np.where(yo > 0, yo / fo, np.nan)
        qlike = np.nanmean(ratio - np.log(ratio) - 1) if np.any(yo > 0) else np.nan
        b, a = np.polyfit(fo, yo, 1) if len(fo) > 2 else (np.nan, np.nan)
        rows[col] = {"n": int(ok.sum()), "mse": float(np.mean((yo - fo) ** 2)), "qlike": float(qlike),
                     "mz_intercept": float(a), "mz_slope": float(b)}
    return pd.DataFrame(rows).T
