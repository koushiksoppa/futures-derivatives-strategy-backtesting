"""Real-world (P) GBM parameters from observed prices, with their provenance.

For per-period log returns x_t with mean m, standard deviation s and ``ppy`` periods a year:

    sigma = s * sqrt(ppy)            mu = m * ppy + sigma^2 / 2     (GBM arithmetic drift)
    se(m * ppy) = sigma * sqrt(ppy / n)   - the drift is estimated very imprecisely

Correlation is the sample correlation of the log returns on common dates. The result
records the data class and source of the input, the window and the number of observations,
so every P-measure simulation says what it was calibrated on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fdsb.events.classification import DataClass
from fdsb.simulation.paths import PathSpec


@dataclass(frozen=True)
class GBMCalibration:
    names: tuple
    mu: tuple
    sigma: tuple
    corr: tuple
    mu_se: tuple
    n_obs: int
    periods_per_year: float
    window: tuple
    data_class: str
    source: str
    dropped_rows: int

    def describe(self) -> str:
        return (f"calibrated on {self.n_obs} {self.data_class} observations ({self.source}), "
                f"{self.window[0]} to {self.window[1]}, {self.periods_per_year:g} periods / year")

    def to_spec(self, s0, horizon_years, steps, n_paths, seed=0, antithetic=False, mu_override=None) -> PathSpec:
        mu = self.mu if mu_override is None else tuple(mu_override)
        source = self.describe() + ("" if mu_override is None else "; drift overridden by the user")
        return PathSpec(self.names, tuple(s0), self.sigma, mu, horizon_years, steps, n_paths, "P", self.corr, seed,
                        antithetic, source)


def calibrate_gbm(prices: pd.DataFrame, periods_per_year: float, data_class, source: str) -> GBMCalibration:
    if not source:
        raise ValueError("source is required")
    dc = DataClass(data_class).value
    px = prices.astype(float)
    if (px <= 0).any().any():
        raise ValueError("prices must be positive for log returns")
    logret = np.log(px).diff().iloc[1:]
    full = logret.dropna(how="any")
    n = len(full)
    if n < 3:
        raise ValueError("need at least three complete return observations")
    m, s = full.mean().to_numpy(), full.std(ddof=1).to_numpy()
    sigma = s * np.sqrt(periods_per_year)
    mu = m * periods_per_year + 0.5 * sigma ** 2
    corr = np.corrcoef(full.to_numpy().T) if full.shape[1] > 1 else np.ones((1, 1))
    corr = np.atleast_2d(corr)
    np.fill_diagonal(corr, 1.0)
    return GBMCalibration(tuple(full.columns), tuple(mu), tuple(sigma), tuple(map(tuple, corr)),
                          tuple(sigma * np.sqrt(periods_per_year / n)),     # se of the annualised log drift
                          n, float(periods_per_year), (str(full.index[0]), str(full.index[-1])), dc, source,
                          len(logret) - n)
