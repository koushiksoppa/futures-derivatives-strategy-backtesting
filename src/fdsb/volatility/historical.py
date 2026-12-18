"""Historical (close-to-close) volatility.

    sigma_hat = sqrt(ppy / (n - 1) * sum (r_i - r_bar)^2)

over a trailing window of ``window`` returns (or the whole sample with ``window=None``),
annualised with ``periods_per_year``. The value at time t uses returns up to and including t;
use it as a forecast for t + 1 only after shifting by one period.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def historical_vol(returns: pd.Series, window: int | None, periods_per_year: float) -> pd.Series | float:
    r = pd.Series(returns, dtype=float)
    if window is None:
        r = r.dropna()
        return float(r.std(ddof=1) * np.sqrt(periods_per_year)) if len(r) > 1 else float("nan")
    if window < 2:
        raise ValueError("window must be at least 2")
    return r.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(periods_per_year)
