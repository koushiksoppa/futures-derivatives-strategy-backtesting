"""Bar sampling from trades: time, tick, volume and dollar bars.

Sampling by activity (ticks / volume / dollars) instead of clock time
produces returns that are closer to i.i.d. Gaussian, because more bars
are formed when more information arrives (Lopez de Prado, AFML ch. 2).
"""

import numpy as np
import pandas as pd
from scipy import stats


def _trades(ticks):
    t = ticks[ticks["trade_size"] > 0]
    return t[["timestamp", "trade_price", "trade_size"]].reset_index(drop=True)


def _ohlcv(trades, group):
    g = trades.groupby(group)
    bars = pd.DataFrame({
        "timestamp": g["timestamp"].last(),
        "open": g["trade_price"].first(),
        "high": g["trade_price"].max(),
        "low": g["trade_price"].min(),
        "close": g["trade_price"].last(),
        "volume": g["trade_size"].sum(),
        "n_trades": g.size(),
    })
    return bars.reset_index(drop=True)


def time_bars(ticks, freq="1min"):
    tr = _trades(ticks)
    return _ohlcv(tr, tr["timestamp"].dt.floor(freq))


def tick_bars(ticks, n=500):
    tr = _trades(ticks)
    return _ohlcv(tr, np.arange(len(tr)) // n)


def volume_bars(ticks, threshold=2000):
    tr = _trades(ticks)
    return _ohlcv(tr, (tr["trade_size"].cumsum() // threshold).to_numpy())


def dollar_bars(ticks, threshold=10_000_000):
    tr = _trades(ticks)
    dollars = (tr["trade_price"] * tr["trade_size"]).cumsum()
    return _ohlcv(tr, (dollars // threshold).to_numpy())


def bar_statistics(bars_by_type: dict) -> pd.DataFrame:
    """Normality / serial-correlation diagnostics of log returns per bar type."""
    rows = {}
    for name, bars in bars_by_type.items():
        r = np.log(bars["close"]).diff().dropna()
        jb, _ = stats.jarque_bera(r)
        rows[name] = {
            "bars": len(bars),
            "Jarque-Bera": jb,
            "Excess kurtosis": stats.kurtosis(r),
            "Lag-1 autocorr": r.autocorr(1),
            "Std of bar count/hour": bars.groupby(bars["timestamp"].dt.floor("h")).size().std(),
        }
    return pd.DataFrame(rows).T
