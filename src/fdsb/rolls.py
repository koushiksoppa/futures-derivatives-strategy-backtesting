"""Futures contract rolling and continuous-series construction.

A futures strategy holds the front contract and *rolls* into the next one
before expiry. Naively splicing contract prices creates artificial jumps
at every roll (= the calendar spread), which a backtest would book as
P&L. Three standard constructions are implemented:

* ``none``     - raw splice (what free "continuous" feeds such as
                 Yahoo's ``CL=F`` provide). Has fake roll gaps.
* ``backadjust`` (Panama) - shift history by the roll gap so price
                 *differences* (= $ P&L per contract) are correct.
* ``ratio``    - scale history by the roll ratio so *returns* are correct
                 (prices stay positive).

Also includes a synthetic term-structure generator (cost-of-carry with a
mean-reverting convenience yield) used to test and demonstrate roll yield.
"""

import numpy as np
import pandas as pd


def roll_schedule(expiries: pd.Series, index, days_before=5):
    """Map each date to the contract held: roll ``days_before`` trading
    days ahead of expiry. ``expiries``: contract -> expiry date."""
    expiries = expiries.sort_values()
    held = pd.Series(index=index, dtype=object)
    roll_dates = {}
    pos = 0
    contracts = list(expiries.index)
    for i, d in enumerate(index):
        while pos < len(contracts) - 1:
            exp_idx = index.searchsorted(expiries.iloc[pos])
            if i >= exp_idx - days_before:
                pos += 1
                roll_dates[d] = contracts[pos]
            else:
                break
        held.iloc[i] = contracts[pos]
    return held, roll_dates


def continuous_series(prices: pd.DataFrame, held: pd.Series, method="backadjust"):
    """Build a continuous price from per-contract prices (date x contract)."""
    raw = pd.Series([prices.at[d, c] for d, c in held.items()], index=held.index)
    if method == "none":
        return raw

    adj = raw.copy()
    changes = held.ne(held.shift()) & held.shift().notna()
    # walk backwards so earlier history accumulates all later roll gaps
    for d in reversed(held.index[changes]):
        i = held.index.get_loc(d)
        old_c, new_c = held.iloc[i - 1], held.iloc[i]
        new_px, old_px = prices.at[d, new_c], prices.at[d, old_c]
        if method == "backadjust":
            adj.iloc[:i] = adj.iloc[:i] + (new_px - old_px)
        elif method == "ratio":
            adj.iloc[:i] = adj.iloc[:i] * (new_px / old_px)
        else:
            raise ValueError(method)
    return adj


def synthetic_term_structure(n_days=1500, n_contracts=None, spot0=75.0, vol=0.35,
                             r=0.03, storage=0.02, cy_mean=0.04, cy_vol=0.08,
                             cy_speed=2.0, months_between=1, seed=11):
    """Spot + monthly futures chain under cost of carry:
    F(t,T) = S_t * exp((r + storage - y_t) * (T - t)), y_t mean-reverting
    convenience yield (contango when y < r + storage, backwardation otherwise).
    """
    rng = np.random.default_rng(seed)
    dt = 1 / 252
    index = pd.bdate_range("2018-01-01", periods=n_days)
    y = np.empty(n_days)
    s = np.empty(n_days)
    y[0], s[0] = cy_mean, spot0
    for t in range(1, n_days):
        y[t] = y[t - 1] + cy_speed * (cy_mean - y[t - 1]) * dt + cy_vol * np.sqrt(dt) * rng.normal()
        s[t] = s[t - 1] * np.exp((-0.5 * vol**2) * dt + vol * np.sqrt(dt) * rng.normal())

    n_contracts = n_contracts or int(n_days / 21 / months_between) + 3
    expiries = pd.Series(
        [index[0] + pd.DateOffset(months=months_between * (k + 1)) for k in range(n_contracts)],
        index=[f"C{k + 1:02d}" for k in range(n_contracts)],
    )
    prices = {}
    for c, exp in expiries.items():
        tau = np.maximum((exp - index).days.to_numpy() / 365.0, 0)
        f = s * np.exp((r + storage - y) * tau)
        prices[c] = np.where(index <= exp, f, np.nan)
    return pd.Series(s, index, name="spot"), pd.DataFrame(prices, index), expiries, pd.Series(y, index)


def roll_yield(front, second, days_between):
    """Annualised roll yield from front/next contract prices (positive in backwardation)."""
    return np.log(front / second) * 365 / days_between
