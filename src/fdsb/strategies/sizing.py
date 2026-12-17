"""Volatility-targeted position sizing in contracts."""

import numpy as np
import pandas as pd

from fdsb.contracts import get_contract


def dollar_vol_per_contract(close, span=36, min_periods=20):
    """Annualised $ volatility of one contract from EWMA of price changes.

    Uses price *differences* (not % returns): robust to negative prices
    and directly in P&L units.
    """
    mult = pd.Series({s: get_contract(s).multiplier for s in close.columns})
    price_vol = close.diff().ewm(span=span, min_periods=min_periods).std()
    return price_vol * np.sqrt(252) * mult


def vol_target_contracts(forecast, close, equity, target_vol=0.15, idm=None):
    """contracts = forecast * (equity * target_vol * idm / N) / $vol per contract

    ``forecast`` is a date x symbol signal roughly in [-1, 1].
    ``idm`` (instrument diversification multiplier) scales risk up because
    instruments are imperfectly correlated; default sqrt(N) capped at 2.5.
    """
    n = forecast.notna().sum(axis=1).clip(lower=1)
    idm = np.minimum(np.sqrt(n), 2.5) if idm is None else idm
    risk_per_instrument = equity * target_vol * idm / n
    dv = dollar_vol_per_contract(close)
    return forecast.mul(risk_per_instrument, axis=0) / dv
