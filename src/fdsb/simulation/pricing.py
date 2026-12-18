"""Risk-neutral (Q) Monte Carlo valuation of European options and option strategies.

    V = exp(-r T) * E_Q[payoff(S_T)]  ~  exp(-r T) * mean(payoff_i)       SE = exp(-r T) s / sqrt(n)

Only Q-measure path sets are accepted (``MeasureError`` otherwise): real-world (P) paths
carry an estimated drift and would give a wrong price. Payoffs are T5's intrinsic values
(``fdsb.options.payoff.leg_value`` with T = 0), so Monte Carlo and the T5 analytics value
contracts identically. For antithetic path sets the standard error is computed from pair
averages (the pairs are not independent draws). The path horizon must equal each leg's time
to expiry - one expiry per valuation.

This exists to validate the simulation engine against Black-76 and to value payoffs that
have no closed form; it does not replace Black-76 where Black-76 applies.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fdsb.options.payoff import leg_value
from fdsb.options.strategy import OptionStrategy
from fdsb.simulation.paths import PathSet, antithetic_pair_means, require_measure


@dataclass(frozen=True)
class MCPrice:
    value: float
    se: float
    ci_low: float
    ci_high: float
    n_paths: int
    measure: str = "Q"


def _price_from_payoffs(payoff: np.ndarray, r: float, T: float, antithetic: bool) -> MCPrice:
    disc = np.exp(-r * T)
    x = antithetic_pair_means(payoff) if antithetic else payoff
    v = disc * float(x.mean())
    se = disc * float(x.std(ddof=1) / np.sqrt(len(x)))
    return MCPrice(v, se, v - 1.96 * se, v + 1.96 * se, len(payoff))


def mc_option_value(pathset: PathSet, strike: float, kind: str, r: float, asset: int | str = 0) -> MCPrice:
    """European call / put on one simulated underlying (``kind`` 'call' or 'put')."""
    require_measure(pathset, "Q", "option valuation")
    i = pathset.names.index(asset) if isinstance(asset, str) else asset
    ST = pathset.terminal[:, i]
    if kind == "call":
        payoff = np.maximum(ST - strike, 0.0)
    elif kind == "put":
        payoff = np.maximum(strike - ST, 0.0)
    else:
        raise ValueError("kind must be 'call' or 'put'")
    return _price_from_payoffs(payoff, r, pathset.horizon_years, bool(pathset.provenance.get("antithetic")))


def mc_strategy_value(pathset: PathSet, strategy: OptionStrategy, r: float, asset: int | str = 0) -> MCPrice:
    """Position value of a single-expiry strategy (signed lots x lot size x multiplier)."""
    require_measure(pathset, "Q", "option valuation")
    if not strategy.single_expiry:
        raise ValueError("Monte Carlo valuation here handles one expiry; value multi-expiry strategies per expiry")
    i = pathset.names.index(asset) if isinstance(asset, str) else asset
    ST = pathset.terminal[:, i]
    payoff = sum(lg.units * leg_value(lg, ST, 0.0, 0.0) for lg in strategy.legs)
    return _price_from_payoffs(np.asarray(payoff, dtype=float), r, pathset.horizon_years,
                               bool(pathset.provenance.get("antithetic")))
