"""Theoretical payoff and P&L of option strategies.

Everything here is **theoretical**: expiry payoffs from intrinsic value, and
values before expiry from Black-76. It is never execution P&L - that comes
from fills in ``fdsb.options.execution`` and the T4 engine. Results carry a
``basis`` label saying which one they are.

Conventions
-----------
* ``S`` is the underlying price at expiry (for values before expiry: the
  futures / forward price of the legs' expiry, the Black-76 input).
* Leg value = ``units * intrinsic`` with ``units = side * lots * lot_size *
  multiplier``; P&L = value - cost, cost = ``units * premium``.
* Expiry payoff, breakevens and max profit / loss need one common expiry for
  all option legs; for several expiries use ``theoretical_pnl``.

Max profit / max loss and breakevens are exact: the expiry payoff of a
strategy is piecewise linear in ``S`` with kinks only at strikes, so it is
evaluated at ``S = 0`` and every strike, and its slope beyond the highest
strike decides whether profit or loss is unbounded (``inf``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fdsb.options import black76
from fdsb.options.strategy import OptionLeg, OptionStrategy

EXPIRY_BASIS = "theoretical: intrinsic value at expiry (not execution P&L)"
MODEL_BASIS = "theoretical: Black-76 value before expiry (not execution P&L)"


class MultiExpiryError(ValueError):
    """Expiry payoff requested for legs with different expiries."""


def intrinsic(leg: OptionLeg, S) -> np.ndarray:
    S = np.asarray(S, dtype=float)
    if not leg.is_option:
        return S                                     # futures leg: value of the underlying
    return np.maximum(S - leg.strike, 0.0) if leg.is_call else np.maximum(leg.strike - S, 0.0)


def leg_value(leg: OptionLeg, F, T: float, sigma: float, r: float = 0.0) -> np.ndarray:
    """Per-unit theoretical value of one leg (public valuation primitive, used by T6 risk).

    * option, ``T > 0``: discounted Black-76 price ``black76.price(F, K, T, sigma, r)``;
      ``sigma`` must be positive;
    * option, ``T <= 0``: undiscounted intrinsic value - equal to the cash amount per unit of
      ``fdsb.options.settlement.settle_at_expiry`` for a cash-settled European option;
    * futures leg: the price ``F`` itself (a linear position; only value *changes* matter).

    Position value = ``leg.units * leg_value(...)`` (signed lots x lot size x multiplier).
    ``F`` is the futures / forward price of the leg's expiry. Physical settlement and early
    exercise are not modelled; volatility is an input (no surface)."""
    F = np.asarray(F, dtype=float)
    if not leg.is_option:
        return F
    if T <= 0:
        return np.maximum(F - leg.strike, 0.0) if leg.is_call else np.maximum(leg.strike - F, 0.0)
    if not sigma > 0:
        raise ValueError(f"{leg.key}: volatility must be positive before expiry")
    return black76.price(F, leg.strike, T, sigma, r, "call" if leg.is_call else "put")


def _need_single_expiry(strategy: OptionStrategy):
    if not strategy.single_expiry:
        raise MultiExpiryError(f"{strategy.name}: legs expire on {strategy.expiries}; expiry payoff is only "
                               "defined for one expiry - use theoretical_pnl")


def _cost(leg: OptionLeg, include_premium: bool) -> float:
    if not include_premium:
        return 0.0
    if leg.premium is None:
        raise ValueError(f"premium missing for {leg.key}; pass include_premium=False for the gross payoff")
    return leg.units * leg.premium


def leg_payoffs(strategy: OptionStrategy, S, include_premium=True) -> pd.DataFrame:
    """Expiry P&L per leg and in total over the prices ``S``."""
    _need_single_expiry(strategy)
    S = np.atleast_1d(np.asarray(S, dtype=float))
    out = pd.DataFrame({"S": S})
    for name, lg in zip(strategy.leg_names(), strategy.legs):
        out[name] = lg.units * intrinsic(lg, S) - _cost(lg, include_premium)
    out["total"] = out.drop(columns="S").sum(axis=1)
    out.attrs["basis"] = EXPIRY_BASIS
    return out


def payoff_at_expiry(strategy: OptionStrategy, S, include_premium=True) -> np.ndarray:
    _need_single_expiry(strategy)
    S = np.asarray(S, dtype=float)
    total = np.zeros_like(S, dtype=float)
    for lg in strategy.legs:
        total = total + lg.units * intrinsic(lg, S) - _cost(lg, include_premium)
    return total


@dataclass(frozen=True)
class PayoffSummary:
    net_premium: float          # paid to open (positive = debit, negative = credit)
    max_profit: float           # inf when unbounded
    max_loss: float             # as a negative number; -inf when unbounded
    breakevens: tuple
    max_profit_at: tuple        # underlying prices (or intervals) where it is reached
    max_loss_at: tuple
    slope_above: float          # P&L per point of S beyond the highest strike
    basis: str = EXPIRY_BASIS


def summarize(strategy: OptionStrategy) -> PayoffSummary:
    """Exact net premium, max profit / loss and breakevens of the expiry payoff."""
    _need_single_expiry(strategy)
    strikes = sorted({lg.strike for lg in strategy.legs if lg.is_option})
    pts = np.array([0.0] + [k for k in strikes if k > 0], dtype=float)
    vals = payoff_at_expiry(strategy, pts)
    slope = sum(lg.units for lg in strategy.legs if (not lg.is_option) or lg.is_call)
    top = pts[-1]

    max_profit = np.inf if slope > 1e-12 else float(vals.max())
    max_loss = -np.inf if slope < -1e-12 else float(vals.min())
    profit_at = (float("inf"),) if np.isinf(max_profit) else tuple(float(p) for p in pts[np.isclose(vals, max_profit)])
    loss_at = (float("inf"),) if np.isinf(max_loss) else tuple(float(p) for p in pts[np.isclose(vals, max_loss)])

    bes = []
    for (x0, y0), (x1, y1) in zip(zip(pts, vals), zip(pts[1:], vals[1:])):
        if y0 == 0:
            bes.append(x0)
        if (y0 < 0 < y1) or (y0 > 0 > y1):
            bes.append(x0 + (x1 - x0) * (0 - y0) / (y1 - y0))
    if vals[-1] == 0:
        bes.append(top)
    if abs(slope) > 1e-12:                               # beyond the highest strike: y = v_top + slope (S - top)
        x = top - vals[-1] / slope
        if x > top:
            bes.append(x)
    bes = tuple(sorted({round(float(b), 10) for b in bes}))
    return PayoffSummary(strategy.net_premium(), float(max_profit), float(max_loss), bes, profit_at, loss_at,
                         float(slope))


def theoretical_pnl(strategy: OptionStrategy, S, T, sigma, r=0.0, include_premium=True) -> pd.DataFrame:
    """Black-76 P&L per leg and in total over underlying prices ``S``.

    ``T`` and ``sigma`` are either scalars or {expiry date: value} mappings
    (years to expiry and volatility of each expiry), so calendars and other
    multi-expiry strategies are valued consistently. ``T <= 0`` gives the
    intrinsic value. Futures legs are valued at ``S``."""
    S = np.atleast_1d(np.asarray(S, dtype=float))
    out = pd.DataFrame({"S": S})
    for name, lg in zip(strategy.leg_names(), strategy.legs):
        t = T.get(lg.expiry) if isinstance(T, dict) else T
        v = sigma.get(lg.expiry) if isinstance(sigma, dict) else sigma
        if t is None or v is None:
            raise ValueError(f"no T / sigma for expiry {lg.expiry}")
        if not lg.is_option:
            value = S
        elif t <= 0:
            value = intrinsic(lg, S)
        else:
            value = black76.price(S, lg.strike, t, v, r, "call" if lg.is_call else "put")
        out[name] = lg.units * value - _cost(lg, include_premium)
    out["total"] = out.drop(columns="S").sum(axis=1)
    out.attrs["basis"] = MODEL_BASIS
    return out


def plot_payoff(strategy: OptionStrategy, S, T=None, sigma=None, r=0.0, ax=None, title=None):
    """Profit / loss diagram: expiry payoff (and the Black-76 curve when ``T`` / ``sigma`` are given)."""
    import matplotlib.pyplot as plt

    S = np.asarray(S, dtype=float)
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4.5))
    if strategy.single_expiry:
        ax.plot(S, payoff_at_expiry(strategy, S), lw=2, label="at expiry (theoretical)")
        s = summarize(strategy)
        for b in s.breakevens:
            ax.axvline(b, ls=":", lw=1, color="grey")
    if T is not None and sigma is not None:
        ax.plot(S, theoretical_pnl(strategy, S, T, sigma, r)["total"], lw=1.5, ls="--",
                label="before expiry (Black-76, theoretical)")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel(f"{strategy.underlying} price")
    ax.set_ylabel("P&L")
    ax.set_title(title or f"{strategy.name} - theoretical P&L")
    ax.legend()
    return fig or ax.figure
