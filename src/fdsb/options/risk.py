"""Strategy Greeks, scenario P&L, exposure and an approximate margin estimate.

All values are **theoretical** (Black-76 on the futures / forward price of
each leg's expiry). Inputs are explicit: ``F``, ``sigma`` and ``T`` are
scalars or {expiry date: value} mappings, so no expiry time, volatility or
rate is assumed.

Greek units (position level, currency of the contract)
------------------------------------------------------
delta          value change per 1 point of the underlying
delta_units    equivalent underlying quantity (units, e.g. shares / index units)
gamma          change of ``delta`` per 1 point
theta_year     value change per year of time decay   (``theta_day`` = / 365)
vega           value change per 1.00 of volatility   (``vega_point`` = per vol point, / 100)
rho            value change per 1.00 of the rate     (``rho_pct`` = per 1 %, / 100)

Each leg's Black-76 Greeks are multiplied by its signed size
``side * lots * lot_size * multiplier``. At or after expiry (``T <= 0``) an
option's delta is its intrinsic slope (1 / 0 / -1; 0.5 exactly at the strike)
and the other Greeks are 0.

Margin
------
``approximate_margin`` is an **approximation**, not an exchange margin: the
worst theoretical loss over a scan of price and volatility moves (the idea
behind SPAN), plus an optional percentage of short-option notional. All scan
parameters are inputs. Exchange-specific margin rules (NSE SPAN parameter
files, exposure margins) are not implemented.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fdsb.options import black76
from fdsb.options.payoff import MODEL_BASIS
from fdsb.options.strategy import OptionLeg, OptionStrategy

GREEKS = ["delta", "delta_units", "gamma", "theta_year", "theta_day", "vega", "vega_point", "rho", "rho_pct"]


def _per_expiry(x, leg, name):
    v = x.get(leg.expiry) if isinstance(x, dict) else x
    if v is None:
        raise ValueError(f"no {name} for expiry {leg.expiry}")
    return float(v)


def leg_greeks(leg: OptionLeg, F: float, T: float, sigma: float, r: float = 0.0) -> dict:
    """Position Greeks of one leg (see module docstring for units)."""
    u = leg.units
    if not leg.is_option:
        g = {"delta": 1.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0, "rho": 0.0}
    elif T <= 0:
        if leg.is_call:
            d = 1.0 if F > leg.strike else 0.5 if F == leg.strike else 0.0
        else:
            d = -1.0 if F < leg.strike else -0.5 if F == leg.strike else 0.0
        g = {"delta": d, "gamma": 0.0, "theta": 0.0, "vega": 0.0, "rho": 0.0}
    else:
        if not sigma > 0:
            raise ValueError(f"{leg.key}: volatility must be positive before expiry")
        g = black76.greeks(F, leg.strike, T, sigma, r, "call" if leg.is_call else "put")
    return {"delta": u * g["delta"], "delta_units": leg.side * leg.lots * leg.lot_size * g["delta"],
            "gamma": u * g["gamma"], "theta_year": u * g["theta"], "theta_day": u * g["theta"] / 365.0,
            "vega": u * g["vega"], "vega_point": u * g["vega"] / 100.0, "rho": u * g["rho"],
            "rho_pct": u * g["rho"] / 100.0}


def strategy_greeks(strategy: OptionStrategy, F, T, sigma, r=0.0) -> pd.DataFrame:
    """Greeks per leg plus a ``TOTAL`` row (signed sizes and multipliers applied)."""
    rows = {}
    for name, lg in zip(strategy.leg_names(), strategy.legs):
        rows[name] = leg_greeks(lg, _per_expiry(F, lg, "F"), _per_expiry(T, lg, "T"),
                                              _per_expiry(sigma, lg, "sigma") if lg.is_option else 0.0, r)
    df = pd.DataFrame.from_dict(rows, orient="index")[GREEKS]
    df.loc["TOTAL"] = df.sum()
    df.attrs["basis"] = MODEL_BASIS
    return df


def _leg_value(leg: OptionLeg, F: np.ndarray, T: float, sigma: float, r: float) -> np.ndarray:
    """Per-unit theoretical value of a leg for an array of underlying prices."""
    if not leg.is_option:
        return F
    if T <= 0:
        return np.maximum(F - leg.strike, 0.0) if leg.is_call else np.maximum(leg.strike - F, 0.0)
    return black76.price(F, leg.strike, T, sigma, r, "call" if leg.is_call else "put")


def scenario_pnl(strategy: OptionStrategy, F, T, sigma, price_moves=(-0.1, -0.05, 0.0, 0.05, 0.1),
                 vol_moves=(-0.05, 0.0, 0.05), days_forward=0.0, r=0.0, relative_to="entry") -> pd.DataFrame:
    """Theoretical P&L grid: rows = price move (fraction), columns = volatility move (absolute).

    Every leg's underlying moves by the same fraction; each leg keeps its own
    expiry's F, T and sigma. ``relative_to="entry"`` measures against the
    entry premiums (needs them); ``"current"`` against the current
    theoretical value."""
    if relative_to not in ("entry", "current"):
        raise ValueError("relative_to must be 'entry' or 'current'")
    moves = np.asarray(price_moves, dtype=float)
    total = np.zeros((len(moves), len(vol_moves)))
    for lg in strategy.legs:
        f0, t0 = _per_expiry(F, lg, "F"), _per_expiry(T, lg, "T")
        s0 = _per_expiry(sigma, lg, "sigma") if lg.is_option else 0.0
        t1 = max(t0 - days_forward / 365.0, 0.0)
        if relative_to == "entry":
            if lg.premium is None:
                raise ValueError(f"premium missing for {lg.key}; use relative_to='current'")
            base = lg.premium
        else:
            base = float(_leg_value(lg, np.array([f0]), t0, s0, r)[0])
        for j, dv in enumerate(vol_moves):
            v = max(s0 + dv, 1e-6) if lg.is_option else 0.0
            total[:, j] += lg.units * (_leg_value(lg, f0 * (1 + moves), t1, v, r) - base)
    out = pd.DataFrame(total, index=pd.Index(moves, name="price_move"),
                       columns=pd.Index(list(vol_moves), name="vol_move"))
    out.attrs["basis"] = MODEL_BASIS
    return out


def exposure(strategy: OptionStrategy, F, T, sigma, r=0.0) -> dict:
    """Delta / gamma / vega exposure and notionals of the strategy (theoretical)."""
    g = strategy_greeks(strategy, F, T, sigma, r).loc["TOTAL"]
    gross, short_notional = 0.0, 0.0
    for lg in strategy.legs:
        n = lg.lots * lg.lot_size * lg.multiplier * _per_expiry(F, lg, "F")
        gross += n
        if lg.side < 0 and lg.is_option:
            short_notional += n
    f_ref = np.mean([_per_expiry(F, lg, "F") for lg in strategy.legs])
    return {"delta": float(g["delta"]), "delta_notional": float(g["delta"] * f_ref),
            "gamma": float(g["gamma"]), "vega_point": float(g["vega_point"]), "theta_day": float(g["theta_day"]),
            "gross_notional": gross, "short_option_notional": short_notional, "basis": MODEL_BASIS}


def approximate_margin(strategy: OptionStrategy, F, T, sigma, price_scan: float, vol_scan: float,
                       short_option_pct: float = 0.0, steps: int = 7, r: float = 0.0) -> dict:
    """APPROXIMATE margin: worst scan loss + ``short_option_pct`` x short-option notional.

    ``price_scan`` (e.g. 0.08 = +-8 %) and ``vol_scan`` (absolute, e.g. 0.04)
    must be supplied - they are not exchange parameters."""
    if not (price_scan > 0 and vol_scan >= 0 and steps >= 2):
        raise ValueError("price_scan must be positive, vol_scan non-negative, steps >= 2")
    grid = scenario_pnl(strategy, F, T, sigma, tuple(np.linspace(-price_scan, price_scan, steps)),
                        tuple(sorted({-vol_scan, 0.0, vol_scan})), relative_to="current", r=r)
    worst = float(grid.min().min())
    scan_risk = max(-worst, 0.0)
    extra = short_option_pct * exposure(strategy, F, T, sigma, r)["short_option_notional"]
    return {"margin": scan_risk + extra, "scan_risk": scan_risk, "short_option_charge": extra,
            "worst_scenario": tuple(grid.stack().idxmin()), "price_scan": price_scan, "vol_scan": vol_scan,
            "label": "APPROXIMATION - scenario scan, not exchange SPAN / exposure margin"}
