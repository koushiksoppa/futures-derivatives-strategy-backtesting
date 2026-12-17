"""Black-76 pricing for options on futures, Greeks and implied volatility."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


def _pdf(x):
    return _INV_SQRT_2PI * np.exp(-0.5 * x * x)


def _d1_d2(F, K, T, sigma):
    sqrt_t = np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * sqrt_t)
    return d1, d1 - sigma * sqrt_t


def price(F, K, T, sigma, r=0.0, kind="call"):
    """Discounted Black-76 price. ``kind`` is 'call' or 'put'."""
    if T <= 0:
        intrinsic = np.maximum(F - K, 0) if kind == "call" else np.maximum(K - F, 0)
        return intrinsic
    d1, d2 = _d1_d2(F, K, T, sigma)
    df = np.exp(-r * T)
    if kind == "call":
        return df * (F * ndtr(d1) - K * ndtr(d2))
    return df * (K * ndtr(-d2) - F * ndtr(-d1))


def greeks(F, K, T, sigma, r=0.0, kind="call"):
    """Delta, gamma, vega (per 1.00 vol), theta (per year) and rho."""
    d1, d2 = _d1_d2(F, K, T, sigma)
    df = np.exp(-r * T)
    pdf = _pdf(d1)
    sqrt_t = np.sqrt(T)
    gamma = df * pdf / (F * sigma * sqrt_t)
    vega = df * F * pdf * sqrt_t
    p = price(F, K, T, sigma, r, kind)
    if kind == "call":
        delta = df * ndtr(d1)
    else:
        delta = -df * ndtr(-d1)
    theta = -df * F * pdf * sigma / (2 * sqrt_t) + r * p
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": -T * p}


def implied_vol(target_price, F, K, T, r=0.0, kind="call", lo=1e-4, hi=5.0):
    """Invert Black-76 with Brent's method. Returns NaN if no solution."""
    intrinsic = price(F, K, 0, 0, r, kind) * np.exp(-r * T)
    if target_price < intrinsic - 1e-12:
        return np.nan
    f = lambda s: price(F, K, T, s, r, kind) - target_price  # noqa: E731
    try:
        return brentq(f, lo, hi, xtol=1e-10)
    except ValueError:
        return np.nan


def straddle(F, K, T, sigma, r=0.0):
    """Price and Greeks of a long call + long put."""
    c, p = greeks(F, K, T, sigma, r, "call"), greeks(F, K, T, sigma, r, "put")
    out = {k: c[k] + p[k] for k in c}
    out["price"] = price(F, K, T, sigma, r, "call") + price(F, K, T, sigma, r, "put")
    return out
