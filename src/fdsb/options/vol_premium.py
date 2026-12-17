"""Volatility risk premium study: systematic short ATM straddles on S&P 500.

Implied volatility tends to exceed subsequently realised volatility, so
option sellers earn a premium - at the cost of severe crash exposure.

Setup (all assumptions are explicit parameters):

* Underlying: S&P 500 index level used as the futures price (carry ignored).
* Implied vol: VIX x ``atm_ratio``. VIX is a 30-day variance-swap rate that
  embeds the put skew, so ATM implied vol is typically ~85-95% of VIX.
* Every ``hold_days`` trading days sell 1-month ATM straddles sized so
  that short notional = ``notional_frac`` x equity; hold to expiry.
* Options are marked daily with Black-76 at the current VIX-implied vol,
  which gives a daily Greek P&L attribution.
* Optional daily delta hedge with E-mini futures ($50 multiplier).
* Costs: half bid/ask in vol points when selling, plus futures hedge
  slippage in index points.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fdsb.options import black76

MULTIPLIER = 50  # E-mini S&P 500 options / futures


@dataclass
class VolPremiumConfig:
    hold_days: int = 21
    notional_frac: float = 0.5
    atm_ratio: float = 0.9
    delta_hedge: bool = True
    option_half_spread_vol: float = 0.005   # 0.5 vol point
    hedge_slippage_pts: float = 0.25        # 1 tick on ES
    initial_capital: float = 10_000_000


def run_short_straddle(spx, vix, cfg: VolPremiumConfig = VolPremiumConfig()):
    df = pd.concat([spx.rename("S"), vix.rename("VIX")], axis=1).dropna()
    S = df["S"].to_numpy()
    iv = (df["VIX"].to_numpy() / 100) * cfg.atm_ratio
    dates = df.index
    n = len(df)

    equity = cfg.initial_capital
    qty = 0.0          # straddles held (negative = short)
    K = np.nan
    expiry = -1
    hedge = 0.0        # futures contracts
    prev_val = 0.0

    rows = []
    for t in range(n):
        attr = dict(delta=0.0, gamma=0.0, theta=0.0, vega=0.0, hedge=0.0, costs=0.0, residual=0.0)
        if t > 0:
            dS, dsig, dt = S[t] - S[t - 1], iv[t] - iv[t - 1], 1 / 252
            # hedge P&L on futures
            attr["hedge"] = hedge * dS * MULTIPLIER
            if qty != 0:
                T_prev = max((expiry - (t - 1)) / 252, 1e-6)
                g = black76.straddle(S[t - 1], K, T_prev, iv[t - 1])
                T_now = (expiry - t) / 252
                val_now = black76.straddle(S[t], K, T_now, iv[t])["price"] if T_now > 0 \
                    else abs(S[t] - K)
                total = qty * (val_now - prev_val) * MULTIPLIER
                attr["delta"] = qty * g["delta"] * dS * MULTIPLIER
                attr["gamma"] = qty * 0.5 * g["gamma"] * dS**2 * MULTIPLIER
                attr["theta"] = qty * g["theta"] * dt * MULTIPLIER
                attr["vega"] = qty * g["vega"] * dsig * MULTIPLIER
                attr["residual"] = total - (attr["delta"] + attr["gamma"] + attr["theta"] + attr["vega"])
                prev_val = val_now

        # expiry: options settle at intrinsic (already marked above)
        if qty != 0 and t >= expiry:
            qty, prev_val = 0.0, 0.0

        # open a new cycle
        if qty == 0 and t + cfg.hold_days < n:
            K = S[t]
            expiry = t + cfg.hold_days
            T = cfg.hold_days / 252
            qty = -cfg.notional_frac * equity / (S[t] * MULTIPLIER)
            prev_val = black76.straddle(S[t], K, T, iv[t])["price"]
            vega_now = black76.straddle(S[t], K, T, iv[t])["vega"]
            attr["costs"] -= abs(qty) * vega_now * cfg.option_half_spread_vol * MULTIPLIER

        # delta hedge at today's close
        new_hedge = 0.0
        if cfg.delta_hedge and qty != 0:
            T_now = max((expiry - t) / 252, 1e-6)
            new_hedge = -qty * black76.straddle(S[t], K, T_now, iv[t])["delta"]
        attr["costs"] -= abs(new_hedge - hedge) * cfg.hedge_slippage_pts * MULTIPLIER
        hedge = new_hedge

        pnl = sum(attr.values())
        equity += pnl
        rows.append({"date": dates[t], "equity": equity, "pnl": pnl, "short_straddles": -qty,
                     "implied_vol": iv[t], **attr})

    out = pd.DataFrame(rows).set_index("date")
    out["returns"] = out["equity"].pct_change().fillna(0.0)
    return out


def implied_vs_realised(spx, vix, horizon=21, atm_ratio=0.9):
    """Ex-ante implied vol vs. realised vol over the next ``horizon`` days."""
    rets = np.log(spx).diff()
    realised = rets.rolling(horizon).std().shift(-horizon) * np.sqrt(252)
    out = pd.DataFrame({"implied": vix / 100 * atm_ratio, "realised": realised}).dropna()
    out["premium"] = out["implied"] - out["realised"]
    return out
