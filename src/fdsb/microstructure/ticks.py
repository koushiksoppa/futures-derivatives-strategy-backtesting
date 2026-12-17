"""Tick-by-tick data: loader for real data and a synthetic generator.

Real tick/quote files (CSV or parquet) are expected with columns::

    timestamp, bid, ask, bid_size, ask_size, [trade_price, trade_size, trade_side]

Because exchange tick data is licensed, the repository ships a synthetic
generator whose data-generating process is fully specified below, so every
result is reproducible and the *mechanics* (bars, features, latency,
fees) can be studied. Synthetic results say nothing about real alpha.

Data-generating process (one event = quote update or trade)
-----------------------------------------------------------
* Arrivals: inhomogeneous Poisson with a U-shaped intraday intensity.
* Latent order-flow pressure ``q``: AR(1), persistent over ~1/(1-phi) events.
* Efficient price: dp* = kappa * q * tick + sigma * tick * eps (+ rare jumps)
* Quotes: bid/ask straddle p* on the tick grid; spread 1-3 ticks (wider
  when volatility is high).
* Displayed depth: bid/ask sizes tilt with q (plus noise) -> observable
  order-book imbalance carries noisy information about future moves.
* Trades: buyer-initiated with probability 0.5 + 0.25*tanh(q), at the
  ask (buys) or bid (sells), geometric size.
"""

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = ["timestamp", "bid", "ask", "bid_size", "ask_size"]


def load_ticks(path) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"tick file missing columns: {sorted(missing)}")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values("timestamp").reset_index(drop=True)


def generate_ticks(n_days=3, events_per_sec=12.0, tick=0.25, start_price=5000.0,
                   phi=0.98, kappa=0.05, sigma=0.35, depth=40, trade_prob=0.4,
                   seed=42, session_hours=6.5, start_date="2026-03-02") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    price = start_price
    q = 0.0
    session_secs = session_hours * 3600

    for day in range(n_days):
        # U-shaped intensity: busier at the open and close
        lam_max = events_per_sec * 2.5
        n_cand = rng.poisson(lam_max * session_secs)
        t = np.sort(rng.uniform(0, session_secs, n_cand))
        x = t / session_secs
        intensity = events_per_sec * (0.6 + 1.9 * (2 * x - 1) ** 2)
        t = t[rng.uniform(0, lam_max, n_cand) < intensity]  # thinning
        n = len(t)

        eta = rng.normal(0, np.sqrt(1 - phi**2), n)
        qs = np.empty(n)
        for i in range(n):
            q = phi * q + eta[i]
            qs[i] = q

        eps = rng.standard_normal(n)
        jumps = (rng.uniform(size=n) < 2e-5) * rng.normal(0, 8, n)
        dp = (kappa * np.concatenate([[0], qs[:-1]]) + sigma * eps + jumps) * tick
        mid_star = price + np.cumsum(dp)
        price = mid_star[-1]

        local_vol = pd.Series(np.abs(eps)).rolling(500, min_periods=1).mean().to_numpy()
        half_spread_ticks = 1 + (rng.uniform(size=n) < 0.15 * local_vol).astype(int)
        bid = np.floor((mid_star - (half_spread_ticks - 0.5) * tick) / tick) * tick
        ask = bid + np.maximum(1, 2 * half_spread_ticks - 1) * tick

        tilt = 0.6 * np.tanh(qs) + rng.normal(0, 0.45, n)
        bid_size = np.maximum(1, rng.poisson(depth * np.exp(tilt)))
        ask_size = np.maximum(1, rng.poisson(depth * np.exp(-tilt)))

        is_trade = rng.uniform(size=n) < trade_prob
        buy = rng.uniform(size=n) < 0.5 + 0.25 * np.tanh(qs)
        side = np.where(buy, 1, -1)
        trade_price = np.where(is_trade, np.where(buy, ask, bid), np.nan)
        trade_size = np.where(is_trade, rng.geometric(0.35, n), 0)

        ts = pd.Timestamp(start_date) + pd.offsets.BDay(day) + pd.Timedelta(hours=9.5)
        frames.append(pd.DataFrame({
            "timestamp": ts + pd.to_timedelta(t, unit="s"),
            "bid": bid, "ask": ask, "bid_size": bid_size, "ask_size": ask_size,
            "trade_price": trade_price, "trade_size": trade_size,
            "trade_side": np.where(is_trade, side, 0),
            "latent_pressure": qs,
        }))

    return pd.concat(frames, ignore_index=True)
