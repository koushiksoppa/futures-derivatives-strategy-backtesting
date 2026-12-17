"""Tick replay sources for the paper trader.

``synthetic_kite_ticks`` produces ticks in exactly the shape of
``fdsb.brokers.kite.ticker.normalize_tick`` output (5-level depth,
cumulative volume, OI, IST session), built from the documented synthetic
generator. Every tick is labelled ``synthetic=True`` /
``source="synthetic:..."``: it exists to exercise the paper-trading path
without credentials, not to represent NIFTY market behaviour.

``ticks_from_frame`` replays recorded ticks (e.g. a captured Kite session
stored as Parquet) in timestamp order.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fdsb.microstructure.ticks import generate_ticks


def synthetic_kite_ticks(n_sessions=1, start_price=25_000.0, tick=0.05, events_per_sec=2.0, seed=11,
                         instrument="NIFTY-SYNTH-FUT", start_date="2026-03-02"):
    raw = generate_ticks(n_days=n_sessions, events_per_sec=events_per_sec, tick=tick, start_price=start_price,
                         session_hours=6.25, seed=seed, start_date=start_date, sigma=0.9, kappa=0.04)
    rng = np.random.default_rng(seed)
    # generator stamps sessions from 09:30 naive; re-anchor each session to 09:15 IST (03:45 UTC)
    ts = raw["timestamp"]
    day = ts.dt.normalize()
    anchored = (day + pd.Timedelta(hours=3, minutes=45) + (ts - day - pd.Timedelta(hours=9.5)))
    ts_ns = anchored.dt.tz_localize("UTC").dt.as_unit("ns").astype("int64").to_numpy()
    vol = np.cumsum(raw["trade_size"].to_numpy() * 15)
    oi0 = 12_000_000
    out = []
    last_trade = float(raw["bid"].iloc[0])
    for i, r in enumerate(raw.itertuples(index=False)):
        if r.trade_size > 0:
            last_trade = float(r.trade_price)
        t = {"ts_event": int(ts_ns[i]), "ts_recv": int(ts_ns[i]) + 2_000_000, "ts_event_is_local": False,
             "instrument_token": 0, "instrument": instrument, "last_price": last_trade,
             "last_qty": float(r.trade_size * 15), "volume": float(vol[i]),
             "oi": float(oi0 + int(rng.integers(-500, 500)) * 15), "mode": "full",
             "source": "synthetic:fdsb.trading.replay.synthetic_kite_ticks", "synthetic": True}
        for k in range(5):
            t[f"bid_px_{k:02d}"] = round(r.bid - k * tick, 2)
            t[f"ask_px_{k:02d}"] = round(r.ask + k * tick, 2)
            t[f"bid_sz_{k:02d}"] = float(r.bid_size * 15 if k == 0 else rng.integers(5, 60) * 15)
            t[f"ask_sz_{k:02d}"] = float(r.ask_size * 15 if k == 0 else rng.integers(5, 60) * 15)
            t[f"bid_ct_{k:02d}"] = float(rng.integers(1, 20))
            t[f"ask_ct_{k:02d}"] = float(rng.integers(1, 20))
        out.append(t)
    return out


def ticks_from_frame(df: pd.DataFrame):
    for rec in df.sort_values("ts_event", kind="stable").to_dict("records"):
        yield rec
