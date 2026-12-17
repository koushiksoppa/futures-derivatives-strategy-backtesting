"""Market-microstructure features computed from standard tick events.

All features at row i use only events 0..i (book columns are forward-filled
from the last QUOTE; rolling windows look backwards in exchange time).

Definitions
-----------
spread           ask_00 - bid_00
mid              (bid_00 + ask_00) / 2
microprice       (bid_00 * ask_sz_00 + ask_00 * bid_sz_00) / (bid_sz_00 + ask_sz_00)
imbalance_l1     (bid_sz_00 - ask_sz_00) / (bid_sz_00 + ask_sz_00)            in [-1, 1]
imbalance_depth  same, using the summed size of the top ``n_levels`` levels
ofi              order-flow imbalance of Cont, Kukanov & Stoikov (2014),
                 summed over a trailing time window:
                 e_t = 1{b_t >= b_{t-1}} qb_t - 1{b_t <= b_{t-1}} qb_{t-1}
                     - 1{a_t <= a_{t-1}} qa_t + 1{a_t >= a_{t-1}} qa_{t-1}
trade_flow_imb   (buy volume - sell volume) / total volume over the window
realized_vol     sqrt(sum of squared log mid changes) over the window
quoted_spread_bps, depth_top_n (liquidity), effective_spread_bps (per trade:
                 2 * aggressor * (trade_px - mid) / mid * 1e4)
"""

import numpy as np
import pandas as pd

from fdsb.tick.schema import QUOTE, TRADE, book_depth


def _time_window_sum(ts_ns, values, window_s):
    """Trailing sum over (t - window, t] for irregular timestamps (O(n))."""
    cs = np.concatenate([[0.0], np.cumsum(values)])
    start = np.searchsorted(ts_ns, ts_ns - int(window_s * 1e9), side="right")
    return cs[np.arange(1, len(ts_ns) + 1)] - cs[start]


def microstructure_features(events: pd.DataFrame, window_s=5.0, n_levels=5) -> pd.DataFrame:
    ev = events
    ts = ev["ts_event"].to_numpy(np.int64)
    is_q = ev["event_type"].eq(QUOTE).to_numpy()
    is_t = ev["event_type"].eq(TRADE).to_numpy()
    depth = min(book_depth(ev), n_levels)

    book = ev[[c for c in ev.columns if c[:7] in ("bid_px_", "bid_sz_", "ask_px_", "ask_sz_")]]
    book = book.where(pd.Series(is_q, index=ev.index), np.nan).ffill()

    bid, ask = book["bid_px_00"].to_numpy(), book["ask_px_00"].to_numpy()
    bsz, asz = book["bid_sz_00"].to_numpy(), book["ask_sz_00"].to_numpy()
    mid = 0.5 * (bid + ask)
    out = pd.DataFrame(index=ev.index)
    out["ts_event"] = ts
    out["mid"] = mid
    out["spread"] = ask - bid
    out["quoted_spread_bps"] = (ask - bid) / mid * 1e4
    out["microprice"] = (bid * asz + ask * bsz) / (bsz + asz)
    out["microprice_edge"] = out["microprice"] - mid
    out["imbalance_l1"] = (bsz - asz) / (bsz + asz)

    bd = sum(book[f"bid_sz_{k:02d}"].fillna(0).to_numpy() for k in range(depth))
    ad = sum(book[f"ask_sz_{k:02d}"].fillna(0).to_numpy() for k in range(depth))
    out["imbalance_depth"] = (bd - ad) / (bd + ad)
    out["depth_top_n"] = bd + ad

    # OFI on consecutive quotes
    qi = np.flatnonzero(is_q)
    e = np.zeros(len(ev))
    if len(qi) > 1:
        b0, b1 = bid[qi[:-1]], bid[qi[1:]]
        a0, a1 = ask[qi[:-1]], ask[qi[1:]]
        qb0, qb1 = bsz[qi[:-1]], bsz[qi[1:]]
        qa0, qa1 = asz[qi[:-1]], asz[qi[1:]]
        e[qi[1:]] = ((b1 >= b0) * qb1 - (b1 <= b0) * qb0
                     - (a1 <= a0) * qa1 + (a1 >= a0) * qa0)
    out["ofi"] = _time_window_sum(ts, e, window_s)

    tsz = np.where(is_t, ev["trade_sz"].fillna(0).to_numpy(), 0.0)
    signed = tsz * ev["aggressor"].fillna(0).to_numpy()
    tot = _time_window_sum(ts, tsz, window_s)
    out["trade_flow_imb"] = np.divide(_time_window_sum(ts, signed, window_s), tot,
                                      out=np.zeros(len(ev)), where=tot > 0)
    out["volume"] = tot

    dlog = np.zeros(len(ev))
    lm = np.log(mid)
    dlog[1:] = np.nan_to_num(np.diff(lm))
    out["realized_vol"] = np.sqrt(_time_window_sum(ts, dlog**2, window_s))

    tp = ev["trade_px"].to_numpy()
    with np.errstate(invalid="ignore"):
        eff = 2 * ev["aggressor"].fillna(0).to_numpy() * (tp - mid) / mid * 1e4
    out["effective_spread_bps"] = np.where(is_t, eff, np.nan)
    return out


class IncrementalImbalance:
    """Streaming EWMA of L1 / depth imbalance and microprice edge for strategies."""

    def __init__(self, halflife_events=20, n_levels=1):
        self.alpha = 1 - 0.5 ** (1 / halflife_events)
        self.n_levels = n_levels
        self.value = 0.0
        self.initialised = False

    def update(self, bid_sz, ask_sz):
        b = float(np.nansum(bid_sz[: self.n_levels]))
        a = float(np.nansum(ask_sz[: self.n_levels]))
        x = (b - a) / (b + a) if b + a > 0 else 0.0
        if not self.initialised:
            self.value, self.initialised = x, True
        else:
            self.value += self.alpha * (x - self.value)
        return self.value


def forward_mid_change(events_feats: pd.DataFrame, horizon_s):
    """Mid at the last event <= t + horizon minus mid at t (in price units)."""
    ts = events_feats["ts_event"].to_numpy(np.int64)
    mid = events_feats["mid"].to_numpy()
    j = np.searchsorted(ts, ts + int(horizon_s * 1e9), side="right") - 1
    fut = mid[j] - mid
    fut[ts + int(horizon_s * 1e9) > ts[-1]] = np.nan   # horizon runs past the data
    return fut
