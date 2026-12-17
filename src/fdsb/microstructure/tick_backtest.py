"""Tick-level backtest of an order-book-imbalance strategy.

Signal: EWMA of top-of-book imbalance (bid_size - ask_size)/(bid_size + ask_size).
Execution: aggressive (cross the spread) - buy at the ask / sell at the bid
of the quote that is live ``latency`` after the decision. Positions are
closed after ``hold_secs`` (again crossing the spread, with latency).
Fees are charged per contract per side.

This isolates the three things that decide whether a high-frequency
signal is tradable: predictive power, spread crossing, and latency.
"""

import numpy as np
import pandas as pd


def book_features(ticks, span=20):
    bid, ask = ticks["bid"], ticks["ask"]
    bs, as_ = ticks["bid_size"], ticks["ask_size"]
    mid = (bid + ask) / 2
    imbalance = (bs - as_) / (bs + as_)
    microprice = (bid * as_ + ask * bs) / (bs + as_)
    return pd.DataFrame({
        "mid": mid,
        "spread": ask - bid,
        "imbalance": imbalance,
        "imbalance_ewm": imbalance.ewm(span=span).mean(),
        "microprice_edge": microprice - mid,
        "trade_flow": ticks["trade_side"].ewm(span=span).mean(),
    })


def signal_predictiveness(ticks, feats, horizons_secs=(0.5, 1, 5, 10, 30, 60)):
    """Correlation of features with future mid change at several horizons."""
    ts = ticks["timestamp"].to_numpy()
    mid = feats["mid"].to_numpy()
    rows = {}
    for h in horizons_secs:
        j = np.searchsorted(ts, ts + np.timedelta64(int(h * 1e9), "ns"))
        j = np.minimum(j, len(ts) - 1)
        fut = mid[j] - mid
        rows[f"{h}s"] = {c: np.corrcoef(feats[c].to_numpy(), fut)[0, 1]
                         for c in ("imbalance", "imbalance_ewm", "microprice_edge", "trade_flow")}
    return pd.DataFrame(rows)


def run_imbalance_strategy(ticks, threshold=0.3, hold_secs=3.0, latency_ms=0.0,
                           fee_per_contract=0.35, tick_value=12.5, tick_size=0.25,
                           span=20, cooldown_secs=1.0):
    feats = book_features(ticks, span)
    sig = feats["imbalance_ewm"].to_numpy()
    ts = ticks["timestamp"].to_numpy().astype("datetime64[ns]").astype(np.int64)
    bid, ask = ticks["bid"].to_numpy(), ticks["ask"].to_numpy()
    lat = int(latency_ms * 1e6)
    hold = int(hold_secs * 1e9)
    cool = int(cooldown_secs * 1e9)
    n = len(ts)

    trades = []
    i = 0
    next_allowed = ts[0]
    while i < n:
        if ts[i] < next_allowed or abs(sig[i]) < threshold:
            i += 1
            continue
        side = 1 if sig[i] > 0 else -1
        e = min(np.searchsorted(ts, ts[i] + lat), n - 1)            # entry fill
        x_dec = min(np.searchsorted(ts, ts[e] + hold), n - 1)        # exit decision
        x = min(np.searchsorted(ts, ts[x_dec] + lat), n - 1)         # exit fill
        entry = ask[e] if side > 0 else bid[e]
        exit_ = bid[x] if side > 0 else ask[x]
        gross_ticks = side * (exit_ - entry) / tick_size
        trades.append((ts[i], side, entry, exit_, gross_ticks))
        next_allowed = ts[x] + cool
        i = x + 1

    if not trades:
        return pd.DataFrame(), {}
    tr = pd.DataFrame(trades, columns=["ts", "side", "entry", "exit", "gross_ticks"])
    tr["ts"] = pd.to_datetime(tr["ts"])
    tr["gross_pnl"] = tr["gross_ticks"] * tick_value
    tr["net_pnl"] = tr["gross_pnl"] - 2 * fee_per_contract
    stats = {
        "trades": len(tr),
        "hit_rate": (tr["net_pnl"] > 0).mean(),
        "avg_gross_ticks": tr["gross_ticks"].mean(),
        "gross_pnl": tr["gross_pnl"].sum(),
        "net_pnl": tr["net_pnl"].sum(),
        "net_per_trade": tr["net_pnl"].mean(),
        "t_stat": tr["net_pnl"].mean() / tr["net_pnl"].std() * np.sqrt(len(tr)),
    }
    return tr, stats


def latency_sweep(ticks, latencies_ms=(0, 1, 10, 50, 100, 250, 500, 1000), **kw):
    rows = {}
    for lat in latencies_ms:
        _, s = run_imbalance_strategy(ticks, latency_ms=lat, **kw)
        rows[lat] = s
    return pd.DataFrame(rows).T.rename_axis("latency_ms")
