"""Chronological evaluation of microstructure signals.

Features are sampled on a regular exchange-time grid (default 1 s, last
event at or before each grid point) to limit the overlap of consecutive
observations. The sample is split chronologically: statistics are reported
separately for the earlier (train) and later (test) part, and nothing from
the test part is used to choose anything.

Reported per feature and horizon:
* Spearman rank IC between feature and forward mid change
* sign hit rate (excluding zero signals / zero moves)
* t-stat of the IC, using an effective sample size n * step / horizon
  when the horizon is longer than the sampling step (overlap correction)
"""

import numpy as np
import pandas as pd
from scipy import stats

from fdsb.tick.features import forward_mid_change


def sample_on_grid(feats: pd.DataFrame, step_s=1.0):
    ts = feats["ts_event"].to_numpy(np.int64)
    grid = np.arange(ts[0], ts[-1], int(step_s * 1e9))
    idx = np.searchsorted(ts, grid, side="right") - 1
    idx = np.unique(idx[idx >= 0])
    return feats.iloc[idx].reset_index(drop=True)


def predictive_power(feats, features=("imbalance_l1", "imbalance_depth", "microprice_edge",
                                      "ofi", "trade_flow_imb"),
                     horizons_s=(1, 5, 10, 30), step_s=1.0, train_frac=0.5):
    rows = []
    for h in horizons_s:
        fut = forward_mid_change(feats, h)
        f2 = feats.assign(_fut=fut)
        g = sample_on_grid(f2, step_s).dropna(subset=["_fut"])
        cut = int(len(g) * train_frac)
        for part, sub in (("train", g.iloc[:cut]), ("test", g.iloc[cut:])):
            for name in features:
                x, y = sub[name].to_numpy(), sub["_fut"].to_numpy()
                ok = np.isfinite(x) & np.isfinite(y)
                x, y = x[ok], y[ok]
                ic = stats.spearmanr(x, y).statistic if len(x) > 10 else np.nan
                n_eff = len(x) * min(1.0, step_s / h)
                t = ic * np.sqrt(max(n_eff - 2, 1)) / np.sqrt(max(1 - ic**2, 1e-12))
                nz = (x != 0) & (y != 0)
                hit = float((np.sign(x[nz]) == np.sign(y[nz])).mean()) if nz.any() else np.nan
                rows.append({"split": part, "horizon_s": h, "feature": name, "rank_ic": ic,
                             "t_stat": t, "hit_rate": hit, "n": len(x)})
    return pd.DataFrame(rows)
