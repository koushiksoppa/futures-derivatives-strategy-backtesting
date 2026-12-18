"""VaR backtests: Kupiec proportion of failures and Christoffersen independence.

An exception (hit) is a period whose loss exceeded the VaR forecast for it.

Kupiec POF (expected rate p = 1 - level, x hits in n periods):
    LR_pof = -2 ln[(1 - p)^(n - x) p^x] + 2 ln[(1 - x/n)^(n - x) (x/n)^x]   ~ chi2(1)

Christoffersen independence (n_ij = number of i -> j transitions of the hit sequence,
pi_ij = n_ij / (n_i0 + n_i1), pi = (n_01 + n_11) / total):
    LR_ind = -2 ln[(1 - pi)^(n00 + n10) pi^(n01 + n11)]
             + 2 ln[(1 - pi_01)^n00 pi_01^n01 (1 - pi_11)^n10 pi_11^n11]   ~ chi2(1)
    LR_cc  = LR_pof + LR_ind ~ chi2(2)   (conditional coverage)

Terms of the form 0 * ln 0 are taken as 0. Both tests assume the forecasts were made without
seeing the period they cover; they have low power on short samples (250 days and a 99 % VaR
give only ~2.5 expected exceptions).
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def _xlogy(x, y):
    return 0.0 if x == 0 else x * np.log(y)


def exceptions(losses, var_forecasts) -> np.ndarray:
    L, V = np.asarray(losses, dtype=float), np.asarray(var_forecasts, dtype=float)
    if L.shape != V.shape:
        raise ValueError("losses and VaR forecasts must align")
    return L > V


def kupiec_pof(x: int, n: int, level: float) -> dict:
    if not 0 <= x <= n or n < 1:
        raise ValueError("need 0 <= x <= n and n >= 1")
    p = 1 - level
    phat = x / n
    ll0 = _xlogy(n - x, 1 - p) + _xlogy(x, p)
    ll1 = _xlogy(n - x, 1 - phat) + _xlogy(x, phat)
    lr = -2 * (ll0 - ll1)
    return {"exceptions": x, "n": n, "expected": n * p, "lr": lr, "p_value": float(stats.chi2.sf(lr, 1))}


def christoffersen(hits) -> dict:
    h = np.asarray(hits, dtype=bool).astype(int)
    if h.size < 2:
        raise ValueError("need at least two periods")
    prev, cur = h[:-1], h[1:]
    n00, n01 = int(((prev == 0) & (cur == 0)).sum()), int(((prev == 0) & (cur == 1)).sum())
    n10, n11 = int(((prev == 1) & (cur == 0)).sum()), int(((prev == 1) & (cur == 1)).sum())
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    ll0 = _xlogy(n00 + n10, 1 - pi) + _xlogy(n01 + n11, pi)
    ll1 = _xlogy(n00, 1 - pi01) + _xlogy(n01, pi01) + _xlogy(n10, 1 - pi11) + _xlogy(n11, pi11)
    lr = -2 * (ll0 - ll1)
    return {"n00": n00, "n01": n01, "n10": n10, "n11": n11, "lr": lr, "p_value": float(stats.chi2.sf(lr, 1))}


def conditional_coverage(hits, level: float) -> dict:
    h = np.asarray(hits, dtype=bool)
    pof = kupiec_pof(int(h.sum()), int(h.size), level)
    ind = christoffersen(h)
    lr = pof["lr"] + ind["lr"]
    return {"pof": pof, "independence": ind, "lr_cc": lr, "p_value": float(stats.chi2.sf(lr, 2))}
