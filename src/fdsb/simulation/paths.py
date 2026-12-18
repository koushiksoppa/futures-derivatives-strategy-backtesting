"""Price-path simulation: correlated GBM and historical (block) bootstrap.

Complements the trade-sequence Monte Carlo of ``monte_carlo.py`` (which resamples a
backtest's trades) with simulated *prices*.

Probability measures are never mixed
------------------------------------
Every ``PathSet`` carries ``measure``:

``"P"`` real-world  - drift estimated from data (``calibration.py``) and labelled with its
                       source; used for risk (VaR, stress, drawdowns, scenario analysis).
``"Q"`` risk-neutral - drift fixed by no-arbitrage: 0 for futures / forwards, ``r - q`` for
                       a spot asset with carry ``q``; used only for option valuation.

Risk functions refuse Q paths and pricing functions refuse P paths (``MeasureError``).
The historical bootstrap is always P.

GBM (exact discretisation, no time-step bias)
---------------------------------------------
    S(t+dt) = S(t) * exp((mu - sigma^2 / 2) dt + sigma sqrt(dt) Z),   Z ~ N(0, R)

with R the correlation matrix (Cholesky factor; a singular but positive semi-definite R uses
its eigen square root). A matrix that is not symmetric, has a diagonal other than 1 or has a
negative eigenvalue below -1e-10 is rejected with the smallest eigenvalue - it is never
"repaired" silently.

Reproducibility and memory
--------------------------
Paths are generated in fixed blocks of ``BLOCK`` paths; block ``b`` draws from
``np.random.default_rng(SeedSequence(seed, spawn_key=(b,)))``. Results therefore depend only
on (spec, seed) - not on how blocks are grouped into chunks. Only terminal prices are kept
by default; full paths are stored only with ``keep_paths=True`` and only below
``max_path_bytes``. Path-dependent statistics are computed block by block through
``reducers`` (functions of a block of full paths returning one value per path), so they
never require storing every path.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fdsb.simulation.bootstrap import (
    default_block_length, iid_indices, moving_block_indices, stationary_indices_vectorized,
)

MEASURES = ("P", "Q")
BLOCK = 1_000


class MeasureError(ValueError):
    """A path set was used under the wrong probability measure."""


def require_measure(pathset: "PathSet", measure: str, purpose: str):
    if pathset.measure != measure:
        raise MeasureError(f"{purpose} needs {measure}-measure paths; got {pathset.measure!r} "
                           f"({'risk-neutral' if pathset.measure == 'Q' else 'real-world'}) paths")


def _finite_vector(name, values) -> np.ndarray:
    try:
        v = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be numeric") from None
    if not np.all(np.isfinite(v)):
        raise ValueError(f"{name} must be finite (no NaN or +/-inf)")
    return v


def _positive_int(name, value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def correlation_root(corr) -> np.ndarray:
    """Matrix A with A A' = corr (Cholesky, or eigen square root for singular PSD matrices)."""
    R = np.atleast_2d(_finite_vector("correlation matrix", corr))
    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        raise ValueError("correlation matrix must be square")
    if not np.allclose(R, R.T, atol=1e-12):
        raise ValueError("correlation matrix must be symmetric")
    if not np.allclose(np.diag(R), 1.0, atol=1e-12):
        raise ValueError("correlation matrix must have ones on the diagonal")
    if np.any(np.abs(R) > 1.0 + 1e-12):
        raise ValueError("correlation entries must lie in [-1, 1]")
    eig, vec = np.linalg.eigh(R)
    if eig.min() < -1e-10:
        raise ValueError(f"correlation matrix is not positive semi-definite (smallest eigenvalue {eig.min():.3g})")
    try:
        return np.linalg.cholesky(R)
    except np.linalg.LinAlgError:
        return vec * np.sqrt(np.clip(eig, 0.0, None))


@dataclass(frozen=True)
class PathSpec:
    names: tuple
    s0: tuple
    vol: tuple                      # annualised volatilities
    drift: tuple                    # annualised drift mu (P: estimated; Q: 0 for futures, r - q for spot)
    horizon_years: float
    steps: int
    n_paths: int
    measure: str
    corr: tuple | None = None       # nested tuples; None = independent
    seed: int = 0
    antithetic: bool = False
    drift_source: str = ""          # where the drift came from (calibration window / no-arbitrage rule)

    def __post_init__(self):
        n = len(self.names)
        if self.measure not in MEASURES:
            raise ValueError(f"measure must be one of {MEASURES}")
        if not (len(self.s0) == len(self.vol) == len(self.drift) == n) or n == 0:
            raise ValueError("names, s0, vol and drift must have the same positive length")
        s0, vol = _finite_vector("s0", self.s0), _finite_vector("vol", self.vol)
        _finite_vector("drift", self.drift)
        if np.any(s0 <= 0) or np.any(vol < 0):
            raise ValueError("s0 must be positive and vol non-negative")
        if _finite_vector("horizon_years", self.horizon_years).ndim != 0 or not self.horizon_years > 0:
            raise ValueError("horizon_years must be a positive number")
        _positive_int("steps", self.steps)
        _positive_int("n_paths", self.n_paths)
        if self.corr is not None and np.shape(self.corr) != (n, n):
            raise ValueError(f"corr must be a {n} x {n} matrix")
        if self.antithetic and self.n_paths % 2:
            raise ValueError("antithetic sampling needs an even number of paths")
        if not self.drift_source:
            raise ValueError("drift_source is required (calibration source or no-arbitrage rule)")
        correlation_root(np.eye(n) if self.corr is None else self.corr)

    @property
    def corr_matrix(self) -> np.ndarray:
        return np.eye(len(self.names)) if self.corr is None else np.asarray(self.corr, dtype=float)


def risk_neutral_spec(names, s0, vol, r, horizon_years, steps, n_paths, underlying="futures", carry=None,
                      corr=None, seed=0, antithetic=False) -> PathSpec:
    """Q-measure spec: drift 0 for futures / forwards, r - q for spot assets (q = carry)."""
    n = len(names)
    if underlying == "futures":
        drift, rule = (0.0,) * n, "risk-neutral: futures drift 0 (martingale under Q)"
    elif underlying == "spot":
        q = (0.0,) * n if carry is None else tuple(carry)
        drift, rule = tuple(r - qi for qi in q), f"risk-neutral: spot drift r - q (r={r})"
    else:
        raise ValueError("underlying must be 'futures' or 'spot'")
    return PathSpec(tuple(names), tuple(s0), tuple(vol), drift, horizon_years, steps, n_paths, "Q",
                    None if corr is None else tuple(map(tuple, np.asarray(corr, dtype=float))), seed, antithetic, rule)


@dataclass
class PathSet:
    names: tuple
    measure: str
    method: str
    s0: np.ndarray
    terminal: np.ndarray            # (n_paths, n_assets)
    horizon_years: float
    steps: int
    paths: np.ndarray | None = None  # (n_paths, steps + 1, n_assets) only with keep_paths
    reduced: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)

    @property
    def n_paths(self) -> int:
        return self.terminal.shape[0]

    def terminal_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.terminal, columns=list(self.names))

    def log_returns(self) -> np.ndarray:
        return np.log(self.terminal / self.s0)


def antithetic_pair_means(values) -> np.ndarray:
    """Average each antithetic pair (path j and j + m/2 inside every block of m paths)."""
    v = np.asarray(values, dtype=float)
    out = []
    for start in range(0, len(v), BLOCK):
        blk = v[start:start + BLOCK]
        h = len(blk) // 2
        out.append((blk[:h] + blk[h:2 * h]) / 2)
    return np.concatenate(out)


def _block_rng(seed, b):
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(b,)))


def _check_size(n_paths, steps, n_assets, keep_paths, max_path_bytes):
    need = n_paths * (steps + 1) * n_assets * 8
    if keep_paths and need > max_path_bytes:
        raise MemoryError(f"keeping full paths needs {need / 2**30:.2f} GiB > limit {max_path_bytes / 2**30:.2f} GiB; "
                          "use reducers or terminal values")


def simulate_gbm(spec: PathSpec, keep_paths=False, reducers: dict | None = None,
                 max_path_bytes: int = 1_500_000_000) -> PathSet:
    n, k = spec.n_paths, len(spec.names)
    _check_size(n, spec.steps, k, keep_paths, max_path_bytes)
    s0 = np.asarray(spec.s0, dtype=float)
    vol = np.asarray(spec.vol, dtype=float)
    mu = np.asarray(spec.drift, dtype=float)
    dt = spec.horizon_years / spec.steps
    A = correlation_root(spec.corr_matrix)
    step_mean = (mu - 0.5 * vol ** 2) * dt
    step_scale = vol * np.sqrt(dt)
    terminal = np.empty((n, k))
    paths = np.empty((n, spec.steps + 1, k)) if keep_paths else None
    reduced = {name: np.empty(n) for name in (reducers or {})}
    need_paths = keep_paths or bool(reducers)
    for b, start in enumerate(range(0, n, BLOCK)):
        m = min(BLOCK, n - start)
        rng = _block_rng(spec.seed, b)
        if spec.antithetic:
            half = rng.standard_normal((m // 2 + m % 2, spec.steps, k))
            z = np.concatenate([half, -half], axis=0)[:m]
        else:
            z = rng.standard_normal((m, spec.steps, k))
        z = z @ A.T
        incr = step_mean + step_scale * z                    # (m, steps, k) log increments
        if need_paths:
            logp = np.concatenate([np.zeros((m, 1, k)), np.cumsum(incr, axis=1)], axis=1)
            block = s0 * np.exp(logp)
            terminal[start:start + m] = block[:, -1, :]
            if keep_paths:
                paths[start:start + m] = block
            for name, fn in (reducers or {}).items():
                reduced[name][start:start + m] = fn(block)
        else:
            terminal[start:start + m] = s0 * np.exp(incr.sum(axis=1))
    prov = {"method": "gbm", "measure": spec.measure, "seed": spec.seed, "block": BLOCK,
            "antithetic": spec.antithetic, "drift_source": spec.drift_source, "numpy": np.__version__,
            "drift": dict(zip(spec.names, mu.tolist())), "vol": dict(zip(spec.names, vol.tolist())),
            "corr": spec.corr_matrix.tolist()}
    return PathSet(tuple(spec.names), spec.measure, "gbm", s0, terminal, spec.horizon_years, spec.steps, paths,
                   reduced, prov)


def simulate_bootstrap(returns: pd.DataFrame, horizon_steps: int, n_paths: int, s0=None, seed: int = 0,
                       block: str = "stationary", block_len: int | None = None, returns_kind: str = "log",
                       periods_per_year: float = 252.0, keep_paths=False, reducers: dict | None = None,
                       source: str = "", max_path_bytes: int = 1_500_000_000) -> PathSet:
    """Real-world (P) paths by resampling whole rows of historical joint returns.

    Rows are kept together (contemporaneous correlation preserved); ``block`` = "stationary"
    or "moving" keeps serial dependence (``fdsb.simulation.bootstrap`` index generators),
    "iid" does not. Only dates where every asset has a return are used; the number dropped
    is recorded in the provenance."""
    if block not in ("stationary", "moving", "iid"):
        raise ValueError("block must be 'stationary', 'moving' or 'iid'")
    if returns_kind not in ("log", "simple"):
        raise ValueError("returns_kind must be 'log' or 'simple'")
    if not source:
        raise ValueError("source is required (where the historical returns come from)")
    _positive_int("horizon_steps", horizon_steps)
    _positive_int("n_paths", n_paths)
    if np.isinf(returns.to_numpy(dtype=float)).any():
        raise ValueError("returns must not contain +/-inf (NaN rows are dropped and counted)")
    full = returns.dropna(how="any")
    dropped = len(returns) - len(full)
    R = full.to_numpy(dtype=float)
    if returns_kind == "simple":
        if (R <= -1).any():
            raise ValueError("simple returns <= -100% cannot be converted to log returns")
        R = np.log1p(R)
    n_obs, k = R.shape
    if n_obs < 2:
        raise ValueError("need at least two complete return observations")
    L = block_len or default_block_length(n_obs)
    s0 = np.ones(k) if s0 is None else _finite_vector("s0", s0)
    if s0.shape != (k,) or np.any(s0 <= 0):
        raise ValueError("s0 must hold one positive price per asset")
    _check_size(n_paths, horizon_steps, k, keep_paths, max_path_bytes)
    terminal = np.empty((n_paths, k))
    paths = np.empty((n_paths, horizon_steps + 1, k)) if keep_paths else None
    reduced = {name: np.empty(n_paths) for name in (reducers or {})}

    def indices(rng):
        out = []
        while sum(len(x) for x in out) < horizon_steps:
            if block == "iid":
                out.append(iid_indices(n_obs, rng))
            elif block == "moving":
                out.append(moving_block_indices(n_obs, min(L, n_obs), rng))
            else:
                out.append(stationary_indices_vectorized(n_obs, L, rng))
        return np.concatenate(out)[:horizon_steps]

    for b, start in enumerate(range(0, n_paths, BLOCK)):
        m = min(BLOCK, n_paths - start)
        rng = _block_rng(seed, b)
        idx = np.stack([indices(rng) for _ in range(m)])
        incr = R[idx]                                        # (m, h, k)
        if keep_paths or reducers:
            logp = np.concatenate([np.zeros((m, 1, k)), np.cumsum(incr, axis=1)], axis=1)
            blk = s0 * np.exp(logp)
            terminal[start:start + m] = blk[:, -1, :]
            if keep_paths:
                paths[start:start + m] = blk
            for name, fn in (reducers or {}).items():
                reduced[name][start:start + m] = fn(blk)
        else:
            terminal[start:start + m] = s0 * np.exp(incr.sum(axis=1))
    prov = {"method": f"bootstrap ({block}, block length {L if block != 'iid' else 1})", "measure": "P",
            "seed": seed, "block": BLOCK, "source": source, "observations": n_obs, "dropped_incomplete_rows": dropped,
            "window": (str(full.index[0]), str(full.index[-1])) if len(full) else None, "numpy": np.__version__}
    return PathSet(tuple(full.columns), "P", "bootstrap", s0, terminal, horizon_steps / periods_per_year,
                   horizon_steps, paths, reduced, prov)
