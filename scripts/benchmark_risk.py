"""Benchmark the T6 simulation, volatility and risk modules (synthetic inputs only).

    python scripts/benchmark_risk.py            # full grid (a few minutes)
    python scripts/benchmark_risk.py --quick    # small cases only

Every case runs in a fresh Python process and reports wall time of the measured call
(setup excluded) and the process peak memory measured by the operating system, so the
numbers include the interpreter and imported libraries (~100-150 MB baseline).

Cases:
* GBM paths: 1k / 10k / 100k paths x 1 / 5 / 20 correlated assets x 10 or 252 steps,
  terminal values only (paths generated block by block and discarded) and, for the
  smaller cases, full paths kept in memory;
* stationary-bootstrap paths (joint rows, 5 assets, 252 steps);
* risk-neutral Monte Carlo pricing of an option (antithetic) and a 4-leg strategy;
* GARCH(1,1) maximum-likelihood fits on 1k / 3k / 10k observations and a causal
  rolling-forecast run (refit every 250 days);
* historical VaR / ES on 1M P&L values, Monte Carlo VaR with full revaluation of a
  4-leg option strategy, and a 21 x 11 stress grid.
"""

import argparse
import json
import subprocess
import sys
import time

from benchmark_execution import peak_memory_mb


def _corr(k):
    import numpy as np
    c = np.full((k, k), 0.3)
    np.fill_diagonal(c, 1.0)
    return tuple(map(tuple, c))


def _spec(n, k, steps, measure="P", antithetic=False):
    from fdsb.simulation.paths import PathSpec
    return PathSpec(tuple(f"A{i}" for i in range(k)), (100.0,) * k, (0.2,) * k, (0.05 if measure == "P" else 0.0,) * k,
                    steps / 252, steps, n, measure, _corr(k) if k > 1 else None, 1, antithetic, "benchmark")


def run_case(case: str, a: dict) -> dict:
    import numpy as np
    import pandas as pd

    from fdsb.options import strategy as st
    from fdsb.simulation import paths, pricing
    from fdsb.volatility.garch import fit_garch, simulate_garch

    def condor():
        return st.iron_condor("NIFTY", "2027-01-07", 25300, 25500, 26500, 26700, lot_size=65)

    fn = None
    if case == "gbm":
        spec = _spec(a["n"], a["k"], a["steps"])
        fn = lambda: paths.simulate_gbm(spec, keep_paths=a["keep"])          # noqa: E731
    elif case == "bootstrap":
        rng = np.random.default_rng(0)
        hist = pd.DataFrame(rng.standard_normal((3000, a["k"])) * 0.01)
        fn = lambda: paths.simulate_bootstrap(hist, a["steps"], a["n"], seed=1, block_len=10,   # noqa: E731
                                              source="benchmark", keep_paths=a["keep"])
    elif case == "mc_option":
        q = paths.risk_neutral_spec(("NIFTY",), (26000.0,), (0.14,), 0.065, 21 / 365, 1, a["n"], antithetic=True)
        fn = lambda: pricing.mc_option_value(paths.simulate_gbm(q), 26000, "call", 0.065)   # noqa: E731
    elif case == "mc_strategy":
        q = paths.risk_neutral_spec(("NIFTY",), (26000.0,), (0.14,), 0.065, 21 / 365, 1, a["n"], antithetic=True)
        s = condor()
        fn = lambda: pricing.mc_strategy_value(paths.simulate_gbm(q), s, 0.065)   # noqa: E731
    elif case == "garch_fit":
        x = simulate_garch(2e-6, 0.08, 0.9, a["n"], seed=3)
        fn = lambda: fit_garch(x)                                                 # noqa: E731
    elif case == "garch_rolling":
        from fdsb.volatility.evaluation import rolling_forecasts
        x = pd.Series(simulate_garch(2e-6, 0.08, 0.9, a["n"], seed=3))
        fn = lambda: rolling_forecasts(x, start=1000, refit_every=250)            # noqa: E731
    elif case == "hist_var":
        from fdsb.risk.var import historical_var
        pnl = np.random.default_rng(0).standard_t(4, a["n"])
        fn = lambda: historical_var(pnl, 0.99)                                    # noqa: E731
    elif case == "mc_var":
        from fdsb.risk.portfolio import PortfolioSnapshot
        from fdsb.risk.var import monte_carlo_var
        snap = PortfolioSnapshot.from_strategies([condor()], pd.Timestamp("2026-12-17"))
        spec = paths.PathSpec(("NIFTY",), (26000.0,), (0.14,), (0.0,), 1 / 252, 1, a["n"], "P", seed=1,
                              drift_source="benchmark")
        fn = lambda: monte_carlo_var(snap, paths.simulate_gbm(spec), {"NIFTY": 26000.0}, {"NIFTY": 0.14})  # noqa: E731
    elif case == "stress_grid":
        from fdsb.risk.portfolio import PortfolioSnapshot
        from fdsb.risk.stress import stress_matrix
        snap = PortfolioSnapshot.from_strategies([condor()], pd.Timestamp("2026-12-17"))
        fn = lambda: stress_matrix(snap, {"NIFTY": 26000.0}, {"NIFTY": 0.14}, ["NIFTY"],   # noqa: E731
                                   tuple(np.linspace(-0.1, 0.1, 21)), tuple(np.linspace(-0.05, 0.1, 11)), 1)
    t0 = time.perf_counter()
    fn()
    return {"seconds": time.perf_counter() - t0, "peak_mb": peak_memory_mb()}


def cases(quick: bool):
    out = []
    ns = (1_000, 10_000) if quick else (1_000, 10_000, 100_000)
    for n in ns:
        for k in (1, 5, 20):
            for steps in (10, 252):
                out.append(("gbm", {"n": n, "k": k, "steps": steps, "keep": False}))
                if n * k * steps <= 10_000 * 20 * 252:                     # <= 0.4 GB of float64 paths
                    out.append(("gbm", {"n": n, "k": k, "steps": steps, "keep": True}))
    out.append(("bootstrap", {"n": 10_000, "k": 5, "steps": 252, "keep": False}))
    out.append(("bootstrap", {"n": 10_000, "k": 5, "steps": 252, "keep": True}))
    for n in ((100_000,) if quick else (100_000, 1_000_000)):
        out.append(("mc_option", {"n": n}))
        out.append(("mc_strategy", {"n": n}))
        out.append(("mc_var", {"n": n}))
    for n in ((1_000, 3_000) if quick else (1_000, 3_000, 10_000)):
        out.append(("garch_fit", {"n": n}))
    if not quick:
        out.append(("garch_rolling", {"n": 3_000}))
    out.append(("hist_var", {"n": 1_000_000}))
    out.append(("stress_grid", {}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--case")
    ap.add_argument("--args")
    a = ap.parse_args()
    if a.case:
        print(json.dumps(run_case(a.case, json.loads(a.args))))
        return
    rows = []
    for case, args in cases(a.quick):
        proc = subprocess.run([sys.executable, __file__, "--case", case, "--args", json.dumps(args)],
                              capture_output=True, text=True, timeout=1800)
        if proc.returncode:
            raise SystemExit(proc.stderr[-2000:])
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        rows.append({"case": case, **args, **res})
        desc = " ".join(f"{k}={v}" for k, v in args.items())
        print(f"{case:14s} {desc:40s} {res['seconds']:8.3f} s  {res['peak_mb']:8.0f} MB", flush=True)
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
