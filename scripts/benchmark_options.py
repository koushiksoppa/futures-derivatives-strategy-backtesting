"""Benchmark the multi-leg options toolkit (synthetic inputs only).

    python scripts/benchmark_options.py

Times (median of repeated runs, this machine):
* payoff summary (max profit / loss, breakevens) for every strategy builder;
* combined Greeks, a 7 x 3 scenario grid and the approximate margin of an
  iron condor;
* a backtest that opens N iron condors (4 legs each) on a synthetic NIFTY
  option chain through the multi-instrument engine.
"""

import statistics
import time

import numpy as np
import pandas as pd

from fdsb.events import ContractId, Provenance, annotate
from fdsb.execution import InstrumentSpec, MultiExecutionConfig, MultiInstrumentBacktester
from fdsb.india.calendar import NSECalendar
from fdsb.options import strategy as st
from fdsb.options.execution import MultiLegExecutor, ScheduledStrategyRunner
from fdsb.options.payoff import summarize
from fdsb.options.risk import approximate_margin, scenario_pnl, strategy_greeks

EXP = "2026-12-29"


def timed(fn, repeat=20):
    out = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return statistics.median(out)


def analytics():
    rows = []
    args = {"long_call": (26000,), "short_call": (26000,), "long_put": (26000,), "short_put": (26000,),
            "bull_call_spread": (26000, 26100), "bear_put_spread": (25900, 26000),
            "bull_put_spread": (25900, 26000), "bear_call_spread": (26000, 26100),
            "long_straddle": (26000,), "short_straddle": (26000,), "long_strangle": (25900, 26100),
            "short_strangle": (25900, 26100), "iron_condor": (25800, 25900, 26100, 26200),
            "butterfly": (25900, 26000, 26100)}
    for name, a in args.items():
        s = st.BUILDERS[name]("NIFTY", EXP, *a, lot_size=65)
        s = s.with_premiums({lg.key: 50.0 for lg in s.legs})
        rows.append({"task": f"summarize {name}", "ms": timed(lambda: summarize(s), 200) * 1e3})
    ic = st.iron_condor("NIFTY", EXP, 25800, 25900, 26100, 26200, lot_size=65)
    ic = ic.with_premiums({lg.key: 40.0 for lg in ic.legs})
    rows.append({"task": "strategy_greeks (4 legs)", "ms": timed(lambda: strategy_greeks(ic, 26000, 10 / 365, 0.15)) * 1e3})
    rows.append({"task": "scenario_pnl 7 x 3 (4 legs)",
                 "ms": timed(lambda: scenario_pnl(ic, 26000, 10 / 365, 0.15,
                                                  tuple(np.linspace(-0.1, 0.1, 7)), (-0.03, 0, 0.03))) * 1e3})
    rows.append({"task": "approximate_margin (4 legs)",
                 "ms": timed(lambda: approximate_margin(ic, 26000, 10 / 365, 0.15, 0.08, 0.04)) * 1e3})
    return pd.DataFrame(rows)


def backtest(n_condors, n_quotes=200):
    t0 = pd.Timestamp("2026-12-28 09:20", tz="Asia/Kolkata").value
    strikes = [25000 + 50 * i for i in range(4 * n_condors + 4)]
    prov = Provenance("fdsb", "benchmark", "synthetic", "l1_tick", "scripts/benchmark_options.py",
                      timestamp_source="generated")
    rows, contracts = [], {}
    rng = np.random.default_rng(0)
    for i, k in enumerate(strikes):
        for t in ("CE", "PE"):
            c = ContractId.option("NSE", "NFO", "NIFTY", EXP, k, t)
            contracts[c.key] = c
            mid = 100 + rng.normal(0, 5)
            for j in range(n_quotes):
                m = round((mid + rng.normal(0, 1)) / 0.05) * 0.05
                rows.append({"ts_event": t0 + j * 10_000_000 + i * 10 + (t == "PE"), "ts_recv": 0, "sequence": j,
                             "instrument": c.key, "event_type": "QUOTE", "bid_px_00": round(m - 0.5, 2),
                             "bid_sz_00": 50.0, "ask_px_00": round(m + 0.5, 2), "ask_sz_00": 50.0,
                             "trade_px": np.nan, "trade_sz": np.nan, "aggressor": 0})
    ev = pd.DataFrame(rows).sort_values("ts_event", kind="stable").reset_index(drop=True)
    ev["ts_recv"] = ev["ts_event"]
    ev = annotate(ev, prov, contracts)
    specs = [InstrumentSpec(k, 0.05, 65, 1.0, "INR", fee_per_lot=20.0) for k in contracts]
    schedule = [(t0, "open", st.iron_condor("NIFTY", EXP, *strikes[4 * i + 1:4 * i + 5], lot_size=65))
                for i in range(n_condors)]
    ex = MultiLegExecutor(specs, "simultaneous")
    t = time.perf_counter()
    res = MultiInstrumentBacktester(ev, ScheduledStrategyRunner(ex, schedule), specs,
                                    MultiExecutionConfig(calendars={"NSE": NSECalendar(holidays=[])},
                                                         quality="off")).run()
    ex.finalize()
    dt = time.perf_counter() - t
    return {"condors": n_condors, "contracts": len(contracts), "events": len(ev), "seconds": round(dt, 2),
            "events_per_s": int(len(ev) / dt), "complete": sum(o.is_complete for o in ex.orders),
            "fills": len(res.fills)}


def main():
    print(analytics().to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(pd.DataFrame([backtest(n) for n in (1, 5, 20)]).to_string(index=False))


if __name__ == "__main__":
    main()
