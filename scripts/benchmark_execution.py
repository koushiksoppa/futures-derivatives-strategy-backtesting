"""Benchmark the tick and multi-instrument execution engines (synthetic data only).

    python scripts/benchmark_execution.py            # full run (several minutes)
    python scripts/benchmark_execution.py --quick

Every case runs in a fresh Python process and reports:
* run time of the backtest itself and events per second (data generation excluded);
* peak process memory as measured by the operating system (Windows peak
  working set / POSIX max RSS) - it includes the input frame, whose own
  size is reported separately.

Cases: TickBacktester vs MultiInstrumentBacktester on one contract (same
events), and the multi-instrument engine with 5, 20 and 50 contracts (the
same synthetic session copied per contract with a 1 ns offset), from a
merged frame and streamed through ``fdsb.events.replay``. Each contract runs
the order-book imbalance taker, so matching is exercised.
"""

import argparse
import json
import subprocess
import sys
import time

SESSION_HOURS = {"full": 0.5, "quick": 0.1}


def peak_memory_mb() -> float:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        kernel32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return pmc.PeakWorkingSetSize / 2**20
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10


def run_case(engine: str, n: int, hours: float) -> dict:
    import pandas as pd

    from fdsb.contracts import get_contract
    from fdsb.events import ContractId, Provenance, annotate
    from fdsb.events.replay import frame_source
    from fdsb.execution import (
        InstrumentSpec, MultiExecutionConfig, MultiInstrumentBacktester, MultiStrategy, SingleInstrumentStrategy,
    )
    from fdsb.microstructure.ticks import generate_ticks
    from fdsb.tick import TickBacktester, synthetic_events, validate_events
    from fdsb.tick.strategies import ImbalanceStrategy

    class PerContract(MultiStrategy):
        def __init__(self, keys):
            self.subs = {k: SingleInstrumentStrategy(ImbalanceStrategy(mode="taker"), k) for k in keys}

        def on_start(self, ctx):
            for s in self.subs.values():
                s.on_start(ctx)

        def on_event(self, ctx, instrument):
            self.subs[instrument].on_event(ctx, instrument)

        def on_fill(self, ctx, fill):
            self.subs[fill.instrument].on_fill(ctx, fill)

    base = validate_events(synthetic_events(generate_ticks(n_days=1, session_hours=hours, seed=1), seed=1),
                           gap_threshold_s=60)[0].reset_index(drop=True)
    prov = Provenance("fdsb", "benchmark", "synthetic", "l1_tick", "scripts/benchmark_execution.py",
                      timestamp_source="generated")
    cs = [ContractId.future("CME", "GLBX", f"X{i:02d}", "2026-03-20") for i in range(n)]
    es = get_contract("ES=F")
    cfg = MultiExecutionConfig(quality="off", unknown_aggressor="both_sides")
    if engine == "tick":
        events = base
        t0 = time.perf_counter()
        res = TickBacktester(base, ImbalanceStrategy(mode="taker"), "ES=F").run()
    else:
        events = pd.concat([annotate(base.assign(ts_event=base["ts_event"] + i, ts_recv=base["ts_recv"] + i), prov, c)
                            for i, c in enumerate(cs)], ignore_index=True)
        events = events.sort_values("ts_event", kind="stable").reset_index(drop=True)
        specs = [InstrumentSpec.from_contract_spec(c.key, es) for c in cs]
        strat = PerContract([c.key for c in cs])
        if engine == "multi":
            t0 = time.perf_counter()
            res = MultiInstrumentBacktester(events, strat, specs, cfg).run()
        else:                                            # streamed: one replay source per contract
            srcs = {k: frame_source(g, 50_000) for k, g in events.groupby("contract_key", sort=True)}
            t0 = time.perf_counter()
            res = MultiInstrumentBacktester(srcs, strat, specs, cfg).run()
    dt = time.perf_counter() - t0
    return {"engine": {"tick": "TickBacktester", "multi": "Multi (frame)", "stream": "Multi (streamed replay)"}[engine],
            "contracts": n, "events": len(events), "seconds": round(dt, 2), "events_per_s": int(len(events) / dt),
            "fills": len(res.fills), "input_mb": round(events.memory_usage(deep=True).sum() / 2**20, 1),
            "peak_process_mb": round(peak_memory_mb(), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--case", nargs=3, metavar=("ENGINE", "N", "HOURS"), help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.case:
        print(json.dumps(run_case(args.case[0], int(args.case[1]), float(args.case[2]))))
        return
    hours = SESSION_HOURS["quick" if args.quick else "full"]
    cases = [("tick", 1), ("multi", 1)] + [(e, n) for n in ([5] if args.quick else [5, 20, 50])
                                         for e in ("multi", "stream")]
    rows = []
    for engine, n in cases:
        out = subprocess.run([sys.executable, __file__, "--case", engine, str(n), str(hours)],
                             capture_output=True, text=True, check=True)
        rows.append(json.loads(out.stdout.strip().splitlines()[-1]))
        print(json.dumps(rows[-1]), flush=True)
    import pandas as pd
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
