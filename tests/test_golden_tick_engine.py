"""Golden regression for ``TickBacktester`` (CME / ES contract economics).

The expected hashes in ``tests/golden/tick_engine.json`` were captured from
the engine *before* any refactoring (commit 905c0ce). Each scenario hashes
the complete fills, orders, round trips, equity curve and stats, so a
refactor of the matcher must reproduce every fill bit-for-bit.

Scenarios cover taker and maker paths, latency, slippage, partial fills
(thin liquidity), probabilistic passive / touch fills, stale-quote gating,
trading halts (STATUS) and book clears (CLEAR).

Regenerate only on purpose (never to make a failing refactor pass)::

    python tests/test_golden_tick_engine.py --update
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fdsb.microstructure.ticks import generate_ticks
from fdsb.tick import ExecutionConfig, TickBacktester, synthetic_events, validate_events
from fdsb.tick.schema import CLEAR, STATUS
from fdsb.tick.strategies import ImbalanceStrategy
from fdsb.tick.validation import flag_stale_quotes

GOLDEN = Path(__file__).parent / "golden" / "tick_engine.json"
SEED = 2026


def _events():
    raw = generate_ticks(n_days=1, session_hours=0.5, seed=SEED)
    events = synthetic_events(raw, instrument="ES-SYNTH", depth=5, seed=SEED)
    return validate_events(events, gap_threshold_s=60)[0].reset_index(drop=True)


def _with_halt_and_clear(events):
    ts = events["ts_event"].to_numpy(np.int64)
    q = lambda p: int(np.quantile(ts, p)) + 1          # noqa: E731  (strictly between events)
    extra = pd.DataFrame({
        "ts_event": [q(0.30), q(0.40), q(0.60)],
        "event_type": [STATUS, STATUS, CLEAR],
        "is_trading": [0.0, 1.0, np.nan],
    })
    extra["ts_recv"] = extra["ts_event"]
    extra["sequence"] = 0
    extra["instrument"] = events["instrument"].iloc[0]
    extra["synthetic"] = True
    extra["source"] = events["source"].iloc[0]
    out = events.assign(is_trading=np.nan)
    out = pd.concat([out, extra], ignore_index=True).sort_values("ts_event", kind="stable")
    return out.reset_index(drop=True)


SCENARIOS = {
    "taker_default": dict(mode="taker"),
    "maker_default": dict(mode="maker"),
    "taker_latency_slippage_thin": dict(mode="taker", md_latency_ns=50_000, decision_latency_ns=20_000,
                                        order_latency_ns=1_000_000, slippage_ticks=1.0,
                                        liquidity_scale=0.2, threshold=0.3, hold_s=5.0),
    "maker_probabilistic": dict(mode="maker", touch_fill_prob=0.5, passive_fill_prob=0.7, seed=3,
                                exchange_fee_per_contract=0.5),
    "taker_stale_gated": dict(mode="taker", _stale=True),
    "maker_halt_and_clear": dict(mode="maker", _halt=True),
}


def run_scenario(name, base_events):
    kw = dict(SCENARIOS[name])
    events = base_events
    if kw.pop("_stale", False):
        # drop the book updates of two windows (a feed losing quotes) so trades print on an old book
        ts = events["ts_event"].to_numpy(np.int64)
        gap = np.zeros(len(events), bool)
        for lo, hi in ((0.20, 0.30), (0.55, 0.65)):
            gap |= (ts >= np.quantile(ts, lo)) & (ts < np.quantile(ts, hi))
        events = events[~(gap & (events["event_type"] == "QUOTE").to_numpy())].reset_index(drop=True)
        events = flag_stale_quotes(events, max_quote_age_s=0.5, clock="ts_event")[0]
    if kw.pop("_halt", False):
        events = _with_halt_and_clear(events)
    strat_kw = {k: kw.pop(k) for k in ("mode", "threshold", "hold_s") if k in kw}
    res = TickBacktester(events, ImbalanceStrategy(**strat_kw), "ES=F", ExecutionConfig(**kw),
                         initial_capital=50_000.0, equity_sample_ns=10_000_000_000).run()
    return res


def _sha(obj) -> str:
    if isinstance(obj, pd.Series):
        obj = obj.to_frame()
    if isinstance(obj, pd.DataFrame):
        text = obj.to_csv(float_format="%.17g")
    else:
        text = json.dumps(obj, sort_keys=True, default=float)
    return hashlib.sha256(text.encode()).hexdigest()


def fingerprint(res) -> dict:
    return {
        "fills_sha256": _sha(res.fills),
        "orders_sha256": _sha(res.orders),
        "round_trips_sha256": _sha(res.round_trips),
        "equity_sha256": _sha(res.equity),
        "stats_sha256": _sha(res.stats),
        "n_fills": len(res.fills),
        "n_orders": len(res.orders),
        "net_pnl": res.stats["net_pnl"],
    }


@pytest.fixture(scope="module")
def base_events():
    return _events()


@pytest.fixture(scope="module")
def golden():
    return json.loads(GOLDEN.read_text())


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_tick_engine_matches_golden(name, base_events, golden):
    got = fingerprint(run_scenario(name, base_events))
    expected = golden["scenarios"][name]
    assert got == expected, f"{name}: TickBacktester output changed"


def test_golden_scenarios_exercise_the_engine(golden):
    s = golden["scenarios"]
    assert all(v["n_fills"] > 0 for v in s.values())
    assert len({v["fills_sha256"] for v in s.values()}) == len(s)       # scenarios are distinct


if __name__ == "__main__":
    if "--update" not in sys.argv:
        sys.exit("pass --update to overwrite the golden file")
    ev = _events()
    out = {"captured_from": "905c0ce (pre-refactor TickBacktester)",
           "events": len(ev), "scenarios": {n: fingerprint(run_scenario(n, ev)) for n in sorted(SCENARIOS)}}
    GOLDEN.parent.mkdir(exist_ok=True)
    GOLDEN.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps(out, indent=2))
