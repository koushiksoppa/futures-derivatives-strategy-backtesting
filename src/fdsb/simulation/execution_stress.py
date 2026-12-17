"""Execution stress testing for tick strategies.

Re-runs the same strategy on the same events while degrading execution:

latency_ms          order latency strategy -> exchange
slippage_ticks      extra adverse ticks on market-order fills
fee_mult            multiplier on commission + exchange fees
spread_widen_ticks  every QUOTE is widened by k ticks per side (all levels)
passive_fill_prob   probability a qualifying passive fill actually happens
liquidity_scale     fraction of displayed size available to us

Two designs are provided: one-at-a-time sensitivity (each knob varied
around a base case) and random scenarios drawn uniformly from ranges.
The ranges are *assumptions*, not a calibrated distribution of real
execution conditions - read the output as sensitivity, not probability.
"""

from dataclasses import dataclass, asdict, replace

import numpy as np
import pandas as pd

from fdsb.tick.engine import ExecutionConfig, TickBacktester
from fdsb.tick.schema import QUOTE, book_depth


@dataclass(frozen=True)
class StressScenario:
    latency_ms: float = 1.0
    slippage_ticks: float = 0.0
    fee_mult: float = 1.0
    spread_widen_ticks: float = 0.0
    passive_fill_prob: float = 1.0
    liquidity_scale: float = 1.0


def widen_spread(events, ticks, tick_size):
    if ticks == 0:
        return events
    out = events.copy()
    q = out["event_type"].eq(QUOTE)
    for k in range(book_depth(out)):
        out.loc[q, f"bid_px_{k:02d}"] -= ticks * tick_size
        out.loc[q, f"ask_px_{k:02d}"] += ticks * tick_size
    return out


def run_scenario(events, strategy_factory, scenario: StressScenario, contract="ES=F",
                 base_fee=None, seed=0, initial_capital=1_000_000.0):
    from fdsb.contracts import get_contract

    spec = get_contract(contract)
    fee = spec.commission if base_fee is None else base_fee
    ev = widen_spread(events, scenario.spread_widen_ticks, spec.tick_size)
    cfg = ExecutionConfig(
        order_latency_ns=int(scenario.latency_ms * 1e6),
        slippage_ticks=scenario.slippage_ticks,
        commission_per_contract=fee * scenario.fee_mult,
        passive_fill_prob=scenario.passive_fill_prob,
        liquidity_scale=scenario.liquidity_scale,
        seed=seed,
    )
    res = TickBacktester(ev, strategy_factory(), contract, cfg, initial_capital).run()
    s = res.stats
    return {**asdict(scenario), "net_pnl": s["net_pnl"], "gross_pnl": s["gross_pnl"],
            "fees": s["fees"], "round_trips": s["round_trips"], "win_rate": s["win_rate"],
            "avg_trade_pnl": s["avg_trade_pnl"], "partial_fills": s["partial_fills"],
            "limit_fill_ratio": s["limit_fill_ratio"]}


def one_at_a_time(events, strategy_factory, grids: dict, base=StressScenario(), **kw):
    rows = [{"varied": "base", **run_scenario(events, strategy_factory, base, **kw)}]
    for knob, values in grids.items():
        for v in values:
            sc = replace(base, **{knob: v})
            if sc == base:
                continue
            rows.append({"varied": knob, **run_scenario(events, strategy_factory, sc, **kw)})
    return pd.DataFrame(rows)


def random_scenarios(events, strategy_factory, ranges: dict, n=20, seed=0, **kw):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        draw = {k: float(rng.uniform(lo, hi)) for k, (lo, hi) in ranges.items()}
        rows.append(run_scenario(events, strategy_factory, StressScenario(**draw), seed=seed + i, **kw))
    return pd.DataFrame(rows)
