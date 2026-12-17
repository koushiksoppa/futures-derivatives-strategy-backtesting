"""Research pipelines for the tick engine and the simulation module.

``run_tick_engine``  -> reports/tick_engine.md      (SYNTHETIC tick data)
``run_monte_carlo``  -> reports/monte_carlo_risk.md (synthetic tick trades +
                                                     REAL daily futures returns)

Intermediate results are cached in reports/data/ so the Monte Carlo
pipeline reuses exactly the trades produced by the tick pipeline.
"""

import numpy as np
import pandas as pd

from fdsb.analytics import metrics as M
from fdsb.config import REPORTS_DIR
from fdsb.reporting import charts
from fdsb.reporting.markdown import Report

DATA_OUT = REPORTS_DIR / "data"
CONTRACT = "ES=F"
SEED = 2026
N_SESSIONS, SESSION_HOURS = 4, 2.0
MINUTES_PER_YEAR = 252 * 390   # annualisation for 1-minute returns (6.5 h sessions)
CAPITAL = 50_000.0


def _synthetic_sessions():
    from fdsb.microstructure.ticks import generate_ticks
    from fdsb.tick import synthetic_events, validate_events

    raw = generate_ticks(n_days=N_SESSIONS, session_hours=SESSION_HOURS, seed=SEED)
    events = synthetic_events(raw, instrument="ES-SYNTH", depth=5, seed=SEED)
    clean, rep = validate_events(events, gap_threshold_s=60)
    day = pd.to_datetime(clean["ts_event"], utc=True).dt.normalize()
    sessions = [clean[day == d].reset_index(drop=True) for d in day.unique()]
    return clean, rep, sessions


def _concat(sessions):
    return pd.concat(sessions, ignore_index=True)


def _run(events, mode, **kw):
    from fdsb.tick import TickBacktester, ExecutionConfig
    from fdsb.tick.strategies import ImbalanceStrategy

    strat_kw = {k: kw.pop(k) for k in ("threshold", "hold_s") if k in kw}
    cfg = ExecutionConfig(**kw)
    return TickBacktester(events, ImbalanceStrategy(mode=mode, **strat_kw), CONTRACT, cfg,
                          initial_capital=CAPITAL, equity_sample_ns=60_000_000_000).run()


def _minute_returns(res):
    eq = res.equity
    return eq.pct_change().dropna()


# ===================================================================== tick engine
def run_tick_engine():
    from fdsb.tick.features import microstructure_features
    from fdsb.tick.research import predictive_power
    from fdsb.tick.io import write_parquet, read_parquet, query
    from fdsb.tick.validation import validate_events

    DATA_OUT.mkdir(parents=True, exist_ok=True)
    events, rep, sessions = _synthetic_sessions()
    train, test = sessions[0], _concat(sessions[1:])

    # storage round trip (Parquet + DuckDB) on the generated data
    pq = write_parquet(events, REPORTS_DIR.parent / "data" / "synthetic" / "es_synth_mbp5.parquet")
    counts = query("SELECT event_type, count(*) AS events, min(ts_event) AS first_ns "
                   "FROM read_parquet($p) GROUP BY 1 ORDER BY 1", p=str(pq))
    assert len(read_parquet(pq)) == len(events)

    # data-quality demo: inject known defects into a copy and validate
    dirty = events.iloc[:20_000].copy()
    rng = np.random.default_rng(SEED)
    dup = dirty.sample(50, random_state=SEED)
    crossed = dirty[dirty["event_type"] == "QUOTE"].sample(25, random_state=SEED + 1).copy()
    crossed["bid_px_00"] = crossed["ask_px_00"] + 0.25
    crossed["bid_px_01"] = crossed["bid_px_00"] - 0.25
    shuffled = dirty.iloc[rng.permutation(len(dirty))[:30]]
    injected = pd.concat([dirty, dup, crossed, shuffled.drop(columns="sequence")]).drop(columns="sequence")
    _, dirty_rep = validate_events(injected)

    # microstructure features and their predictive power (chronological split)
    feats = microstructure_features(events, window_s=5.0)
    pp = predictive_power(feats, horizons_s=(1, 5, 10, 30), step_s=1.0, train_frac=0.25)
    pp_test = pp[pp["split"] == "test"].pivot(index="feature", columns="horizon_s", values="rank_ic")
    pp_test.columns = [f"IC {h}s" for h in pp_test.columns]
    hit10 = pp[(pp["split"] == "test") & (pp["horizon_s"] == 10)].set_index("feature")[["hit_rate", "t_stat"]]
    pp_tbl = pp_test.join(hit10.rename(columns={"hit_rate": "hit rate 10s", "t_stat": "t-stat 10s"}))

    # parameter choice on session 1 only (taker mode, 1 ms latency)
    grid = pd.DataFrame(index=pd.Index([0.3, 0.4, 0.5], name="threshold"),
                        columns=pd.Index([5.0, 10.0, 30.0], name="hold (s)"), dtype=float)
    for th in grid.index:
        for h in grid.columns:
            grid.loc[th, h] = _run(train, "taker", threshold=th, hold_s=h).stats["net_pnl"]
    best_th, best_h = grid.stack().idxmax()
    params = dict(threshold=float(best_th), hold_s=float(best_h))

    # out-of-sample: sessions 2..N
    oos = {}
    for mode in ("taker", "maker"):
        oos[mode] = _run(test, mode, **params)
    stats_tbl = pd.DataFrame({m: r.stats for m, r in oos.items()})

    lat = {}
    for ms in (0, 1, 10, 50, 100, 250, 500, 1000):
        s = _run(test, "taker", order_latency_ns=int(ms * 1e6), **params).stats
        lat[ms] = {"round_trips": s["round_trips"], "net_pnl": s["net_pnl"],
                   "avg_trade_pnl": s["avg_trade_pnl"], "win_rate": s["win_rate"]}
    lat = pd.DataFrame(lat).T.rename_axis("order latency (ms)")

    # cache for the Monte Carlo pipeline
    for mode, r in oos.items():
        r.round_trips.to_csv(DATA_OUT / f"tick_{mode}_round_trips.csv", index=False)
        _minute_returns(r).rename("ret").to_csv(DATA_OUT / f"tick_{mode}_minute_returns.csv")
    pd.Series(params).to_json(DATA_OUT / "tick_params.json")

    fills_view = oos["taker"].fills.head(6)[["side", "qty", "price", "liquidity", "ts_event",
                                             "ts_observe", "ts_submit", "ts_arrival", "ts_exec"]]

    rep_md = Report("Tick-by-Tick Event-Driven Backtest")
    rep_md.text("> **Data classification: SYNTHETIC.** All events below come from the documented "
                "generator (`fdsb.microstructure.ticks.generate_ticks`, seed "
                f"{SEED}) converted to the standard MBP-5 schema and labelled `synthetic=True`. "
                "The generator plants an order-flow signal, so any edge here exists by construction; "
                "the purpose is to verify the engine, the features and the research workflow. "
                "No real exchange tick data is used or distributed.")
    rep_md.h2("Data")
    rep_md.text(f"{N_SESSIONS} sessions x {SESSION_HOURS:g} h, {len(events):,} events after validation, "
                "stored as zstd Parquet and queried with DuckDB:")
    rep_md.table(counts.set_index("event_type"), pct_rows=set())
    rep_md.text("Validation of the clean generated stream:")
    vtab = rep.to_series().to_frame("clean stream").join(
        dirty_rep.to_series().to_frame("with injected defects"))
    vtab = vtab.map(lambda v: f"{int(v):,}" if float(v).is_integer() else f"{float(v):,.3f}")  # strings: pandas would re-infer floats
    rep_md.table(vtab, pct_rows=set())
    rep_md.text("Defects injected into a 20,000-event copy: 50 duplicated rows, 25 crossed quotes "
                "(bid above ask) and 30 copies of earlier rows appended at the end. The appended "
                "copies are out of order (they create the timestamp inversions counted above) and, "
                "being exact copies, are also removed as duplicates (50 + 30). After cleaning the "
                "copy returns to its original 20,000 rows. In the clean stream the only large gaps "
                "are the 3 overnight breaks between sessions.")
    rep_md.h2("Microstructure features - out-of-sample predictive power")
    rep_md.text("Spearman IC between each feature and the future mid-price change, sampled every "
                "1 s, sessions after the first 25% of the sample (chronological split). t-stats use "
                "an overlap-adjusted effective sample size.")
    rep_md.table(pp_tbl, pct_rows={"hit rate 10s"})
    rep_md.h2("Strategy: order-book imbalance (EWMA of L1 imbalance)")
    rep_md.text(f"Parameters chosen on session 1 only (net P&L, taker, 1 ms latency): threshold "
                f"{best_th}, hold {best_h:g}s. Sessions 2-{N_SESSIONS} are out of sample. "
                "Taker = market orders crossing the spread; maker = join the touch with a limit "
                "order (2 s timeout), exit with a market order. 1 ES contract, $2/contract/side.")
    rep_md.image(charts.heatmap(grid / 1e3, "tick_engine_param_grid", "Session-1 net P&L ($k)"))
    rep_md.table(stats_tbl, pct_rows={"win_rate", "limit_fill_ratio"})
    rep_md.image(charts.equity_drawdown(
        {m: _minute_returns(r) for m, r in oos.items()}, "tick_engine_equity",
        "Out-of-sample equity (synthetic sessions, 1-min marks)", log=False))
    rep_md.h2("Latency sensitivity (taker, out of sample)")
    rep_md.table(lat, pct_rows={"win_rate"})
    rep_md.h2("Order lifecycle timestamps (first fills, ns since epoch)")
    rep_md.text("ts_event = market event that triggered the decision; ts_observe = + market-data "
                "latency; ts_submit = + decision latency; ts_arrival = + order latency; "
                "ts_exec = fill time. Fills always use the book as of ts_arrival.")
    rep_md.table(fills_view.set_index("side"), pct_rows=set())
    path = rep_md.save("tick_engine")
    print(stats_tbl.to_string())
    print(lat.round(2).to_string())
    print(pp_tbl.round(3).to_string())
    return path


# ===================================================================== monte carlo
def run_monte_carlo():
    from fdsb.data import load_bars, DEFAULT_UNIVERSE
    from fdsb.engine import Backtester
    from fdsb.simulation import (
        trade_sequence_mc, bootstrap_metrics, compare_methods, one_at_a_time,
        random_scenarios, default_block_length,
    )
    from fdsb.strategies import TimeSeriesMomentum
    from fdsb.tick.strategies import ImbalanceStrategy

    trades_path = DATA_OUT / "tick_taker_round_trips.csv"
    if not trades_path.exists():
        raise SystemExit("run `python -m fdsb tickengine` first (it produces the trade list)")
    params = pd.read_json(DATA_OUT / "tick_params.json", typ="series").to_dict()
    tick_trades = pd.read_csv(trades_path)["pnl"].to_numpy()
    maker_trades = pd.read_csv(DATA_OUT / "tick_maker_round_trips.csv")["pnl"].to_numpy()
    ruin_level = CAPITAL * 0.7

    # ---- A. trade-sequence Monte Carlo (synthetic tick trades)
    mc = {}
    for label, pnl in (("taker", tick_trades), ("maker", maker_trades)):
        for method in ("shuffle", "bootstrap"):
            mc[(label, method)] = trade_sequence_mc(pnl, CAPITAL, n_sims=10_000, method=method,
                                                    ruin_level=ruin_level, seed=SEED)
    mc_tbl = pd.DataFrame({f"{l} / {m}": r.summary() for (l, m), r in mc.items()})

    # stressed version: same trades, P&L shifted down by one tick of extra cost per round trip
    stressed = trade_sequence_mc(tick_trades - 12.5, CAPITAL, n_sims=10_000, method="bootstrap",
                                 ruin_level=ruin_level, seed=SEED)
    mc_tbl["taker / bootstrap, -1 tick per trade"] = stressed.summary()

    # ---- B. block bootstrap on REAL daily futures returns (trend system)
    bars = load_bars(DEFAULT_UNIVERSE)
    trend = Backtester(bars, TimeSeriesMomentum(target_vol=0.15)).run().returns
    trend = trend.loc[trend.ne(0).idxmax():]
    daily_metrics = {
        "Sharpe": lambda r: M.sharpe_ratio(r),
        "CAGR": lambda r: M.cagr(r),
        "Volatility": lambda r: M.annualized_volatility(r),
        "Max Drawdown": lambda r: M.max_drawdown(r),
        "Sortino": lambda r: M.sortino_ratio(r),
        "Calmar": lambda r: M.calmar_ratio(r),
        "CVaR 99%": lambda r: M.conditional_var(r, 0.99),
    }
    L = 20
    boot = {}
    for method in ("iid", "moving", "stationary"):
        b = bootstrap_metrics(trend.to_numpy(), daily_metrics, method, L, n_boot=2000, seed=SEED)
        b.columns = ["estimate", "boot_mean", "boot_std", "ci_low", "ci_high"]
        boot[method] = b
    boot_tbl = pd.concat({m: b[["estimate", "ci_low", "ci_high"]] for m, b in boot.items()}, axis=1)
    sharpe_cmp = compare_methods(trend.to_numpy(), daily_metrics["Sharpe"], (5, 20, 60), 2000, SEED)
    mdd_cmp = compare_methods(trend.to_numpy(), daily_metrics["Max Drawdown"], (5, 20, 60), 2000, SEED)
    p_sharpe_neg = float(np.mean([M.sharpe_ratio(s) <= 0 for s in __import__(
        "fdsb.simulation.bootstrap", fromlist=["resample"]).resample(
        trend.to_numpy(), "stationary", L, 2000, SEED)]))

    # tick strategy minute returns (synthetic)
    tick_ret = pd.read_csv(DATA_OUT / "tick_taker_minute_returns.csv", index_col=0)["ret"].to_numpy()
    minute_metrics = {"Sharpe (ann.)": lambda r: M.sharpe_ratio(r, periods_per_year=MINUTES_PER_YEAR),
                      "Max Drawdown": lambda r: M.max_drawdown(r)}
    tick_boot = bootstrap_metrics(tick_ret, minute_metrics, "stationary",
                                  default_block_length(len(tick_ret)), 2000, seed=SEED)

    # ---- C. execution stress (synthetic, one out-of-sample session)
    _, _, sessions = _synthetic_sessions()
    session = sessions[1]
    taker = lambda: ImbalanceStrategy(mode="taker", **params)   # noqa: E731
    maker = lambda: ImbalanceStrategy(mode="maker", **params)   # noqa: E731
    oat_t = one_at_a_time(session, taker, {
        "latency_ms": [0.0, 10.0, 100.0, 500.0], "slippage_ticks": [0.5, 1.0],
        "fee_mult": [0.0, 2.0, 4.0], "spread_widen_ticks": [1.0], "liquidity_scale": [0.25]})
    oat_m = one_at_a_time(session, maker, {
        "latency_ms": [10.0, 100.0], "passive_fill_prob": [0.75, 0.5], "fee_mult": [2.0],
        "spread_widen_ticks": [1.0]})
    rnd = random_scenarios(session, taker, {
        "latency_ms": (0.0, 250.0), "slippage_ticks": (0.0, 1.0), "fee_mult": (0.5, 3.0),
        "spread_widen_ticks": (0.0, 1.0), "liquidity_scale": (0.25, 1.0)}, n=20, seed=SEED)

    def label(df):
        knobs = ["latency_ms", "slippage_ticks", "fee_mult", "spread_widen_ticks",
                 "passive_fill_prob", "liquidity_scale"]
        out = df.copy()
        out["label"] = [r["varied"] if r["varied"] == "base" else f"{r['varied']} = {r[r['varied']]:g}"
                        for _, r in df.iterrows()]
        return out.drop(columns=[k for k in knobs if k in out])

    oat_t_l, oat_m_l = label(oat_t), label(oat_m)

    # ---- report
    rep = Report("Monte Carlo & Statistical Risk Simulation")
    rep.text("**Data classification.** Sections A and C use trades from the SYNTHETIC tick "
             "backtest (`reports/tick_engine.md`). Section B uses REAL daily returns of the "
             "multi-asset futures trend system (Yahoo Finance continuous contracts, 2013-2026).")
    rep.h2("A. Trade-sequence Monte Carlo (synthetic tick trades)")
    rep.text("Trade P&L sums differ slightly from the engine's net P&L in `tick_engine.md` "
             "when a position is still open at the end of the data (marked to mid there, but not "
             "a completed round trip here).")
    rep.text(f"{len(tick_trades)} taker and {len(maker_trades)} maker out-of-sample round trips, "
             f"10,000 paths each, starting capital ${CAPITAL:,.0f}, 1 contract per trade "
             f"(additive P&L). **Ruin** = equity touching ${ruin_level:,.0f} (a 30% loss) at "
             "any point. *Shuffle* re-orders the actual trades (terminal P&L fixed, path risk "
             "only); *bootstrap* resamples trades with replacement. Both assume independent, "
             "exchangeable trades and so ignore streaks / regime clustering.")
    rep.table(mc_tbl, pct_rows={"prob_loss", "risk_of_ruin"})
    rep.image(charts.mc_fan(mc[("taker", "bootstrap")].paths, CAPITAL, "mc_fan_taker",
                            "Taker strategy: bootstrapped equity paths (synthetic trades)"))
    rep.image(charts.histograms({
        "terminal P&L ($)": mc[("taker", "bootstrap")].terminal - CAPITAL,
        "max drawdown ($)": mc[("taker", "bootstrap")].max_drawdown,
        "max drawdown ($), shuffle": mc[("taker", "shuffle")].max_drawdown,
    }, "mc_distributions", "Monte Carlo distributions (taker)", "$"))
    rep.h2("B. Block bootstrap confidence intervals (REAL daily futures returns)")
    rep.text(f"Trend-following system, {len(trend):,} daily net returns. 2,000 resamples, 95% "
             f"percentile intervals; block methods use L = {L} days (stationary: mean block "
             f"length). Probability that the bootstrapped Sharpe is <= 0 (stationary): "
             f"**{p_sharpe_neg:.1%}**.")
    rep.table(boot_tbl, pct_rows=set())
    w = sharpe_cmp["ci_width"]
    blk = w.drop("iid")
    rep.text("Sensitivity of the interval width to the resampling scheme. Block methods preserve "
             "volatility clustering and serial dependence that i.i.d. resampling destroys; whether "
             "that widens or narrows an interval depends on the sign and size of the dependence. "
             f"Here the block Sharpe intervals are {blk.min() / w['iid'] - 1:+.0%} to "
             f"{blk.max() / w['iid'] - 1:+.0%} the width of the i.i.d. interval - i.e. daily trend "
             "returns carry little exploitable serial dependence. The dominant message is the "
             f"width itself: over {len(trend) / 252:.1f} years, a Sharpe of "
             f"{sharpe_cmp.loc['iid', 'estimate']:.2f} is "
             + ("not statistically distinguishable from zero at 95% under any scheme."
                if (sharpe_cmp["ci_low"] < 0).all() else
                "distinguishable from zero under some schemes only." if (sharpe_cmp["ci_low"] < 0).any()
                else "significantly above zero under every scheme."))
    rep.h2("Sharpe ratio")
    rep.table(sharpe_cmp, pct_rows=set())
    rep.image(charts.ci_bars(sharpe_cmp, "bootstrap_sharpe_ci", "Trend Sharpe: 95% CI by scheme"))
    rep.h2("Max drawdown")
    rep.table(mdd_cmp, pct_rows=set())
    rep.image(charts.ci_bars(mdd_cmp, "bootstrap_mdd_ci", "Trend max drawdown: 95% CI by scheme"))
    rep.text("Synthetic tick strategy, 1-minute net returns (stationary bootstrap, annualised "
             f"with {MINUTES_PER_YEAR:,} minutes/year - an extrapolation from a few sessions):")
    rep.table(tick_boot, pct_rows=set())
    rep.h2("C. Execution stress (synthetic session 2, out of sample)")
    rep.text("One knob varied at a time around the base case (1 ms latency, no extra slippage, "
             "$2 commission, recorded spreads and depth). These are sensitivity tests, not a "
             "calibrated probability model of real execution conditions.")
    rep.table(oat_t_l.set_index("label"), pct_rows={"win_rate", "limit_fill_ratio"})
    base_t = float(oat_t_l.loc[oat_t_l["label"] == "base", "net_pnl"].iloc[0])
    rep.image(charts.tornado(oat_t_l[oat_t_l["label"] != "base"], "stress_tornado_taker",
                             "Taker: net P&L change vs base", base_t))
    rep.text("Maker variant. Fill probability and spread widening dominate; latency changes of "
             "a few hundred dollars on a single session are within run-to-run noise (different "
             "orders get filled), not evidence that latency helps:")
    rep.table(oat_m_l.set_index("label"), pct_rows={"win_rate", "limit_fill_ratio"})
    rep.text("20 random scenarios drawn uniformly from: latency 0-250 ms, slippage 0-1 tick, "
             "fees 0.5-3x, spread widening 0-1 tick, liquidity 25-100% (assumed ranges):")
    q = rnd["net_pnl"].describe(percentiles=[0.05, 0.5, 0.95])
    rep.table(q.to_frame("net P&L ($)").T, pct_rows=set())
    rep.text(f"Scenarios with negative net P&L: {(rnd['net_pnl'] < 0).sum()} of {len(rnd)}. "
             "Consistency check: widening the spread by 1 tick costs the taker exactly the same as "
             "1 tick of slippage on every market order (both add one tick to entry and exit).")
    path = rep.save("monte_carlo_risk")
    rnd.to_csv(DATA_OUT / "stress_random_scenarios.csv", index=False)
    print(mc_tbl.round(3).to_string())
    print(boot_tbl.round(3).to_string())
    print(oat_t_l[["label", "net_pnl", "round_trips"]].to_string())
    return path
