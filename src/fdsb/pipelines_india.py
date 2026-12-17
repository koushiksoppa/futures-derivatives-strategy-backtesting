"""NIFTY / CME candle-strategy research pipeline -> reports/india_nifty_strategies.md

Data (all REAL, public, Yahoo Finance snapshots in data/raw/yahoo/):
* ^NSEI daily       NIFTY 50 *index* - proxy for NIFTY futures (no basis, roll or OI)
* ES=F daily        CME E-mini S&P 500 continuous front month (raw splice, see rolls report)
* ES=F 5-minute     ~60 recent sessions (intraday VWAP study)
* NIFTYBEES.NS 5m   NIFTY ETF, ~60 recent sessions (intraday VWAP study, ETF costs)

Genuine NIFTY futures candles with OI need Kite Connect credentials
(``fdsb.brokers.kite.rest.KiteRestClient.historical``); when supplied, the
same protocol runs on them via ``fdsb.india.data.build_contract_series``.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from fdsb.analytics import metrics as M
from fdsb.config import DATA_DIR, REPORTS_DIR
from fdsb.contracts import get_contract
from fdsb.india.data import load_yahoo_proxy, proxy_contract
from fdsb.reporting import charts
from fdsb.reporting.markdown import Report
from fdsb.simulation import trade_sequence_mc, bootstrap_metrics
from fdsb.trading.backtest import BacktestConfig, CandleBacktester
from fdsb.trading.candles import make_candles, validate_candles
from fdsb.trading.costs import ZerodhaFuturesCharges, PerContractCharges, ZERODHA_EQUITY_INTRADAY
from fdsb.trading.evaluation import evaluate_strategy, benchmark_buy_and_hold, sensitivity, performance
from fdsb.trading.instrument import FuturesContract
from fdsb.trading.risk import RiskManager, RiskLimits
from fdsb.trading.strategy import MovingAverageCrossover, TimeSeriesMomentum, MeanReversion, VWAPReversion

YAHOO = DATA_DIR / "yahoo"
DAILY_PERIODS = {"train": ("2010-01-01", "2018-12-31"), "validation": ("2019-01-01", "2021-12-31"),
                 "test": ("2022-01-01", "2026-12-31")}
GRIDS = {
    MovingAverageCrossover: {"fast": [10, 20, 50], "slow": [100, 150, 200], "allow_short": [False, True]},
    TimeSeriesMomentum: {"lookback": [20, 60, 120, 250], "allow_short": [False, True]},
    MeanReversion: {"lookback": [10, 20], "entry_z": [1.5, 2.0, 2.5], "allow_short": [False, True]},
}
SEED = 2026


def _risk():
    return RiskManager(RiskLimits(max_position_lots=10, max_order_lots=10, max_gross_exposure=4.0,
                                  margin_rate=0.12, max_margin_utilisation=0.6, max_drawdown=0.35))


def _markets():
    nifty = load_yahoo_proxy(YAHOO / "IDX_NSEI_1d.csv", "^NSEI", "day")
    nifty, nrep = validate_candles(nifty)
    es_spec = get_contract("ES=F")
    from fdsb.data import load_bars
    b = load_bars(["ES=F"])
    es = pd.DataFrame({k: b[k]["ES=F"] for k in ("open", "high", "low", "close", "volume")}).dropna(subset=["close"])
    es["ts_event"] = pd.to_datetime(es.index).tz_localize("UTC").as_unit("ns").asi8
    es = make_candles(es.reset_index(drop=True), instrument="ES=F", exchange="CME", interval="day",
                      source="yahoo:ES=F (continuous front month, raw splice)", synthetic=False)
    es, erep = validate_candles(es)
    return {
        "NIFTY 50 (index proxy)": dict(
            bars=nifty, report=nrep, contract=proxy_contract("NIFTY", lot_size=65, tick_size=0.05),
            costs=ZerodhaFuturesCharges(), exchange="NSE (index)", currency="INR",
            config=BacktestConfig(initial_capital=5_000_000, sizing="vol_target", target_vol=0.15,
                                  slippage_ticks=20, spread_ticks=10, max_participation=None,
                                  session_tz="Asia/Kolkata"),
            source="Yahoo Finance ^NSEI daily (index level used as a futures proxy)",
            fees="Zerodha futures charges as of 2026-12-17 (brokerage min(0.03%, Rs20), STT 0.05% sell, "
                 "NSE txn 0.00183%, SEBI Rs10/cr, stamp 0.002% buy, IPFT, GST 18%)",
            execution="next-day open; slippage 1.0 index point + half of an assumed 0.5-point spread per side; "
                      "lot size 65 (NIFTY, Jan-2026 series) applied to the whole history; multiplier Rs1/point"),
        "CME ES (continuous front month)": dict(
            bars=es, report=erep,
            contract=FuturesContract("ES=F", "ES", "XCME", None, 1, es_spec.tick_size, es_spec.multiplier, "USD",
                                     source="fdsb.contracts ES spec"),
            costs=PerContractCharges(commission=es_spec.commission, exchange_fee=0.0),
            exchange="CME Globex", currency="USD",
            config=BacktestConfig(initial_capital=1_000_000, sizing="vol_target", target_vol=0.15,
                                  slippage_ticks=1, spread_ticks=1, max_participation=None,
                                  session_tz="America/Chicago"),
            source="Yahoo Finance ES=F daily (continuous front month; roll gaps not adjusted)",
            fees=f"${es_spec.commission:.2f} per contract per side (exchange fees not modelled)",
            execution="next-day open; 1 tick slippage + half of a 1-tick spread per side; $50 per point"),
    }


def _header(rep, m, name, strategy, extra_limit=""):
    b = m["bars"]
    t = pd.to_datetime(b["ts_event"], utc=True)
    rep.text(f"| Field | Value |\n|---|---|\n| Instrument | {name} |\n| Exchange | {m['exchange']} |\n"
             f"| Date range | {t.min().date()} to {t.max().date()} ({len(b):,} bars) |\n"
             f"| Data source | {m['source']} |\n| Data class | **REAL** (public) |\n| Strategy | {strategy} |\n"
             f"| Execution | {m['execution']} |\n| Fees | {m['fees']} |\n"
             f"| Limitations | {extra_limit or 'see Limitations section'} |\n")


def run_india():
    markets = _markets()
    rep = Report("Candle Strategies: NIFTY 50 vs CME E-mini S&P 500")
    rep.text("**Data class: REAL, public (Yahoo Finance).** NIFTY results use the NIFTY 50 *index* as a "
             "proxy for NIFTY futures - genuine futures candles with open interest require Kite Connect "
             "credentials, which were not available. No synthetic data appears in this report.\n\n"
             "Protocol: every parameter set runs over the full history; parameters are chosen on the "
             f"**train** period only ({DAILY_PERIODS['train'][0]} to {DAILY_PERIODS['train'][1]}), checked on "
             f"**validation** ({DAILY_PERIODS['validation'][0]} to {DAILY_PERIODS['validation'][1]}) and "
             f"reported once on **test** ({DAILY_PERIODS['test'][0]} onwards). Sizing: 15% volatility "
             "target in whole lots, risk limits (10 lots, 4x gross, 60% margin use at 12% margin, 35% "
             "drawdown kill switch). Signals at the daily close, fills at the next open.\n\n"
             "Evaluation details: returns are stamped at the bar *close*, so the return of the last "
             "bar of a period is attributed to the next period; positions carry across period "
             "boundaries (no forced exit); trade statistics are assigned by entry date and exclude "
             "positions still open; if no parameter set has >= 5 train trades the choice falls back to "
             "all sets. The buy-and-hold benchmark is unlevered and cost-free, so compare it by Sharpe, "
             "not CAGR. Today's Zerodha charges (STT 0.05% on sells) and today's NIFTY lot size (65) "
             "are applied to the whole history, which is conservative for costs before 2026.")

    summary_rows, test_returns, chosen = [], {}, {}
    for mname, m in markets.items():
        rep.h2(mname)
        rep.text("Data validation: " + ", ".join(f"{k}={v}" for k, v in m["report"].to_series().items()))
        bench = benchmark_buy_and_hold(m["bars"], DAILY_PERIODS, 252)
        for cls, space in GRIDS.items():
            ev = evaluate_strategy(m["bars"], cls, space, m["contract"], m["costs"], m["config"],
                                   DAILY_PERIODS, objective="Sharpe", min_trades=5, risk_factory=_risk)
            chosen[(mname, cls.name)] = ev
            perf = ev["performance"]
            rep.h2(f"{mname} - {cls.name}")
            _header(rep, m, mname, f"{cls.name}, chosen on train: {ev['params']}")
            show = perf.copy()
            show["test: buy & hold"] = bench["test"]
            rep.table(show.loc[["CAGR", "Volatility", "Sharpe", "Sortino", "Max Drawdown", "Calmar", "Trades",
                                "Win Rate", "Profit Factor", "Avg Trade", "Expectancy", "VaR 99%", "Exposure"]],
                      pct_rows={"CAGR", "Volatility", "Max Drawdown", "Win Rate", "VaR 99%", "Exposure"})
            g = ev["grid"].sort_values("train_Sharpe", ascending=False).head(6)
            rep.text(f"Top of the train-period grid ({len(ev['grid'])} parameter sets, {ev['eligible']} with >= 5 "
                     "train trades). Validation is shown for transparency; it did not influence the choice:")
            rep.table(g.set_index(list(space)), pct_rows=set())
            r = ev["result"]
            test_returns[(mname, cls.name)] = r.returns.loc[DAILY_PERIODS["test"][0]:]
            summary_rows.append({"market": mname, "strategy": cls.name, "params": str(ev["params"]),
                                 "train Sharpe": perf.loc["Sharpe", "train"],
                                 "validation Sharpe": perf.loc["Sharpe", "validation"],
                                 "test Sharpe": perf.loc["Sharpe", "test"],
                                 "test CAGR": perf.loc["CAGR", "test"], "test MaxDD": perf.loc["Max Drawdown", "test"],
                                 "test trades": perf.loc["Trades", "test"],
                                 "buy&hold test Sharpe": bench.loc["Sharpe", "test"]})
        tr = {k[1]: v for k, v in test_returns.items() if k[0] == mname}
        bh = m["bars"].set_index(pd.to_datetime(m["bars"]["ts_event"], utc=True))["close"].pct_change()
        tr["buy & hold"] = bh.loc[DAILY_PERIODS["test"][0]:].fillna(0)
        slug = "nifty" if "NIFTY" in mname else "es"
        rep.image(charts.equity_drawdown(tr, f"india_{slug}_test_equity", f"{mname}: test period (net)", log=False))

    summary = pd.DataFrame(summary_rows)
    rep.h2("Comparison: NIFTY 50 vs CME ES (test period, net of costs)")
    rep.table(summary.set_index(["market", "strategy"]), pct_rows={"test CAGR", "test MaxDD"})
    pivot = summary.pivot(index="strategy", columns="market", values=["train Sharpe", "validation Sharpe", "test Sharpe"])
    rep.image(charts.grouped_bar(summary.set_index(["market", "strategy"])[["train Sharpe", "validation Sharpe", "test Sharpe"]],
                                 "india_train_val_test_sharpe", "Sharpe by period (parameters chosen on train)", "Sharpe"))

    # ---- robustness for the NIFTY strategy with the best *validation* Sharpe among train-chosen sets
    nm = "NIFTY 50 (index proxy)"
    m = markets[nm]
    cand = summary[summary["market"] == nm].sort_values("validation Sharpe", ascending=False).iloc[0]
    cls = {c.name: c for c in GRIDS}[cand["strategy"]]
    ev = chosen[(nm, cls.name)]
    rep.h2(f"Robustness: {nm} - {cls.name} {ev['params']}")
    rep.text("Selected for the robustness study by *validation* Sharpe among the three train-chosen "
             "strategies (the test period was not used). All numbers below are test-period, net. "
             "Sensitivity runs use **fixed sizing (5 lots)** so each table isolates one variable: with "
             "volatility-targeted integer lots, a cost change alters equity and therefore later lot counts, "
             "which makes the comparison path-dependent (non-monotonic).")
    fixed_cfg = replace(m["config"], sizing="fixed", fixed_lots=5)
    slip = sensitivity(m["bars"], cls, ev["params"], m["contract"], m["costs"], fixed_cfg,
                       DAILY_PERIODS["test"], "slippage_ticks", [0, 10, 20, 40, 80])
    lat = sensitivity(m["bars"], cls, ev["params"], m["contract"], m["costs"], fixed_cfg,
                      DAILY_PERIODS["test"], "latency_bars", [1, 2, 3])
    cost_rows = {}
    for mult in (0.0, 1.0, 2.0, 3.0):
        base = ZerodhaFuturesCharges()
        c = replace(base, brokerage_cap=base.brokerage_cap * mult, brokerage_rate=base.brokerage_rate * mult,
                    stt_sell_rate=base.stt_sell_rate * mult, exchange_txn_rate=base.exchange_txn_rate * mult,
                    stamp_buy_rate=base.stamp_buy_rate * mult, sebi_per_crore=base.sebi_per_crore * mult,
                    ipft_per_crore=base.ipft_per_crore * mult)
        res = CandleBacktester(m["bars"], cls(**ev["params"]), m["contract"], c, fixed_cfg, _risk()).run()
        r = res.returns.loc[DAILY_PERIODS["test"][0]:]
        cost_rows[mult] = performance(r, None, 252)
    cost = pd.DataFrame(cost_rows).T.rename_axis("charges multiplier")
    keep = ["CAGR", "Sharpe", "Max Drawdown"]
    rep.text("Slippage (index points = ticks x 0.05):")
    rep.table(slip[keep + ["Trades"]], pct_rows={"CAGR", "Max Drawdown"})
    rep.image(charts.lines(slip[["Sharpe"]], "india_slippage_sensitivity",
                           f"{nm} - {cls.name}: test Sharpe vs slippage ticks (fixed 5 lots)", "Sharpe"))
    rep.text("Latency (bars between decision and fill):")
    rep.table(lat[keep + ["Trades"]], pct_rows={"CAGR", "Max Drawdown"})
    rep.text("Transaction charges (multiplier on every Zerodha charge):")
    rep.table(cost[keep], pct_rows={"CAGR", "Max Drawdown"})

    res_c = ev["result"]
    t0 = pd.Timestamp(DAILY_PERIODS["test"][0], tz="UTC")
    test_trades = res_c.trades[pd.to_datetime(res_c.trades["entry_ts"], utc=True) >= t0]
    eq_start = float(res_c.equity.loc[:t0].iloc[-1])           # equity at the start of the test period
    eq_end = float(res_c.equity.iloc[-1])
    open_tr = res_c.open_trade
    open_in_test = open_tr is not None and pd.Timestamp(open_tr["entry_ts"], tz="UTC") >= t0
    open_pnl = float(open_tr["unrealized_pnl"]) if open_in_test else 0.0
    closed_pnl = float(test_trades["pnl"].sum())
    recon = pd.Series({"equity at test start (Rs)": eq_start, "equity at end (Rs)": eq_end,
                       "change": eq_end - eq_start, "closed trades entered in test": closed_pnl,
                       "open position at end, marked to last close": open_pnl,
                       "carry-in (position opened before the test period)": eq_end - eq_start - closed_pnl - open_pnl})
    rep.text("Reconciliation of test-period P&L (closed trades alone do not explain the equity change):")
    rep.table(recon.map(lambda v: f"{round(v) + 0:,.0f}").to_frame("value"), pct_rows=set())
    pnl = test_trades["pnl"].to_numpy()
    if open_in_test:
        pnl = np.append(pnl, open_pnl)
    if len(pnl) >= 5:
        mc = trade_sequence_mc(pnl, eq_start, 10_000, "bootstrap", ruin_level=eq_start * 0.7, seed=SEED)
        rep.text(f"Trade-sequence Monte Carlo on the {len(test_trades)} closed test-period trades"
                 + (" plus the open position marked to market" if open_in_test else "")
                 + f" (10,000 bootstrap paths). Starting capital = equity at the start of the test period "
                 f"(Rs {eq_start:,.0f}, the base on which these positions were sized); ruin = equity touching "
                 f"70% of that (Rs {eq_start * 0.7:,.0f}). Carry-in P&L is excluded.")
        rep.table(mc.summary().drop("method").to_frame("value"), pct_rows={"prob_loss", "risk_of_ruin"})
        rep.image(charts.histograms({"terminal P&L (Rs)": mc.terminal - eq_start,
                                     "max drawdown (Rs)": mc.max_drawdown}, "india_mc_distribution",
                                    f"{nm} - {cls.name}: Monte Carlo of test-period trades", "Rs"))
    else:
        rep.text(f"Only {len(pnl)} test-period trades: too few for a meaningful trade-sequence Monte Carlo.")
    r_test = ev["result"].returns.loc[DAILY_PERIODS["test"][0]:].to_numpy()
    ci = bootstrap_metrics(r_test, {"Sharpe": M.sharpe_ratio, "CAGR": M.cagr, "Max Drawdown": M.max_drawdown},
                           "stationary", 20, 2000, seed=SEED)
    ci.columns = ["estimate", "boot_mean", "boot_std", "ci_low", "ci_high"]
    rep.text("Stationary block bootstrap (L = 20 days, 2,000 resamples, 95%) of test-period daily returns:")
    rep.table(ci, pct_rows=set())
    monthly = ev["result"].returns.loc[DAILY_PERIODS["test"][0]:].resample("ME").apply(lambda x: (1 + x).prod() - 1)
    mt = monthly.to_frame("r")
    mt["year"], mt["month"] = mt.index.year, mt.index.month
    heat = mt.pivot(index="year", columns="month", values="r") * 100
    heat.index.name, heat.columns.name = "year", "month"
    rep.image(charts.heatmap(heat, "india_monthly_returns", f"{nm} - {cls.name}: monthly returns % (test)",
                             fmt="{:.1f}"))

    # ---- intraday VWAP reversion (real 5-minute data)
    rep.h2("Intraday: VWAP reversion on real 5-minute bars")
    vw_rows = {}
    for label, f, sym, contract, costs, tz, flat, sess_open, ppy, note in (
        ("ES=F 5m (CME futures)", "ES=F_5m.csv", "ES=F",
         FuturesContract("ES=F", "ES", "XCME", None, 1, 0.25, 50.0, "USD", source="ES spec"),
         PerContractCharges(2.0), "America/Chicago", "15:00", "17:00", 252 * 276,
         "real futures, ~60 sessions; CME session 17:00-15:00 CT incl. overnight hours"),
        ("NIFTYBEES.NS 5m (ETF)", "NIFTYBEES.NS_5m.csv", "NIFTYBEES.NS",
         FuturesContract("NIFTYBEES.NS", "NIFTY", "NSE", None, 1, 0.01, 1.0, "INR", source="ETF, 1 unit"),
         ZERODHA_EQUITY_INTRADAY, "Asia/Kolkata", "15:15", "09:15", 252 * 75,
         "real ETF, ~60 sessions; ETF intraday charges"),
    ):
        bars = load_yahoo_proxy(YAHOO / f, sym, "5minute", what="intraday")
        bars, vrep = validate_candles(bars)
        t = pd.to_datetime(bars["ts_event"], utc=True)
        q1, q2 = t.quantile(0.5), t.quantile(0.75)
        periods = {"train": (str(t.min()), str(q1)), "validation": (str(q1), str(q2)), "test": (str(q2), str(t.max()))}
        cap = 1_000_000 if sym == "ES=F" else 1_000_000
        cfg = BacktestConfig(initial_capital=cap, sizing="fixed",
                             fixed_lots=1 if sym == "ES=F" else 3000, max_lots=1 if sym == "ES=F" else 3000,
                             slippage_ticks=1, spread_ticks=1,
                             max_participation=0.1, flatten_time=flat, session_open=sess_open, session_tz=tz,
                             periods_per_year=ppy)
        risk = (lambda: RiskManager(RiskLimits(max_position_lots=5000, max_order_lots=5000, max_gross_exposure=4.0)))
        ev2 = evaluate_strategy(bars, VWAPReversion, {"k": [1.5, 2.0, 2.5], "dev_n": [12, 24], "allow_short": [True],
                                                      "session_tz": [tz], "session_start": [sess_open]},
                                contract, costs, cfg, periods, min_trades=10, risk_factory=risk)
        rep.h2(label)
        m2 = {"bars": bars, "exchange": "CME Globex" if sym == "ES=F" else "NSE", "source": f"Yahoo Finance {sym} 5-minute",
              "execution": f"next 5-min bar open, 1 tick slippage + half-tick spread, <=10% of the previous bar's "
                           f"volume; VWAP and session from {sess_open} local, flat {flat}-{sess_open} local",
              "fees": "$2/contract/side" if sym == "ES=F" else "Zerodha equity-intraday charges (2026-12-17)"}
        _header(rep, m2, label, f"vwap_reversion {ev2['params']}",
                f"{note}; only ~3 weeks of test data - far too short for statistical conclusions")
        rep.text("Chronological split by time: first 50% train, next 25% validation, last 25% test.")
        rep.table(ev2["performance"].loc[["CAGR", "Sharpe", "Max Drawdown", "Trades", "Win Rate", "Profit Factor",
                                          "Avg Trade", "Expectancy"]],
                  pct_rows={"CAGR", "Max Drawdown", "Win Rate"})
        vw_rows[label] = ev2["performance"]["test"]

    rep.h2("Interpretation")
    best = summary.sort_values("test Sharpe", ascending=False)
    lines = []
    for _, r in best.iterrows():
        sig = "beats" if r["test Sharpe"] > r["buy&hold test Sharpe"] else "does not beat"
        lines.append(f"* {r['market']} / {r['strategy']}: test Sharpe {r['test Sharpe']:.2f} "
                     f"({sig} buy & hold {r['buy&hold test Sharpe']:.2f}); train {r['train Sharpe']:.2f}, "
                     f"validation {r['validation Sharpe']:.2f}.")
    rep.text("\n".join(lines))
    rep.text("A positive back-test is not evidence of an edge. Every test-period Sharpe above should be read "
             "together with its bootstrap interval: with ~5 years of daily data the 95% interval for a Sharpe "
             "ratio is roughly +/-0.9 wide, so differences between strategies of a few tenths are not "
             "statistically meaningful.")
    rep.h2("Limitations")
    rep.text("* NIFTY results use the cash index as a **proxy** for NIFTY futures: real futures add basis, "
             "roll costs at each monthly expiry and different overnight gaps. The lot size of 65 and the "
             "2026 Zerodha charges are applied to the whole history.\n"
             "* ES daily data is Yahoo's continuous front month (raw splice): quarterly roll gaps appear as "
             "price moves.\n"
             "* Slippage and spread are assumptions (sensitivity shown); no market-impact model at daily frequency.\n"
             "* Intraday studies cover ~60 sessions only.\n"
             "* Survivorship bias does not apply (single instruments), but selection bias does: these three "
             "strategy families were chosen a priori as textbook examples.")
    path = rep.save("india_nifty_strategies")
    summary.to_csv(REPORTS_DIR / "data" / "india_strategy_summary.csv", index=False)
    print(summary.round(3).to_string())
    print(pd.DataFrame(vw_rows).round(3).to_string())
    return path


# ===================================================================== paper-trading demo
def run_paper_demo():
    """Replay SYNTHETIC Kite-format ticks through the PaperTrader -> reports/paper_trading_demo.md"""
    from fdsb.trading.paper import PaperTrader, PaperBroker, PaperConfig
    from fdsb.trading.replay import synthetic_kite_ticks

    log_path = REPORTS_DIR / "data" / "paper_trading_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists():
        log_path.unlink()                              # this demo's own output, regenerated each run
    contract = proxy_contract("NIFTY", lot_size=65, tick_size=0.05)
    ticks = synthetic_kite_ticks(n_sessions=2, seed=SEED)
    pt = PaperTrader(MeanReversion(lookback=20, entry_z=1.5, allow_short=True),
                     PaperBroker(contract, ZerodhaFuturesCharges(), slippage_ticks=1, latency_ns=50_000_000,
                                 initial_cash=5_000_000),
                     RiskManager(RiskLimits(max_position_lots=2, max_order_lots=2, max_daily_loss=50_000,
                                            max_gross_exposure=None, max_margin_utilisation=None)),
                     PaperConfig(interval_minutes=5, lots=1, flatten_time="15:20", log_path=str(log_path),
                                 log_wall_time=False))
    summary = pt.run_replay(ticks)
    ev = pd.DataFrame(pt.log_records)
    fills = ev[ev["event"] == "fill"]
    t = pd.to_datetime([ticks[0]["ts_event"], ticks[-1]["ts_event"]], utc=True).tz_convert("Asia/Kolkata")

    rep = Report("Paper Trading Demo (synthetic ticks)")
    rep.text("**Data class: SYNTHETIC.** Ticks come from `fdsb.trading.replay.synthetic_kite_ticks` "
             "(documented generator, Kite 'full'-mode shape with 5-level depth). They exercise the "
             "paper-trading path without broker credentials and say nothing about NIFTY behaviour. "
             "Mode: **PAPER** - no order leaves the process; live execution is disabled.")
    rep.text(f"| Field | Value |\n|---|---|\n| Instrument | {contract.symbol} (NIFTY economics: lot 65, tick 0.05) |\n"
             f"| Exchange | NFO (simulated) |\n| Date range | {t[0]} to {t[1]} ({len(ticks):,} ticks) |\n"
             "| Data source | synthetic generator, seed 2026 |\n| Data class | **SYNTHETIC** |\n"
             "| Strategy | mean_reversion (lookback 20, entry z 1.5, long/short), 5-minute bars |\n"
             "| Execution | PaperBroker: 50 ms latency, takes displayed depth (5 levels), partial fills carry over |\n"
             "| Fees | Zerodha futures charges (2026-12-17) |\n"
             "| Limitations | synthetic prices; one strategy; two sessions |\n")
    rep.h2("Summary")
    rep.table(pd.Series({k: str(v) for k, v in summary.items()}).to_frame("value"), pct_rows=set())
    rep.h2("Execution log (first fills)")
    if len(fills):
        f = fills[["side", "lots", "price", "fees", "tag", "ts_decision", "ts_exec"]].head(10).copy()
        f["latency_ms"] = (f["ts_exec"] - f["ts_decision"]) / 1e6
        for c in ("ts_decision", "ts_exec"):
            f[c] = pd.to_datetime(f[c].astype("int64"), utc=True).dt.tz_convert("Asia/Kolkata").dt.strftime(
                "%Y-%m-%d %H:%M:%S.%f").str[:-3]
        f["side"] = f["side"].map({1: "BUY", -1: "SELL"})
        f.index = pd.RangeIndex(1, len(f) + 1, name="fill #")
        rep.text("Times in IST. latency_ms = decision (bar-closing tick) to fill; ticks arrive about "
                 "twice a second, so realised latency exceeds the 50 ms order latency.")
        rep.table(f, pct_rows=set())
    rep.text(f"Full JSONL log: `reports/data/paper_trading_log.jsonl` ({len(ev)} events: "
             + ", ".join(f"{k} {v}" for k, v in ev["event"].value_counts().items()) + ").")
    path = rep.save("paper_trading_demo")
    print(summary)
    return path
