"""Research pipelines. Each writes reports/<name>.md and figures."""

import numpy as np
import pandas as pd

from fdsb.analytics.metrics import summary, crisis_performance, STRESS_PERIODS
from fdsb.contracts import get_contract
from fdsb.data import load_bars, load_vix_spx, DEFAULT_UNIVERSE
from fdsb.engine import Backtester, SimulatedExecution
from fdsb.reporting import charts
from fdsb.reporting.markdown import Report
from fdsb.strategies import TimeSeriesMomentum, DonchianBreakout, BuyAndHold, SpreadMeanReversion


def _pnl_by_asset_class(result, bars):
    """Approximate gross P&L attribution: position at close t x price move t->t+1."""
    close = bars["close"]
    mult = pd.Series({s: get_contract(s).multiplier for s in close.columns})
    pnl = (result.positions.shift(1) * close.diff() * mult).fillna(0)
    classes = {s: get_contract(s).asset_class for s in close.columns}
    return pnl.T.groupby(classes).sum().T


# --------------------------------------------------------------------- trend
def run_trend():
    bars = load_bars(DEFAULT_UNIVERSE)
    strategies = {
        "Trend (EWMA ensemble)": TimeSeriesMomentum(target_vol=0.15),
        "Donchian 55/20 breakout": DonchianBreakout(target_vol=0.15),
        "Long-only risk parity": BuyAndHold(target_vol=0.15),
    }
    results = {k: Backtester(bars, s, name=k).run() for k, s in strategies.items()}
    start = results["Trend (EWMA ensemble)"].returns.ne(0).idxmax()
    rets = {k: r.returns.loc[start:] for k, r in results.items()}
    es = bars["close"]["ES=F"].pct_change().loc[start:].rename("S&P 500 futures")
    rets_b = {**rets, "S&P 500 futures (1x)": es}

    table = pd.DataFrame({k: summary(v, k, benchmark=es) for k, v in rets_b.items()})
    costs = pd.DataFrame({
        k: {"Contracts traded": r.daily["contracts_traded"].sum(),
            "Commission ($)": r.daily["commission"].sum(),
            "Slippage ($)": r.daily["slippage"].sum(),
            "Avg margin / equity": (r.daily["margin_used"] / r.daily["equity"]).mean(),
            "Avg gross notional / equity": (r.daily["gross_notional"] / r.daily["equity"]).mean()}
        for k, r in results.items()})
    crisis = crisis_performance(rets_b, STRESS_PERIODS)
    by_class = _pnl_by_asset_class(results["Trend (EWMA ensemble)"], bars).loc[start:].sum() / 1e6
    by_year = pd.DataFrame({k: v.groupby(v.index.year).apply(lambda x: (1 + x).prod() - 1)
                            for k, v in rets_b.items()})
    by_year.index.name = "Year"

    # execution-cost sensitivity for the trend system
    sens = {}
    for ticks in (0.0, 1.0, 2.0, 4.0):
        r = Backtester(bars, TimeSeriesMomentum(target_vol=0.15),
                       execution=SimulatedExecution(slippage_ticks=ticks)).run()
        sens[f"{ticks:g} tick(s)"] = summary(r.returns.loc[start:])[["CAGR", "Sharpe", "Max Drawdown"]]
    sens = pd.DataFrame(sens)

    rep = Report("Multi-Asset Futures Trend Following")
    rep.text(f"{len(DEFAULT_UNIVERSE)} liquid futures across equity indices, rates, energy, metals, "
             f"agriculture and FX, {start.date()} to {bars['close'].index[-1].date()}. Event-driven "
             "simulation: signals at the close, fills at the next open with 1 tick slippage plus "
             "square-root impact, $2/contract/side commission, daily variation margin, margin capped "
             "at 50% of equity, 15% annualised volatility target, 10% position buffer. "
             "Returns are excess returns (collateral interest not included).")
    rep.h2("Performance")
    rep.table(table)
    rep.image(charts.equity_drawdown(rets_b, "trend_equity", "Futures strategies vs S&P 500 futures"))
    rep.h2("Calendar-year returns")
    rep.table(by_year)
    rep.h2("Crisis alpha - cumulative return in stress periods")
    rep.text("Trend following's appeal is its tendency to profit in prolonged sell-offs "
             "(\"crisis alpha\") while staying uncorrelated to equities on average.")
    rep.table(crisis, pct_rows=set(crisis.index))
    rep.h2("Trend P&L by asset class ($m, gross, approximate)")
    rep.image(charts.bar(by_class, "trend_pnl_by_class", "Trend system P&L by asset class ($m)"))
    rep.h2("Trading costs and leverage")
    rep.table(costs, pct_rows=set())
    rep.h2("Sensitivity to execution slippage")
    rep.table(sens)
    path = rep.save("trend_following")
    print(table.round(3).to_string())
    print(crisis.round(3).to_string())
    return path


# --------------------------------------------------------------------- spreads
SPREADS = [
    ("ZF=F", "ZN=F", "5Y vs 10Y Treasury (curve)"),
    ("GC=F", "SI=F", "Gold vs Silver"),
    ("ES=F", "NQ=F", "S&P 500 vs Nasdaq-100"),
    ("ZC=F", "ZW=F", "Corn vs Wheat"),
    ("6E=F", "6B=F", "EUR vs GBP"),
]


def run_spreads():
    rets, rows, trades = {}, {}, {}
    for y, x, label in SPREADS:
        bars = load_bars([y, x])
        res = Backtester(bars, SpreadMeanReversion(y, x), name=label, buffer=0.2).run()
        r = res.returns
        r = r.loc[r.ne(0).idxmax():]
        rets[label] = r
        rows[label] = summary(r, label)
        trades[label] = len(res.trades)
    table = pd.DataFrame(rows)
    table.loc["Fills"] = pd.Series(trades)
    port = pd.DataFrame(rets).fillna(0).mean(axis=1)
    table["Equal-weight portfolio"] = summary(port, "Equal-weight portfolio")
    corr = pd.DataFrame(rets).corr()

    rep = Report("Inter-Market Spread Mean Reversion")
    rep.text("Each spread is long one contract and short a rolling hedge ratio of the other, "
             "estimated on dollar price changes (120d). Enter when the 40d z-score of the dollar "
             "spread exceeds +/-2, exit at 0, stop at +/-4. Each spread risks 10% annualised "
             "volatility of equity. Same execution model as the trend study.")
    rep.table(table)
    rep.image(charts.equity_drawdown({**rets, "Equal-weight portfolio": port}, "spread_equity",
                                     "Spread strategies", log=False))
    rep.h2("Correlation between spread strategies")
    rep.table(corr, pct_rows=set())
    path = rep.save("spread_trading")
    print(table.round(3).to_string())
    return path


# --------------------------------------------------------------------- options
def run_options():
    from fdsb.options.vol_premium import run_short_straddle, implied_vs_realised, VolPremiumConfig

    d = load_vix_spx()
    spx, vix = d["^GSPC"], d["^VIX"]
    ivrv = implied_vs_realised(spx, vix)

    runs = {
        "Short straddle, delta-hedged": run_short_straddle(spx, vix, VolPremiumConfig(delta_hedge=True)),
        "Short straddle, unhedged": run_short_straddle(spx, vix, VolPremiumConfig(delta_hedge=False)),
    }
    spx_ret = spx.pct_change()
    rets = {k: v["returns"] for k, v in runs.items()}
    table = pd.DataFrame({k: summary(v, k, benchmark=spx_ret) for k, v in rets.items()})
    table["S&P 500"] = summary(spx_ret.loc[rets[next(iter(rets))].index[0]:], "S&P 500")

    hedged = runs["Short straddle, delta-hedged"]
    attr_cols = ["theta", "gamma", "vega", "delta", "hedge", "costs", "residual"]
    attr = hedged[attr_cols]
    attr_tot = (attr.sum() / 1e6).rename("Total P&L ($m)")

    sens = pd.DataFrame(index=pd.Index([0.8, 0.9, 1.0], name="ATM vol / VIX"),
                        columns=pd.Index([0.25, 0.5, 1.0], name="short notional / equity"), dtype=float)
    for a in sens.index:
        for nf in sens.columns:
            r = run_short_straddle(spx, vix, VolPremiumConfig(atm_ratio=a, notional_frac=nf))["returns"]
            sens.loc[a, nf] = summary(r)["Sharpe"]

    worst = hedged["returns"].nsmallest(8).to_frame("Daily return")
    worst["S&P 500"] = spx_ret.reindex(worst.index)
    worst["VIX"] = vix.reindex(worst.index)
    worst.index = worst.index.date

    rep = Report("Options on Futures - Volatility Risk Premium")
    rep.text("Black-76 pricing with VIX-derived implied volatility. Every 21 trading days sell "
             "1-month ATM S&P 500 straddles (short notional = 50% of equity, $50 multiplier), "
             "hold to expiry, optionally delta-hedge daily with E-mini futures. Costs: 0.5 vol-pt "
             "half spread on entry, 1 tick per hedge contract. ATM vol assumed = 0.9 x VIX "
             "(VIX embeds put skew); sensitivity to that assumption is shown below.")
    rep.h2("Implied vs realised volatility")
    rep.text(f"ATM implied vol exceeded subsequently realised 21-day vol on "
             f"{(ivrv['premium'] > 0).mean():.0%} of days; average premium "
             f"{ivrv['premium'].mean() * 100:.1f} vol points.")
    rep.image(charts.iv_vs_rv(ivrv, "iv_vs_rv"))
    rep.h2("Strategy performance")
    rep.table(table)
    rep.image(charts.equity_drawdown(rets, "straddle_equity", "Systematic short straddles", log=False))
    rep.h2("Greek P&L attribution (delta-hedged)")
    rep.text("Theta (time decay collected) is the engine of returns; gamma (losses from realised "
             "moves) is the cost; vega captures mark-to-market from changes in implied vol. "
             "Delta and hedge offset each other when hedged daily.")
    rep.table(attr_tot.to_frame(), pct_rows=set())
    rep.image(charts.cumulative_attribution(attr, "greek_attribution", "Cumulative Greek P&L attribution"))
    rep.h2("Tail risk - worst days")
    rep.table(worst, pct_rows=set())
    rep.h2("Sensitivity of Sharpe to assumptions")
    rep.image(charts.heatmap(sens, "straddle_sensitivity", "Sharpe ratio", fmt="{:.2f}"))
    rep.table(sens, pct_rows=set())
    path = rep.save("options_volatility_premium")
    print(table.round(3).to_string())
    print(attr_tot.round(2).to_string())
    return path


# --------------------------------------------------------------------- ticks
def run_ticks(n_days=5):
    from fdsb.microstructure.ticks import generate_ticks
    from fdsb.microstructure.bars import time_bars, tick_bars, volume_bars, dollar_bars, bar_statistics
    from fdsb.microstructure.tick_backtest import (
        book_features, signal_predictiveness, run_imbalance_strategy, latency_sweep,
    )

    ticks = generate_ticks(n_days=n_days)
    day = ticks["timestamp"].dt.normalize()
    days = day.unique()
    train, test = ticks[day == days[0]].reset_index(drop=True), ticks[day != days[0]].reset_index(drop=True)

    pred = signal_predictiveness(train, book_features(train))

    grid = pd.DataFrame(index=pd.Index([0.2, 0.3, 0.4, 0.5], name="threshold"),
                        columns=pd.Index([1.0, 3.0, 10.0, 30.0], name="hold (s)"), dtype=float)
    for th in grid.index:
        for h in grid.columns:
            _, s = run_imbalance_strategy(train, threshold=th, hold_secs=h, latency_ms=0)
            grid.loc[th, h] = s.get("net_pnl", np.nan) / 1e3
    best_th, best_h = grid.stack().idxmax()

    lat = latency_sweep(test, threshold=best_th, hold_secs=best_h)
    fees = pd.DataFrame({f: run_imbalance_strategy(test, threshold=best_th, hold_secs=best_h,
                                                   latency_ms=10, fee_per_contract=f)[1]
                         for f in (0.0, 0.35, 1.0, 2.5)}).T.rename_axis("fee $/contract/side")

    bar_stats = bar_statistics({
        "time (1 min)": time_bars(ticks, "1min"),
        "tick (500 trades)": tick_bars(ticks, 500),
        "volume (2,000 lots)": volume_bars(ticks, 2000),
        "dollar ($10m)": dollar_bars(ticks, 10_000_000),
    })

    rep = Report("Tick-by-Tick Microstructure Backtest")
    rep.text(f"**Synthetic data.** {len(ticks):,} quote/trade events over {n_days} sessions from the "
             "documented generator in `fdsb/microstructure/ticks.py` (E-mini-like contract: 0.25 tick, "
             "$12.50 tick value). The generator plants a persistent order-flow process that is only "
             "*noisily* visible in the order book - so these results demonstrate the research and "
             "execution mechanics, not a real edge. Swap in real data with `load_ticks()`.")
    rep.h2("Which book features predict the next mid-price move?")
    rep.text("Correlation of each feature with the future mid-price change (training session).")
    rep.table(pred, pct_rows=set())
    rep.h2("Parameter selection on session 1 only")
    rep.text(f"Net P&L ($k) by entry threshold and holding time at zero latency. Selected: "
             f"threshold {best_th}, hold {best_h:g}s. Sessions 2-{n_days} are out of sample.")
    rep.image(charts.heatmap(grid, "tick_param_grid", "In-sample net P&L ($k)"))
    rep.h2("Out-of-sample: edge vs latency")
    rep.text("Orders are filled at the quote live *latency* ms after the decision. Faster "
             "information decay means slower traders get the move after it happened.")
    rep.table(lat, pct_rows={"hit_rate"})
    rep.image(charts.latency_curve(lat, "latency_curve"))
    rep.h2("Out-of-sample: edge vs fees (10 ms latency)")
    rep.table(fees, pct_rows={"hit_rate"})
    rep.h2("Bar sampling: time vs activity clocks")
    rep.text("Activity-based bars (tick/volume/dollar) give returns closer to Gaussian "
             "(lower Jarque-Bera) than clock-time bars because sampling follows information flow.")
    rep.table(bar_stats, pct_rows=set())
    path = rep.save("tick_microstructure")
    print(pred.round(3).to_string())
    print(grid.round(1).to_string())
    print(lat.round(3).to_string())
    print(bar_stats.round(3).to_string())
    return path


# --------------------------------------------------------------------- rolls
def run_rolls():
    from fdsb.rolls import synthetic_term_structure, roll_schedule, continuous_series

    spot, chain, expiries, cy = synthetic_term_structure(cy_mean=0.0)  # carry > 0 -> contango
    held, _ = roll_schedule(expiries, chain.index, days_before=5)
    raw = continuous_series(chain, held, "none")
    back = continuous_series(chain, held, "backadjust")
    ratio = continuous_series(chain, held, "ratio")

    # true P&L of holding 1 contract and rolling: sum of daily changes of the *held* contract
    true_pnl = sum(chain[c].diff().where(held.shift(1) == c).fillna(0) for c in chain.columns).cumsum()
    compare = pd.DataFrame({
        "Actual rolled P&L": true_pnl.iloc[-1],
        "Back-adjusted series P&L": back.iloc[-1] - back.iloc[0],
        "Raw splice P&L": raw.iloc[-1] - raw.iloc[0],
        "Spot change": spot.iloc[-1] - spot.iloc[0],
    }, index=["Points"]).T
    n_rolls = int((held != held.shift()).sum() - 1)

    rep = Report("Futures Roll Mechanics & Continuous Contracts")
    rep.text("Synthetic monthly contract chain under cost of carry, "
             "F(t,T) = S·exp((r + storage − convenience yield)·(T−t)), here in contango. "
             f"The position rolls 5 trading days before each expiry ({n_rolls} rolls).")
    rep.table(compare, pct_rows=set())
    rep.text("The back-adjusted series reproduces the P&L actually earned by rolling; the raw "
             "splice (what free continuous feeds provide) includes fake roll gaps. The difference "
             "between spot and rolled futures P&L is the negative roll yield of a contango market.")
    rep.image(charts.term_structure_demo(spot, raw, back, ratio, held, "continuous_contracts"))
    path = rep.save("roll_mechanics")
    print(compare.round(2).to_string())
    return path


from fdsb.pipelines_tick import run_tick_engine, run_monte_carlo  # noqa: E402
from fdsb.pipelines_india import run_india, run_paper_demo  # noqa: E402

PIPELINES = {
    "trend": run_trend, "spreads": run_spreads, "options": run_options,
    "ticks": run_ticks, "rolls": run_rolls,
    "tickengine": run_tick_engine, "montecarlo": run_monte_carlo,   # montecarlo needs tickengine
    "india": run_india, "paper": run_paper_demo,
}
