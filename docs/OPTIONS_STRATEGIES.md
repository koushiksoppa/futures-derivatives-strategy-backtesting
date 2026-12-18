# Multi-leg options strategies (`fdsb.options`)

Building, analysing and executing multi-leg option strategies. Analytics are **theoretical**
(intrinsic value at expiry, Black-76 before expiry) and labelled as such; **execution P&L** comes
only from fills in the multi-instrument engine ([EXECUTION_ENGINE.md](EXECUTION_ENGINE.md)).

## Architecture

```
strategy.py    OptionLeg / OptionStrategy + 14 builders          (what to trade)
payoff.py      expiry payoff, breakevens, max P/L, Black-76 P&L    (theoretical)
risk.py        combined Greeks, scenarios, exposure, margin approx (theoretical)
costs.py       OptionChargeSchedule - configurable, no built-in rates
settlement.py  expiry settlement from explicit contract terms
execution.py   MultiLegExecutor + ScheduledStrategyRunner          (actual fills, T4 engine)
```

## Legs and strategies

`OptionLeg(contract, side, lots, lot_size, multiplier, premium, label)` - one listed contract
(`ContractId`: exchange, underlying, expiry, strike, CE / PE), bought (+1) or sold (-1). Signed
size in value units = `side * lots * lot_size * multiplier`. Lot size and multiplier come from
the dated contract master / exchange specification; `premium` is the per-unit entry price (a
quote or an actual fill) and stays `None` until known.

`OptionStrategy(name, legs)` - legs on one underlying; each contract at most once; legs may have
different expiries.

| Builder | Legs |
|---|---|
| `long_call`, `short_call`, `long_put`, `short_put` | one option |
| `bull_call_spread(lower, upper)` | +C(lower) -C(upper) |
| `bear_call_spread(lower, upper)` | -C(lower) +C(upper) |
| `bull_put_spread(lower, upper)` | +P(lower) -P(upper) |
| `bear_put_spread(lower, upper)` | -P(lower) +P(upper) |
| `long_straddle(k)`, `short_straddle(k)` | +-C(k) +-P(k) |
| `long_strangle(kp, kc)`, `short_strangle(kp, kc)` | +-P(kp) +-C(kc), kp < kc |
| `iron_condor(kp1, kp2, kc1, kc2)` | +P(kp1) -P(kp2) -C(kc1) +C(kc2) (short condor, credit) |
| `butterfly(k1, k2, k3, option_type, side)` | side x (+1, -2, +1), calls or puts; unequal wings flagged |
| `custom(name, legs)` | anything else (calendars, ratios, ...) |

Every builder takes the underlying, expiry, strikes, `lots`, `lot_size`, `multiplier`,
`exchange`, `segment` and `premiums` (by leg label). Strike order is validated.

```python
from fdsb.options import strategy as st
from fdsb.options.payoff import summarize, plot_payoff
from fdsb.options.risk import strategy_greeks, approximate_margin

condor = st.iron_condor("NIFTY", "2026-12-29", 25800, 25900, 26100, 26200, lots=2, lot_size=65,
                        premiums={"long put": 20, "short put": 45, "short call": 45, "long call": 20})
s = summarize(condor)          # net_premium -6500 (credit), max_profit 6500, max_loss -6500,
                               # breakevens (25850, 26150)
g = strategy_greeks(condor, F=26000, T=10 / 365, sigma=0.15)
# TOTAL: delta 0.04, gamma -0.01, theta_day 116.97, vega_point -155.96
approximate_margin(condor, 26000, 10 / 365, 0.15, price_scan=0.08, vol_scan=0.04)
# {'margin': ..., 'label': 'APPROXIMATION - scenario scan, not exchange SPAN / exposure margin', ...}
fig = plot_payoff(condor, range(25600, 26401, 10), T=10 / 365, sigma=0.15)   # P&L diagram
```

## Payoff and P&L (theoretical)

* `payoff_at_expiry`, `leg_payoffs` - strategy and leg P&L at expiry over a price range
  (`include_premium=False` for the gross payoff).
* `summarize` - net premium (debit positive), **exact** max profit / max loss (with `inf` when
  unbounded) and breakevens: the expiry payoff is piecewise linear with kinks only at strikes,
  so it is evaluated at 0 and every strike and the slope above the highest strike decides
  unboundedness. Defined only when all option legs share one expiry (`MultiExpiryError`
  otherwise).
* `theoretical_pnl` - Black-76 P&L per leg and total before expiry; `T` and `sigma` may differ by
  expiry, so calendars are valued consistently. The underlying price is the futures / forward
  price of each leg's expiry.
* `plot_payoff` - profit / loss diagram with the expiry payoff, the Black-76 curve and
  breakevens, titled as theoretical.

## Greeks and risk (theoretical)

`strategy_greeks` returns per-leg and `TOTAL` Greeks, each leg's Black-76 Greeks multiplied by
its signed size:

| Column | Meaning |
|---|---|
| `delta` | value change per 1 point of the underlying |
| `delta_units` | equivalent underlying quantity |
| `gamma` | change of `delta` per point |
| `theta_year` / `theta_day` | value change per year / per calendar day of decay |
| `vega` / `vega_point` | per 1.00 / per 1 point of volatility |
| `rho` / `rho_pct` | per 1.00 / per 1 % of the rate |

At or after expiry an option's delta is its intrinsic slope (0.5 exactly at the strike) and the
other Greeks are 0. `scenario_pnl` revalues the strategy on a price-move x vol-move grid
(optionally days forward), against entry premiums or current value. `exposure` reports delta
notional, gamma, vega, theta and gross / short-option notional. `approximate_margin` is the worst
scenario-scan loss plus an optional percentage of short-option notional - an **approximation**;
NSE SPAN parameters and exposure margins are not implemented, and every scan parameter is an
input.

## Execution

`MultiLegExecutor(specs, policy, order_type, limit_offset_ticks, tif, timeout_ns)` sends each leg
as its own order through `MultiInstrumentBacktester`; each leg is matched by its own contract's
book and fills at its own time and price. Simultaneous fills are never assumed.

| Policy | Behaviour |
|---|---|
| `simultaneous` | all legs sent at once |
| `sequential` | legging: next leg only after the previous one filled completely; stops at the first leg that does not |
| `all_or_unwind` | all legs IOC; an incomplete entry is reversed with market orders (costs included) |

Strategy states: `COMPLETE` (every leg fully filled - the only state treated as filled),
`PARTIAL`, `FAILED`, `UNWOUND`, `UNWIND_INCOMPLETE`, `WORKING`. Per leg: target and filled lots,
average fill price, mid at sending and slippage per unit, fees, status and the reasons (engine
rejection codes such as `STALE_BOOK`, `NO_LIQUIDITY`, `EXPIRED`, timeouts). `net_position()`,
`executed_strategy()` (what is actually held, at fill prices) and `cash_flow()` come from fills.

Before sending, the whole strategy is refused (no orders) if a leg's contract is not configured,
its lot size / multiplier differ from the engine's `InstrumentSpec`, the contract has expired
(trade date from the exchange calendar after the contract's expiry), or its book is not tradable.
`ScheduledStrategyRunner` opens strategies at given times and closes what was actually filled.
Costs are the engine's: per-lot fees or any cost callable such as `OptionChargeSchedule`
(brokerage per order, sell-premium tax, exchange and regulatory charges, stamp duty, GST - all
rates supplied with `as_of` and `source`).

## Expiry and settlement

Expiry dates come from the contracts (contract master), never from weekday rules; lot sizes from
the instrument specification. `settle_at_expiry(positions, sizes, terms, settlement_prices, on)`
needs, per contract, explicit `SettlementTerms` (exercise style, cash or physical, what the
settlement price is, and the source of these terms) and a final settlement price from exchange
data.

| Contract | Handling |
|---|---|
| cash-settled European (e.g. index options) | settled at `units * intrinsic(final settlement price)`; optional tax on long exercised value |
| physically settled (e.g. NSE stock options) | **not implemented** - listed as unsettled with the reason |
| American exercise | early exercise not modelled; settled at expiry only on request, and flagged |
| missing terms or settlement price | listed as unsettled, never guessed |

## Validation

* All 14 builders x two position sizes: max profit, max loss and breakevens against hand
  calculations; payoffs at chosen prices; leg payoffs sum to the total.
* Combined Greeks against finite differences of the strategy value (delta, gamma, vega, theta,
  rho), sign symmetry long / short, lot-size scaling, expiry behaviour, Black-76 put-call parity.
* Scenario grids against independent Black-76 revaluation, multi-expiry calendars, settlement
  (cash, physical refused, American, missing inputs), the charge schedule.
* Execution on synthetic books: every policy, partial legs, stale-book rejections, limit offsets,
  timeouts, expired / unconfigured / mismatched contracts, closing actual fills, costs and
  slippage, isolation from other contracts, determinism, settlement after a backtest.

## Performance (synthetic, this machine; `python scripts/benchmark_options.py`)

| Task | Time |
|---|---|
| payoff summary (max P/L, breakevens), 1-4 legs | 0.08-0.18 ms |
| combined Greeks, 4 legs | 2.7 ms |
| scenario grid 7 x 3, 4 legs | 0.5 ms |
| approximate margin, 4 legs | 4.2 ms |
| backtest: 20 iron condors (80 legs) on a 168-contract chain, 33,600 events | 1.7 s (~20,000 events/s), all 20 complete |

## Limitations

* Pricing is Black-76 on the futures / forward price with a flat volatility per expiry input; no
  volatility surface or dividends model. Theoretical values are for analysis, never fills.
* No exchange margin (SPAN) model - the margin estimate is a labelled approximation.
* Physical settlement and early exercise are not implemented.
* No native exchange combination / spread orders: legs are separate orders, so legging risk is
  real and reported.
* Indian options charges must be supplied as a schedule; none are built in.
* No licensed option quotes have been run through the strategies; results on synthetic or
  sample data demonstrate the mechanics only.
