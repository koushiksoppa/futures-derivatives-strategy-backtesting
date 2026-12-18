# Testing Guide (Windows PowerShell)

```powershell
cd futures-derivatives-strategy-backtesting      # your clone of the repository
.\.venv\Scripts\Activate.ps1
pip install -r requirements-databento.txt      # optional, AFTER pip install -e . : enables 4 Databento tests
python scripts\fetch_databento_samples.py      # public Apache-2.0 samples -> git-ignored folder
pytest -q                                      # full suite
pytest -q -W default                           # same, showing warnings
pytest tests\test_kite.py -v                   # one area
```

## Test files
| File | Area |
|---|---|
| `test_fdsb.py` | daily engine accounting, negative prices, signal causality, Black-76 vs finite differences, rolls, tick generator |
| `test_tick_engine.py` | event validation (timestamps, duplicates, invalid quotes), no-look-ahead fills, market/limit/partial fills, latency, slippage/fees, L3 book semantics, features, Parquet/DuckDB |
| `test_simulation.py` | Monte Carlo reproducibility, bootstrap sampling, drawdowns, risk of ruin vs closed form, metric correctness |
| `test_databento.py` | DBN mapping (hand-built + public fixtures), symbology, F_LAST gating, CLEAR, STATUS halts, stale/snapshot books, sessions/DST, registry, storage separation |
| `test_trading_core.py` | review regressions (reversal under latency, previous-bar participation cap, midnight-crossing session, CME VWAP anchor, open-trade marking), candle validation, Zerodha charges (exact), risk limits and kill switch, orders, strategy causality and data requirements, candle backtester execution (fills, slippage, latency, partial fills, stops, flatten, roll, kill), train-only parameter selection |
| `test_events_core.py` | data classes and granularity labels (no candle granularity, Kite = depth_snapshot only), provenance rules, contract identity and keys (CE/PE, strikes, futures, index), dated token reuse, multi-contract labelling, tamper / mixing detection, labelled frames give identical `TickBacktester` results, raw store (byte-exact, read-only, idempotent, conflict, tamper detection), adapter ingestion, CME calendar = existing sessions |
| `test_golden_tick_engine.py` | bit-for-bit regression of six `TickBacktester` scenarios captured before any refactor (`python tests/test_golden_tick_engine.py --update` only on purpose) |
| `test_dependency_isolation.py` | core, pipelines and CLI import and run with `requests` / `websockets` blocked; event core, risk, volatility and simulation never load `fdsb.brokers` / `fdsb.india`; the `risk` command is registered outside `all` |
| `test_india_calendar_contracts.py` | NSE calendar (IST trade dates, phases, weekends, holidays, special sessions, effective-dated hours, pre-open rejected, trading days, registry, holiday CSV), contract master (CE/PE/FUT/index identity, unsupported rows skipped, dated lot size without look-ahead, token reuse by date, expiries, inferred vs authoritative monthly classification, option chains, explicit underlying aliases keeping native names) |
| `test_event_store_quality.py` | event store (partitions by class / exchange / dataset / trade date / underlying, CME vs NSE trade dates, chronological multi-contract reads, contract filters, write modes, class separation, planted-file detection, DuckDB), quality report on planted defects (duplicates, ordering, crossed book, capture-before-exchange time, out-of-session, missing day, in-session gaps, stale trade, sequence jumps / regressions), holiday handling, gate, snapshot note, CME events |
| `test_nse_hist.py` | NSE F&O order / trade adapter: specification jiffy example, field lists vs the spec, file names; **genuine NSE sample** (600,000 records: complete parse, field values, signed spread prices, stop / market rules, monotonic times, contract keys, trade ids, the 03:00-10:31 IST time-window finding, duplicate records, event-store round trip; skipped without `scripts/fetch_nse_samples.py`); synthetic full / trim / derived layouts, date-window and variant checks, 18 malformed-record rules (raise and report modes), framing errors, Limit Price Indicator FAQ rule, American options, aliases, padding forms, trigger MD5 / size, lots and exact timestamps |
| `test_adapters.py` | Databento wrapper equals the legacy loader bit-for-bit (mbo, mbp-10, trades; needs the public samples), definition-based contract identity and refusals; vendor CSV (explicit schema, text / epoch timestamps, event and aggressor maps, price divisor, dated registry resolution, schema validation incl. candle refusal, raise / report modes, from_json); Kite snapshots (5-level depth with order counts, exchange vs capture time, heartbeats and modes counted, never labelled as ticks, malformed frames, sequence, unknown tokens) |
| `test_replay.py` | chronological merge with deterministic ties and priorities, result independent of chunk size (seeded), laziness, out-of-order and non-positive timestamps (raise / report, across chunk boundaries), per-contract sequence regressions, empty sources, option-chain replay from the event store |
| `test_nse_book.py` | NSE book reconstruction: book build, aggressive entry + fill at one jiffy without an emitted cross, IOC / market / stop orders, both modify-quantity readings, combination orders, per-contract order numbers, anomaly counts, ambiguous aggressor, crossed-book flag, strict / common window, labels and provenance (fixture vs reconstructed), seeded random stream identical to the reference `L3Book`; **genuine NSE sample** under both readings (counts, 0 crossed books, 100% passive-price check, aggressor split, store round trip) |
| `test_execution.py` | multi-instrument engine: identical fills / states / fees / P&L to `TickBacktester` on one contract (taker, maker, latency + slippage + thin book, halt + clear, stale), futures and CE / PE options with their own books and lot sizes, cross-instrument isolation, streamed replay = merged frame, partial fills, slippage per contract tick, `NO_LIQUIDITY`, latency, resting limits, cancels, IOC, stale / halted / off-tick / non-integer / position-limit rejections, unknown-aggressor modes, experimental stops, custom fee models and round trips, input refusals (currency, order, snapshots, order-level, mixed classes, candles), default quality gate, NSE modify-quantity requirement, determinism and per-contract random streams; **genuine NSE sample** through reconstruction into execution |
| `test_options_strategies.py` | all 14 builders and their validation; max profit / loss and breakevens against hand calculations at two position sizes; payoffs, leg payoffs, gross payoff, multi-expiry refusal and Black-76 calendar values; combined Greeks against finite differences, sign symmetry, lot-size scaling, expiry Greeks, put-call parity; scenario grids against independent revaluation, exposure, margin approximation; cash / physical / American settlement and missing inputs; charge schedule; execution on synthetic books - every policy, partial and stale-rejected legs, limit offsets, timeouts, expired / unconfigured / lot-mismatched contracts, closing actual fills, multiple expiries, costs, slippage, isolation, determinism, settlement after a backtest |
| `test_leg_value.py` | the single leg valuation function: equal to Black-76 (with discounting), to T5 theoretical P&L per leg, to T5 Greeks by finite differences across lot sizes and multipliers, to cash settlement at expiry; futures legs; invalid volatility refused |
| `test_accounting.py` | average-cost ledger by hand; reconciliation of engine runs (futures and options with different lot sizes, partial fills, position flips, flat portfolios, a long synthetic run); missing marks fail; T5 strategy cash flows equal the ledger |
| `test_paths.py` | GBM moments, correlation and E[S_T] against exact values; singular PSD and indefinite correlation; chunk-independent seeding; antithetic exactness; P / Q measure refusals and required drift source; memory guard; reducers; historical bootstrap (joint rows, block types, vectorised stationary indices identical to the loop); calibration and its drift standard error; convergence helpers |
| `test_mc_pricing.py` | risk-neutral MC within 4 standard errors of Black-76, put-call parity on common paths, antithetic variance reduction, standard error ~ 1/sqrt(n), MC strategy value equal to the T5 Black-76 value within its standard error, P-measure paths refused |
| `test_volatility.py` | Hull's EWMA and GARCH(1,1) worked examples, GARCH forecast formula vs iteration, log-likelihood equal to the direct sum, parameter recovery on simulated data, lower-bound / Hessian / near-integrated warnings on i.i.d. and regime-break data, causality of EWMA and rolling forecasts, forecast evaluation metrics, a real ES fit |
| `test_var.py` | Hull's $1,471,300 10-day VaR, normal ES multiples, Student-t vs simulation, historical VaR equal to `metrics.value_at_risk`, order statistics, snapshot valuation equal to T5 and to T4 engine equity, refusal of unreconciled runs, MC VaR vs the exact log-normal quantile, delta-normal labelling, Kupiec published regions, Christoffersen by hand |
| `test_stress_tail.py` | zero and linear shocks, unshocked underlyings reported, stress grid equal to T5 `scenario_pnl`, vol / time / combined shocks, historical scenarios compounded from observed returns (and on the real ES data), tail report, Hill estimator on Pareto data, drawdown distribution, path drawdown reducer equal to direct revaluation |
| `test_input_validation.py` | NaN, +inf and -inf (and malformed types / ranges) rejected by `PathSpec` and the correlation check, `simulate_bootstrap`, `fit_garch` and its starting values, `garch_variance` / `garch_loglik` / `garch_forecast` / `simulate_garch`, `parametric_var`, `scale_horizon` and `Scenario`; valid inputs and existing behaviour (NaN rows dropped by the bootstrap, -inf log-likelihood for finite invalid parameters, P&L estimators ignoring non-finite observations) preserved |
| `test_india.py` | Kite instrument dump (dated snapshots, lot-size change), expiry-aware selection and roll schedule, NSE sessions, Kite candle normalisation, contract series back-adjustment |
| `test_kite.py` | review regressions (no retry of order calls, continuous only for day, consumer errors isolated, malformed packets skipped, reconnect cap, status callbacks), credentials masking, REST headers / chunking / errors / retries / rate limit / checksum (mocked HTTP), WebSocket binary parsing (byte-packed fixtures), reconnect / backoff / re-subscribe / stale detection (fake WebSocket), live-broker guard, order mapping |
| `test_paper.py` | review regressions (disconnect / gap suspends decisions, reproducible replay log), bar builder, paper broker latency / depth / partial / limit / stop, LIVE refused, session filter, flatten, kill file, daily-loss kill, error kill, JSONL log, paper-vs-backtest decision parity |

## Fixtures
* **Hand-built:** small frames with known answers (all files). Kite instrument dumps in
  `test_india.py` are hand-built in the documented column layout, not Zerodha data.
* **Public Databento samples:** fetched by script, never committed. Tests skip with an
  instruction if they are absent.
* **Synthetic:** the generator in `fdsb.microstructure.ticks` (labelled).
* **Real public snapshot:** `data/raw/yahoo/IDX_NSEI_1d.csv`, used by one test that skips if
  it is absent.

## End-to-end runs
```powershell
python -m fdsb all        # every pipeline, ~15 minutes, writes reports/*.md
python -m fdsb india      # NIFTY / ES candle strategies (~20 s)
python -m fdsb paper      # paper-trading demo (~20 s)
python -m fdsb risk       # risk engine report (~15 s; not part of `all`)
python scriptsenchmark_risk.py --quick
```

## Fresh-environment check
```powershell
python -m venv $env:TEMP\fdsb_check ; & "$env:TEMP\fdsb_check\Scripts\Activate.ps1"
pip install -r requirements-lock.txt ; pip install -e . --no-deps
pytest -q
```
