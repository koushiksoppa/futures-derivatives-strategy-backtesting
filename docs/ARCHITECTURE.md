# Architecture

Market-specific adapters turn vendor/broker data into two common formats (tick events and
candles). A shared trading core (strategies, risk, orders, costs) runs on top. The same
strategy and risk objects are used by the backtesters and the paper trader; only the execution
venue changes.

```
                 US market (CME)                                   Indian market (NSE)
   ┌───────────────────────────────────┐            ┌────────────────────────────────────────┐
   │ Databento DBN files (licensed)    │            │ Kite Connect REST    Kite WebSocket    │
   │ mbp-10 trades mbo definition      │            │ instruments, OHLC+OI  ltp/quote/full   │
   │ statistics status                 │            │ (fdsb.brokers.kite.rest / .ticker)     │
   │ (fdsb.tick.databento)             │            │ Yahoo proxies (^NSEI, NIFTYBEES)       │
   └───────────────┬───────────────────┘            └──────────┬──────────────────┬──────────┘
                   │ symbology, F_LAST, CLEAR, STATUS,         │ instrument master │ normalize_tick
                   │ snapshot / stale flags, CME sessions      │ (dated), NSE      │ (5-level depth)
                   ▼                                           ▼ sessions, rolls   ▼
   ┌───────────────────────────────────┐            ┌────────────────────────┐ ┌──────────────────┐
   │ Tick events (fdsb.tick.schema)    │            │ Candles                 │ │ Live tick dicts  │
   │ QUOTE / TRADE / CLEAR / STATUS    │            │ (fdsb.trading.candles)  │ │ (same fields)    │
   │ + provenance, synthetic flag      │            │ OHLCV + OI + quality    │ └────────┬─────────┘
   └───────────────┬───────────────────┘            └──────────┬──────────────┘          │
     validate_events, flag_stale_quotes              validate_candles,                   │
     TickDataStore (Parquet, DuckDB)                 build_contract_series               │
                   ▼                                           ▼                         ▼
   ┌───────────────────────────────────┐    ┌──────────────────────────────────────────────────┐
   │ TickBacktester (fdsb.tick.engine) │    │ CandleBacktester            PaperTrader           │
   │ L1/L2 book, 5 timestamps, latency,│    │ (fdsb.trading.backtest)     (fdsb.trading.paper)  │
   │ market/limit, partial fills       │    │      │                            │               │
   └───────────────┬───────────────────┘    │      └──── BarStrategy ───────────┘               │
                   │                        │            RiskManager, Order, cost models          │
                   │                        │      fills: next-bar open       PaperBroker       │
                   │                        │                                 (KiteLiveBroker:  │
                   │                        │                                  disabled)        │
                   ▼                        └──────────────────────┬───────────────────────────┘
   ┌──────────────────────────────────────────────────────────────▼───────────────────────────┐
   │ Evaluation & risk: fdsb.trading.evaluation (train/validation/test), fdsb.analytics.metrics, │
   │ fdsb.simulation (Monte Carlo, block bootstrap, execution stress) -> reports/*.md + figures │
   └────────────────────────────────────────────────────────────────────────────────────────────┘
```

## Packages

| Package | Responsibility |
|---|---|
| `fdsb.contracts`, `fdsb.data`, `fdsb.engine`, `fdsb.strategies`, `fdsb.rolls` | original daily futures research (trend, spreads, rolls) on 19 CME/ICE-style contracts |
| `fdsb.options` | Black-76 pricing, Greeks, volatility-premium study |
| `fdsb.events` | market-independent historical event layer: data classes (actual / synthetic / fixture / reconstructed), granularity labels, exchange-independent contract identity (incl. CE/PE options), provenance, immutable raw store, provider-adapter interface, exchange calendars - see [EVENT_DATA.md](EVENT_DATA.md) |
| `fdsb.tick` | tick schema, validation, Databento loader, CME sessions/instruments, L3 book, event-driven tick engine |
| `fdsb.simulation` | trade-sequence Monte Carlo, block bootstrap, execution stress; P / Q path generation (GBM, historical bootstrap), calibration, MC pricing, validation and convergence (T6) |
| `fdsb.volatility` | historical, EWMA and GARCH(1,1) volatility, causal rolling forecasts and forecast evaluation (T6) |
| `fdsb.risk` | post-trade risk: accounting reconciliation, portfolio snapshots, VaR / ES, VaR backtests, stress tests, tail and drawdown analysis (T6) - see [RISK_ENGINE.md](RISK_ENGINE.md) |
| `fdsb.trading` | market-agnostic core: `FuturesContract`, candles, cost models, orders, risk, bar strategies, candle backtester, evaluation, paper trading, tick replay |
| `fdsb.india` | NSE instrument master (Kite dump), NSE sessions, Kite candles, per-contract series, Yahoo proxies |
| `fdsb.brokers.kite` | Kite Connect credentials, REST client, WebSocket ticker, guarded live broker (optional: `pip install -e ".[kite]"`; nothing else depends on it) |
| `fdsb.reporting`, `fdsb.pipelines*` | charts, markdown reports, CLI pipelines |

## Design rules
* **One decision path.** `BarStrategy.prepare` / `on_bar` produce signals. The candle
  backtester and the paper trader turn signals into orders the same way (tested for parity).
* **Separation of concerns.** Strategies never size, risk-check or execute. The risk manager
  sees every order before any broker does. Market-data adapters never trade.
* **Data classes never mix.** Every row carries `synthetic`. Stores, backtesters and the
  paper trader reject mixed inputs.
* **Specifications come from metadata.** Lot size, tick size and expiry come from Databento
  definitions or the Kite instrument dump (dated). Proxy backtests state their assumed
  economics.
* **Live trading is off.** `KiteLiveBroker` refuses construction unless three independent
  switches are set. The paper trader cannot run in LIVE mode.
