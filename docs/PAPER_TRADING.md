# Paper Trading and Deployment Guide

Default and only enabled mode: **PAPER**. No order leaves the process.

## Components (`fdsb.trading.paper`)
| Component | Role |
|---|---|
| Tick source | `KiteTicker` (live WebSocket, needs credentials) or `fdsb.trading.replay` (recorded or synthetic ticks) |
| `BarBuilder` | ticks -> fixed-interval bars aligned to the session open (volume from cumulative-volume deltas) |
| Strategy runner | `strategy_signal()` is the same decision path as the backtester (parity tested) |
| `RiskManager` | pre-trade checks and kill switch |
| `PaperBroker` | simulated fills: latency, 5-level depth consumption, partial fills, limit/stop orders, Zerodha charges |
| Position / P&L tracker | cash, position, mark-to-market equity |
| Execution log | JSONL: bars, submissions, rejections, cancels, fills (decision and execution timestamps), errors, kill and feed events; run-local order ids; `log_wall_time=False` makes replay logs byte-reproducible |
| Error handling | exceptions are logged per tick; N consecutive failed decisions trip the kill switch |
| Reconnection / stale feed | `KiteTicker` reconnects with backoff and re-subscribes; its `on_status` callback is wired by `run_live`. A disconnect or an intra-session gap > `stale_feed_seconds` marks the feed stale, drops the partial bar spanning the gap and suspends strategy decisions until a complete post-gap bar exists (stops and kill switch stay active) |
| Session | ignores ticks outside 09:15-15:30 IST; flattens at `flatten_time` (default 15:20) |
| Kill switch | `kill()`, `kill_file`, loss limits, error count |

## Run the demo (synthetic ticks)
```powershell
.\.venv\Scripts\Activate.ps1
python -m fdsb paper          # -> reports/paper_trading_demo.md, reports/data/paper_trading_log.jsonl
```

## Run against live Kite data (still paper execution), once credentials exist
```python
import asyncio
from fdsb.brokers.kite.credentials import KiteCredentials
from fdsb.brokers.kite.ticker import KiteTicker
from fdsb.trading.paper import PaperTrader, PaperBroker, PaperConfig
from fdsb.trading.risk import RiskManager, RiskLimits
from fdsb.trading.costs import ZerodhaFuturesCharges
from fdsb.trading.strategy import MeanReversion
# contract from the instrument master (see KITE_SETUP.md)
pt = PaperTrader(MeanReversion(20, 1.5, allow_short=True),
                 PaperBroker(contract, ZerodhaFuturesCharges(), initial_cash=5_000_000),
                 RiskManager(RiskLimits(max_position_lots=2, max_daily_loss=25_000)),
                 PaperConfig(interval_minutes=5, log_path="paper_log.jsonl", kill_file="KILL"))
tk = KiteTicker(KiteCredentials.from_env(), on_ticks=None)
async def main():
    task = asyncio.create_task(pt.run_live(tk, {contract.instrument_id: contract.symbol}))
    await tk.connected.wait()
    await tk.subscribe([contract.instrument_id], "full")
    await task
asyncio.run(main())
```
Create a file named `KILL` in the working directory to stop new risk and flatten.

## Differences from the backtester (by design)
* Sizing is fixed `lots` (no volatility targeting).
* Strategy history is truncated to `history_bars` (500), so EWMA indicators differ slightly
  from a full-history backtest.
* The first tick of a session (or after a reset) adds no volume.
* Kite exchange timestamps have 1-second resolution, so with real ticks the effective order
  latency is at least until the next timestamp second.
* The previous session's last bar completes on the next session's first tick.

## Why live trading stays disabled
* `PaperTrader(config.mode=LIVE)` raises `LiveTradingDisabled`.
* `KiteLiveBroker` raises `LiveTradingDisabled` unless all three hold: `allow_live=True` in
  code, `FDSB_TRADING_MODE=LIVE`, and `FDSB_LIVE_CONFIRM=I_UNDERSTAND_REAL_MONEY`.
* No code path wires `KiteLiveBroker` into the paper trader.

## Before any live deployment (not done, requires your decision)
1. Run weeks of paper trading on live Kite data and compare paper fills with real quotes.
2. Calibrate slippage and latency from those logs.
3. Replace the flat margin assumption with Kite's margin API.
4. Add order reconciliation against `GET /orders` and Kite order postbacks.
5. Get a code review of the live path, then explicit sign-off.
