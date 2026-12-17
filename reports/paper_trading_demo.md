# Paper Trading Demo (synthetic ticks)

**Data class: SYNTHETIC.** Ticks come from `fdsb.trading.replay.synthetic_kite_ticks` (documented generator, Kite 'full'-mode shape with 5-level depth). They exercise the paper-trading path without broker credentials and say nothing about NIFTY behaviour. Mode: **PAPER** - no order leaves the process; live execution is disabled.

| Field | Value |
|---|---|
| Instrument | NIFTY-PROXY (NIFTY economics: lot 65, tick 0.05) |
| Exchange | NFO (simulated) |
| Date range | 2026-03-02 09:15:00.103202830+05:30 to 2026-03-03 15:29:59.801391030+05:30 (111,077 ticks) |
| Data source | synthetic generator, seed 2026 |
| Data class | **SYNTHETIC** |
| Strategy | mean_reversion (lookback 20, entry z 1.5, long/short), 5-minute bars |
| Execution | PaperBroker: 50 ms latency, takes displayed depth (5 levels), partial fills carry over |
| Fees | Zerodha futures charges (2026-12-17) |
| Limitations | synthetic prices; one strategy; two sessions |



## Summary

|  | value |
|---|---|
| mode | PAPER |
| equity | 4989774.886435164 |
| position_lots | 0.0 |
| fills | 20 |
| killed | None |
| rejections | {} |
| log_events | 189 |


## Execution log (first fills)

Times in IST. latency_ms = decision (bar-closing tick) to fill; ticks arrive about twice a second, so realised latency exceeds the 50 ms order latency.

| fill # | side | lots | price | fees | tag | ts_decision | ts_exec | latency_ms |
|---|---|---|---|---|---|---|---|---|
| 1 | SELL | 1.000 | 25005.350 | 873.291 | entry | 2026-03-02 11:15:00.139 | 2026-03-02 11:15:00.735 | 595.793 |
| 2 | BUY | 1.000 | 25003.700 | 93.120 | exit | 2026-03-02 12:00:03.296 | 2026-03-02 12:00:04.233 | 937.485 |
| 3 | SELL | 1.000 | 25008.350 | 873.393 | entry | 2026-03-02 12:25:00.333 | 2026-03-02 12:25:00.575 | 241.849 |
| 4 | BUY | 1.000 | 25006.000 | 93.126 | exit | 2026-03-02 13:05:01.292 | 2026-03-02 13:05:02.183 | 890.970 |
| 5 | SELL | 1.000 | 25009.900 | 873.446 | entry | 2026-03-02 14:05:01.591 | 2026-03-02 14:05:02.504 | 912.543 |
| 6 | BUY | 1.000 | 25014.650 | 93.150 | stop | 2026-03-02 14:36:36.742 | 2026-03-02 14:36:36.999 | 257.433 |
| 7 | SELL | 1.000 | 25012.650 | 873.539 | entry | 2026-03-02 14:40:00.361 | 2026-03-02 14:40:00.571 | 210.094 |
| 8 | BUY | 1.000 | 25018.050 | 93.160 | stop | 2026-03-02 15:18:43.880 | 2026-03-02 15:18:44.019 | 138.577 |
| 9 | SELL | 1.000 | 25014.600 | 873.605 | entry | 2026-03-03 09:15:00.286 | 2026-03-03 09:15:00.378 | 91.719 |
| 10 | BUY | 1.000 | 25014.550 | 93.150 | exit | 2026-03-03 09:50:00.406 | 2026-03-03 09:50:00.473 | 67.879 |

Full JSONL log: `reports/data/paper_trading_log.jsonl` (189 events: bar 149, order_submitted 20, fill 20).
