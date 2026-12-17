# Tick-by-Tick Event-Driven Backtest

> **Data classification: SYNTHETIC.** All events below come from the documented generator (`fdsb.microstructure.ticks.generate_ticks`, seed 2026) converted to the standard MBP-5 schema and labelled `synthetic=True`. The generator plants an order-flow signal, so any edge here exists by construction; the purpose is to verify the engine, the features and the research workflow. No real exchange tick data is used or distributed.


## Data

4 sessions x 2 h, 596,341 events after validation, stored as zstd Parquet and queried with DuckDB:

| event_type | events | first_ns |
|---|---|---|
| QUOTE | 426109 | 1772443800001674198 |
| TRADE | 170232 | 1772443800033024905 |

Validation of the clean generated stream:

|  | clean stream | with injected defects |
|---|---|---|
| rows_in | 596,341 | 20,105 |
| rows_out | 596,341 | 20,000 |
| out_of_order | 0 | 58 |
| duplicates | 0 | 80 |
| crossed_quotes | 0 | 25 |
| locked_quotes | 0 | 0 |
| nonpositive_prices | 0 | 0 |
| negative_sizes | 0 | 0 |
| non_monotone_levels | 0 | 0 |
| invalid_trades | 0 | 0 |
| missing_top_of_book | 0 | 0 |
| one_sided_quotes | 0 | 0 |
| clear_events | 0 | 0 |
| status_events | 0 | 0 |
| snapshot_rows | 0 | 0 |
| bad_ts_recv_rows | 0 | 0 |
| maybe_bad_book_rows | 0 | 0 |
| venue_sequence_regressions | 0 | 0 |
| venue_sequence_jumps | 0 | 0 |
| max_gap_seconds | 79,200.041 | 0.314 |
| gaps_over_threshold | 3 | 0 |

Defects injected into a 20,000-event copy: 50 duplicated rows, 25 crossed quotes (bid above ask) and 30 copies of earlier rows appended at the end. The appended copies are out of order (they create the timestamp inversions counted above) and, being exact copies, are also removed as duplicates (50 + 30). After cleaning the copy returns to its original 20,000 rows. In the clean stream the only large gaps are the 3 overnight breaks between sessions.


## Microstructure features - out-of-sample predictive power

Spearman IC between each feature and the future mid-price change, sampled every 1 s, sessions after the first 25% of the sample (chronological split). t-stats use an overlap-adjusted effective sample size.

| feature | IC 1s | IC 5s | IC 10s | IC 30s | hit rate 10s | t-stat 10s |
|---|---|---|---|---|---|---|
| imbalance_depth | 0.200 | 0.236 | 0.189 | 0.109 | 57.32% | 8.960 |
| imbalance_l1 | 0.225 | 0.259 | 0.209 | 0.121 | 58.17% | 9.948 |
| microprice_edge | 0.219 | 0.254 | 0.205 | 0.118 | 58.17% | 9.743 |
| ofi | 0.159 | 0.171 | 0.129 | 0.069 | 55.52% | 6.019 |
| trade_flow_imb | 0.154 | 0.184 | 0.161 | 0.088 | 56.72% | 7.553 |


## Strategy: order-book imbalance (EWMA of L1 imbalance)

Parameters chosen on session 1 only (net P&L, taker, 1 ms latency): threshold 0.3, hold 10s. Sessions 2-4 are out of sample. Taker = market orders crossing the spread; maker = join the touch with a limit order (2 s timeout), exit with a market order. 1 ES contract, $2/contract/side.

![](figures/tick_engine_param_grid.png)

|  | taker | maker |
|---|---|---|
| events | 447265.000 | 447265.000 |
| orders | 2527.000 | 2914.000 |
| fills | 2527.000 | 1950.000 |
| contracts_traded | 2527.000 | 1950.000 |
| partial_fills | 0.000 | 0.000 |
| limit_fill_ratio | - | 50.28% |
| round_trips | 1263.000 | 975.000 |
| win_rate | 57.88% | 53.54% |
| profit_factor | 1.623 | 1.360 |
| avg_trade_pnl | 15.576 | 10.090 |
| fees | 5054.000 | 3900.000 |
| net_pnl | 19789.750 | 9837.500 |
| gross_pnl | 24843.750 | 13737.500 |
| final_position | 1.000 | 0.000 |

![](figures/tick_engine_equity.png)


## Latency sensitivity (taker, out of sample)

| order latency (ms) | round_trips | net_pnl | avg_trade_pnl | win_rate |
|---|---|---|---|---|
| 0 | 1263.000 | 19789.750 | 15.576 | 57.88% |
| 1 | 1263.000 | 19789.750 | 15.576 | 57.88% |
| 10 | 1262.000 | 19068.750 | 15.027 | 57.69% |
| 50 | 1256.000 | 17830.250 | 14.113 | 57.09% |
| 100 | 1251.000 | 16487.750 | 13.096 | 56.43% |
| 250 | 1225.000 | 14466.750 | 11.735 | 55.43% |
| 500 | 1193.000 | 12344.750 | 10.281 | 55.07% |
| 1000 | 1129.000 | 6138.250 | 5.400 | 52.61% |


## Order lifecycle timestamps (first fills, ns since epoch)

ts_event = market event that triggered the decision; ts_observe = + market-data latency; ts_submit = + decision latency; ts_arrival = + order latency; ts_exec = fill time. Fills always use the book as of ts_arrival.

| side | qty | price | liquidity | ts_event | ts_observe | ts_submit | ts_arrival | ts_exec |
|---|---|---|---|---|---|---|---|---|
| -1 | 1.000 | 4960.000 | TAKER | 1772530200017983518 | 1772530200017983518 | 1772530200017983518 | 1772530200018983518 | 1772530200018983518 |
| 1 | 1.000 | 4959.750 | TAKER | 1772530210040986178 | 1772530210040986178 | 1772530210040986178 | 1772530210041986178 | 1772530210041986178 |
| -1 | 1.000 | 4958.750 | TAKER | 1772530211054919653 | 1772530211054919653 | 1772530211054919653 | 1772530211055919653 | 1772530211055919653 |
| 1 | 1.000 | 4957.000 | TAKER | 1772530221060684356 | 1772530221060684356 | 1772530221060684356 | 1772530221061684356 | 1772530221061684356 |
| 1 | 1.000 | 4957.250 | TAKER | 1772530222811978536 | 1772530222811978536 | 1772530222811978536 | 1772530222812978536 | 1772530222812978536 |
| -1 | 1.000 | 4956.750 | TAKER | 1772530232831446564 | 1772530232831446564 | 1772530232831446564 | 1772530232832446564 | 1772530232832446564 |
