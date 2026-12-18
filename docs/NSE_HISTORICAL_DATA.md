# NSE historical F&O order and trade data (`fdsb.india.nse_hist`)

Adapter for NSE Data & Analytics' *Historical Order & Trade* product, F&O
segment. It parses licensed files a subscriber receives; it does not download,
buy or subscribe to anything.

## Sources used

| Document / file | Where | SHA-256 |
|---|---|---|
| NSE Historical Data - Order and Trade Specification **v1.19** (03 Aug 2026, 85 pp) | nsearchives.nseindia.com, linked from the NSE historical-data subscription page | `8521521d...` (Sep-2026 upload) |
| Same document v1.15 (15 Sep 2025) and layout v1.13 (16 Jun 2025) | nsearchives.nseindia.com | read for history only |
| **Sample Files for F&O Order & Trade Data** (`Sample_FOsegment.zip`, 9,267,715 bytes) | same page; fetched by `scripts/fetch_nse_samples.py` | `9d3eb704...2f85` (pinned) |

The sample holds `FAO_Orders_DDMMYYYY_XX.txt` (300,000 records x 113 bytes)
and `FAO_Trades_DDMMYYYY_XX.txt` (300,000 x 125 bytes), full version,
uncompressed, trade date 10 Apr 2024. It is stored in the git-ignored
`tests/fixtures/nse/` and never committed.

## Supported formats

| Layout | Record | Valid for trade dates | Basis | Tested on |
|---|---|---|---|---|
| Orders, full | 112 bytes | from 01-Feb-2022 | documented s3.1.3 | **genuine sample** (300,000 records) + synthetic |
| Trades, full | 124 bytes | from 07-Sep-2020 | documented s3.1.4 | **genuine sample** (300,000 records) + synthetic |
| Orders, trim | 91 bytes | from 18-May-2026 | documented s2.1.3 | synthetic only |
| Trades, trim | 103 bytes | from 18-May-2026 | documented s2.1.4 | synthetic only |
| Orders, full (old) | 111 bytes | before 01-Feb-2022 | **derived** (s5.1: Limit Price Indicator, the last field, added) | synthetic only; opt-in |
| Trades, full (old) | 123 bytes | before 07-Sep-2020 | **derived** (s5.1: trade number grew to 17 digits) | synthetic only; opt-in |

* File names: `FAO_Orders|Trades[_T]_DDMMYYYY[_nn].DAT[.gz]` (split into
  streams from 02-Nov-2020; `_T` = trim). Names without a date (e.g. the
  sample) need `trade_date=`, `file_kind=` and `variant=`.
* gzip and plain files; trigger files (`.trg`: MD5 and / or byte size) are
  verified when present and can be required.
* Derived layouts are refused unless `allow_derived_layouts=True`.

## Unsupported

* CM, CD and COM segments (different layouts; not part of the F&O scope).
* Any record length or date / layout combination not listed above - refused
  with the list of known layouts.
* Snapshot products (Level 1 / 1-minute / 5-minute snapshots) and the
  real-time tick-by-tick feed - separate NSE specifications not read here.

## Conversions

* **Timestamps**: jiffies (1/65,536 s) since the s4 epoch constant
  315,513,000 s = 1980-01-01 00:00 **IST**. The table labels the constant
  "GMT", but its own worked example (91200611817221 -> 05-02-2024
  09:04:58.090 GMT / 14:34:58.090 IST) only reproduces with this value; the
  test suite checks that example. Conversion is exact integer arithmetic
  (resolution 15,258.79 ns).
* **Prices**: paise -> rupees (/100). Orders carry a signed price: Limit
  Price Indicator `N` = negative (in the sample only on spread orders);
  blank or other values are treated as `Y` per FAQ 7.1 Q3, counted, and the
  raw value is kept.
* **Quantities**: lots (contracts), s5.5. Shares = lots x dated lot size from
  the contract master.
* **Contracts**: `FUTIDX/FUTSTK` -> `NSE:NFO:<symbol>:FUT:<expiry>`,
  `OPTIDX/OPTSTK` -> `NSE:NFO:<symbol>:OPT:<expiry>:<strike>:CE|PE`;
  American codes `CA/PA` map to CE/PE with `exercise_style = american`.
  Symbols go through explicit `UnderlyingAliases`; the native spelling is kept
  in `native_symbol`.

## Validation (every record)

Fixed length and LF terminator (no CR, no partial last record); segment
`FAOb`; record indicator `RM`/`PO`; all numeric fields digits; documented
codes for side, activity, instrument, option type, flags, spread type, algo
and client flags; DDMMMYYYY expiry; futures FF with strike 0, options with a
positive strike; stop-loss orders with (and only they with) a trigger
price; market orders with limit price 0; positive order / trade numbers,
prices and quantities; every timestamp on the file's IST trade date.
`errors="raise"` rejects the file; `errors="report"` drops and lists each bad
record by rule and record number.

## Findings on the genuine sample

* All 600,000 records parse with the documented offsets; zero rule
  violations.
* Blanks are the **literal letter `b`** (`FAOb`, `bbbHDFCAMC`), exactly as the
  specification prints them. The adapter accepts `b` or a space and reports
  which it saw.
* Expiry months are mixed case (`25Apr2024`), not upper case as in the
  specification example.
* With the documented epoch the records fall between **03:00 and 10:31 IST**
  on 10-Apr-2024 - outside the 09:15-15:30 session. The sample includes NSE
  test symbol `151NSETEST` with a 2036 expiry, so it appears to be
  time-shifted or taken from a test environment. The adapter does not
  "correct" this; the quality report shows the rows as out of session.
* 19 order records are exact repeats of another record. They are kept (they
  are distinct messages in file order) and visible to analysis.
* 160,157 orders carry a non-zero disclosed quantity although the FAQ says
  disclosed quantity does not apply to F&O. Kept as delivered.
* Every order's first message is an entry, so per-contract books can be
  rebuilt from empty (see "Order-book reconstruction").
* Trades give buy and sell order numbers but no aggressor flag
  (`aggressor = 0`).

## Order-book reconstruction

`fdsb.india.nse_book.reconstruct_book(orders, trades, modify_quantity)` replays order
messages and trades together (orders first at equal jiffies), keeps one L3 book per
contract and emits a price-level snapshot (5 levels with order counts) per contract after
every timestamp at which its book changed, plus each trade with an inferred aggressor.
Output is labelled `l1_tick`, class `reconstructed` (or `fixture` from fixture inputs),
with the parents' raw-file SHA-256s as provenance.

Semantics measured on the genuine sample (common window: 300,000 order messages, 1,499
trades - the order sample ends earlier than the trade sample):

| Question | Finding | Rule |
|---|---|---|
| Do fills appear in the order file? | No: fully filled orders get no further message | fills are applied from the trades file |
| Are order numbers unique? | Per contract only: 5,414 combination orders reuse one number across legs | key = (contract, order number) |
| Combination (spread / 2-leg / 3-leg) orders | 23,961 messages; 99 trades involve them | kept out of the outright book; their fills reduce only the outright side |
| IOC orders | entry, then a cancel of the unfilled rest | rest until the cancel |
| Market orders | limit price 0 | never rest |
| Stop-loss orders | 244 entries; 1 later message without the stop flag | rest only after activation (low evidence) |
| Aggressor | one side has an order message at the trade jiffy in 98.9% of trades, neither never | that side; otherwise 0 with the reason |
| Price check | the passive order sits at the trade price in **100%** of checkable trades | (validation) |
| Crossed books after a timestamp | **0** of 231,799 snapshots | flagged and counted if they occur |

**Modify quantity is ambiguous** and must be chosen (`modify_quantity="total"` or
`"remaining"`). The specification does not define it. On the sample, `"remaining"` gives
no quantity anomalies, while `"total"` gives 5 (3 modifies that would leave nothing open,
2 fills beyond the entered size). Everything else is identical. The sample is small for this
question (few modifies after partial fills), so this should be re-checked on licensed data
before relying on either reading.

Counted, never repaired (both readings): 53 duplicate entries, 30 cancels of unknown orders
and 99 fills on combination orders. Priority rules (a price change or size increase loses
queue priority) follow the usual exchange convention and are **not verified** for NSE.

Throughput: ~20,000 order messages/s after profiling (51 s -> 15 s for the sample; the
snapshot builder and Arrow string access dominated).

## Throughput (this machine, measured once)

~42,000 order records/s and ~50,000 trade records/s end to end (raw
preservation, parsing, validation, contract mapping, labelling), after
profiling showed the original label check and per-row string decoding
dominated (7-11k records/s before).
