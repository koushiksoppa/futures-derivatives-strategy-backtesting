# NSE fixture adapter and capture architecture

## Scope of this milestone

This branch prepares the NSE-specific instrument and quote-event boundary using
deterministic, hand-built fixtures. It does not require Kite credentials, make
network calls, or claim real-market validation.

## Instrument identity

A dated Kite NFO instrument-master snapshot is authoritative for the
contract's trading symbol, underlying, expiry, strike, CE/PE/FUT type, tick
size, lot size, exchange and token. A token is not a permanent contract ID:
persist the trading symbol, expiry and snapshot date with every captured row.

Options are selected by underlying + expiry + strike + option type. Futures
selection remains expiry-aware. Never infer an option expiry schedule or
contract lot size from a hardcoded calendar/table.

## Event normalization

A received Kite full-mode packet is a broker-delivered quote snapshot. The
normalizer emits one QUOTE row and preserves:
- exchange timestamp when supplied (one-second resolution);
- local receive timestamp supplied by the socket-capture boundary;
- monotonically increasing local sequence;
- last price, last-traded quantity, cumulative volume and OI;
- five bid/ask levels and displayed order counts;
- source, instrument token and timestamp-quality flags.

It deliberately does not emit TRADE rows from snapshot volume deltas. Kite
does not provide the aggressor side or every exchange trade/order event.

## Future capture boundary (Milestone 3)

When Kite Connect is available, the WebSocket receive loop should:
1. record `time.time_ns()` immediately after `recv()` returns;
2. allocate a process-local monotonic sequence before parsing;
3. append the original bytes/text frame to an immutable raw log;
4. parse the frame and pass the same receive timestamp/sequence range into
   normalization;
5. write normalized rows separately from raw frames;
6. record connection, heartbeat, reconnect and parse-error events.

Raw frame files should be append-only, partitioned by IST capture date and
connection/session identifier. Secrets, API keys, access tokens and request
URLs containing credentials must never be logged.

## Data quality gate

The NSE quote gate reports duplicate identities, receive-time/sequence
regressions, event/receive skew, invalid prices, crossed books, depth ordering,
negative quantities and cumulative-volume regressions. It does not silently
sort, deduplicate, repair or fill missing observations.

A Kite quote feed is conflated snapshot data, not a complete exchange event
stream. For genuine historical order/trade reconstruction and queue research,
use licensed NSE order-and-trade data or an authorized vendor feed with its
field specification mapped explicitly.

## Fixtures

Tests use hand-built instrument-master CSV rows and parsed packet dictionaries.
They are not market observations and must remain labelled as fixtures.
