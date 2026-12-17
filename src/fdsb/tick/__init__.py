"""Tick-by-tick data, order-book and event-driven execution engine."""

from fdsb.tick.engine import ExecutionConfig, TickBacktester, TickStrategy, TickBacktestResult
from fdsb.tick.io import synthetic_events, from_csv, read_parquet, write_parquet
from fdsb.tick.validation import validate_events, normalize_timestamps

__all__ = ["ExecutionConfig", "TickBacktester", "TickStrategy", "TickBacktestResult",
           "synthetic_events", "from_csv", "read_parquet", "write_parquet",
           "validate_events", "normalize_timestamps"]
