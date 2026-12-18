"""NSE-specific quality gate for normalized quote snapshots.

This gate is deliberately conservative. Kite snapshots are not exchange
sequenced events, so it checks local capture order and observable quote
integrity without pretending to detect every lost exchange message.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd


@dataclass
class NSEQualityReport:
    rows: int = 0
    synthetic_rows: int = 0
    unmapped_instruments: int = 0
    duplicate_events: int = 0
    receive_time_regressions: int = 0
    event_receive_skew_over_limit: int = 0
    invalid_last_prices: int = 0
    off_tick_grid_prices: int = 0
    crossed_quotes: int = 0
    locked_quotes: int = 0
    non_monotone_depth: int = 0
    negative_sizes: int = 0
    volume_regressions: int = 0
    missing_depth_rows: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not any((
            self.unmapped_instruments, self.duplicate_events,
            self.receive_time_regressions, self.event_receive_skew_over_limit,
            self.invalid_last_prices, self.off_tick_grid_prices, self.synthetic_rows,
            self.crossed_quotes, self.non_monotone_depth,
            self.negative_sizes, self.volume_regressions,
        ))

    def to_dict(self):
        result = asdict(self)
        result["passed"] = self.passed
        return result


def validate_nse_quotes(
    events: pd.DataFrame,
    *,
    max_event_receive_skew_s: float = 5.0,
    tick_sizes: dict[str, float] | None = None,
    reject_on_failure: bool = False,
) -> tuple[pd.DataFrame, NSEQualityReport]:
    """Inspect quote rows in capture order; return an unchanged copy and report.

    The function does not sort, deduplicate, repair, or synthesize observations.
    Exchange timestamps can have one-second resolution and may legitimately
    repeat. Local sequence and receive time are the capture-order references.
    """
    required = {"ts_event", "ts_recv", "sequence", "instrument", "event_type", "synthetic"}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"missing required NSE event columns: {sorted(missing)}")

    out = events.copy()
    report = NSEQualityReport(rows=len(out))
    if out.empty:
        report.notes.append("empty dataset")
        return out, report

    report.unmapped_instruments = int(out["instrument"].isna().sum() + out["instrument"].astype(str).eq("").sum())
    report.synthetic_rows = int(out["synthetic"].fillna(True).astype(bool).sum())
    if report.synthetic_rows:
        report.notes.append("synthetic rows present: real-data NSE validation must use a real-only frame")
    if not out["event_type"].eq("QUOTE").all():
        report.notes.append("non-QUOTE rows present; this gate is intended for Kite quote snapshots")

    duplicate_cols = [c for c in ("ts_recv", "sequence", "instrument", "event_type") if c in out]
    report.duplicate_events = int(out.duplicated(duplicate_cols).sum())
    recv = pd.to_numeric(out["ts_recv"], errors="coerce").to_numpy(dtype=float)
    seq = pd.to_numeric(out["sequence"], errors="coerce").to_numpy(dtype=float)
    report.receive_time_regressions = int((np.diff(recv) < 0).sum())
    if len(seq) > 1:
        same_recv = np.diff(recv) == 0
        report.receive_time_regressions += int(((np.diff(seq) <= 0) & same_recv).sum())

    event = pd.to_numeric(out["ts_event"], errors="coerce").to_numpy(dtype=float)
    skew = np.abs(recv - event) / 1e9
    local_event = out.get("ts_event_is_local", pd.Series(False, index=out.index)).fillna(False).to_numpy(bool)
    report.event_receive_skew_over_limit = int(((skew > max_event_receive_skew_s) & ~local_event).sum())

    if "last_price" in out:
        px = pd.to_numeric(out["last_price"], errors="coerce")
        report.invalid_last_prices = int((px.isna() | (px <= 0)).sum())
        if tick_sizes:
            for symbol, tick_size in tick_sizes.items():
                if tick_size <= 0:
                    raise ValueError(f"tick size for {symbol} must be positive")
                values = px[out["instrument"].eq(symbol)].dropna().to_numpy()
                units = values / float(tick_size)
                report.off_tick_grid_prices += int((np.abs(units - np.round(units)) > 1e-7).sum())

    if {"bid_px_00", "ask_px_00"} <= set(out.columns):
        bid = pd.to_numeric(out["bid_px_00"], errors="coerce")
        ask = pd.to_numeric(out["ask_px_00"], errors="coerce")
        report.crossed_quotes = int((bid > ask).sum())
        report.locked_quotes = int(((bid == ask) & bid.notna()).sum())
        report.missing_depth_rows = int((bid.isna() | ask.isna()).sum())

    for side in ("bid", "ask"):
        for level in range(5):
            sz = f"{side}_sz_{level:02d}"
            px = f"{side}_px_{level:02d}"
            if sz in out:
                report.negative_sizes += int((pd.to_numeric(out[sz], errors="coerce") < 0).sum())
            if level and px in out:
                prev = f"{side}_px_{level - 1:02d}"
                if prev in out:
                    cur_px = pd.to_numeric(out[px], errors="coerce")
                    prev_px = pd.to_numeric(out[prev], errors="coerce")
                    bad = (cur_px >= prev_px) if side == "bid" else (cur_px <= prev_px)
                    report.non_monotone_depth += int((bad & cur_px.notna() & prev_px.notna()).sum())

    if "volume_traded" in out:
        for _, group in out.groupby("instrument", sort=False):
            vol = pd.to_numeric(group["volume_traded"], errors="coerce").dropna().to_numpy()
            report.volume_regressions += int((np.diff(vol) < 0).sum())

    if report.unmapped_instruments:
        report.notes.append("unmapped instrument symbols found")
    if report.passed is False:
        report.notes.append("one or more blocking quality checks failed")
    if reject_on_failure and not report.passed:
        raise ValueError(f"NSE quote quality gate failed: {report.to_dict()}")
    return out, report
