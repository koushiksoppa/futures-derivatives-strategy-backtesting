"""Data-quality report and gate for labelled event frames (any exchange).

``quality_report(events)`` measures, per contract:

ordering / duplicates   rows out of time order (file order), exact duplicate rows
timestamp integrity     missing / non-positive timestamps, capture time before
                        exchange time (``ts_recv < ts_event``)
sequence                regressions and jumps of a sequence column, per contract
                        or per stream (a jump means messages are missing)
session coverage        events outside the exchange session, trading days with no
                        in-session event, share of each session covered, gaps
                        inside the session (open -> first event and last event ->
                        close included; closed periods are never counted as gaps)
stale quotes            ``fdsb.tick.validation.flag_stale_quotes`` per contract
invalid books           crossed / locked / missing top of book / non-positive
                        prices / negative sizes / non-monotone levels / invalid
                        trades (``fdsb.tick.validation.validate_events`` counts)

The exchange calendar comes from ``fdsb.events.calendar``. Without a holiday
list (``holidays_loaded`` False) a holiday shows up as a missing day; the
report says so instead of hiding it.

``QualityReport.gate(thresholds)`` raises ``DataQualityError`` listing every
breached threshold; backtests call it before running. By default the gate
also fails when an exchange's holiday list is not loaded, because a missing
trading day cannot then be told from a holiday; ``require_holidays=False`` is
an explicit, visible override. ``to_markdown`` starts
with the provenance header so the report always names its dataset.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from fdsb.events.calendar import get_calendar
from fdsb.events.classification import Granularity
from fdsb.events.provenance import Provenance
from fdsb.tick.schema import MBO, QUOTE, TRADE
from fdsb.tick.validation import flag_stale_quotes, validate_events


class DataQualityError(ValueError):
    """The data does not meet the quality thresholds required for a backtest."""


@dataclass
class QualityThresholds:
    max_duplicate_rate: float = 0.0
    max_out_of_order: int = 0
    max_bad_timestamps: int = 0
    max_negative_latency: int = 0
    max_sequence_regressions: int = 0
    max_sequence_jumps: int | None = 0          # None: jumps are informational (e.g. per-channel sequences)
    max_invalid_book_rate: float = 0.0
    max_stale_rate: float = 0.05
    max_out_of_session_rate: float = 0.0
    max_missing_days: int = 0
    min_session_coverage: float = 0.0           # worst day, 0..1
    max_session_gap_s: float | None = None
    require_holidays: bool = True               # production default; set False only as an explicit override


CLOSED_PHASES = ("closed", "maintenance")        # session_phase labels that mean "no trading expected"

INVALID_BOOK_FIELDS = ("crossed_quotes", "missing_top_of_book", "nonpositive_prices", "negative_sizes",
                       "non_monotone_levels", "invalid_trades")


@dataclass
class QualityReport:
    per_contract: pd.DataFrame
    labels: dict
    exchange_calendars: dict
    gap_threshold_s: float
    max_quote_age_s: float
    notes: list = field(default_factory=list)

    # ------------------------------------------------------------------ summaries
    def totals(self) -> pd.Series:
        pc = self.per_contract
        s = pc.select_dtypes("number").sum()
        for c in ("max_session_gap_s",):
            if c in pc:
                s[c] = pc[c].max()
        if "worst_session_coverage" in pc:
            s["worst_session_coverage"] = pc["worst_session_coverage"].min()
        return s

    def failures(self, th: QualityThresholds | None = None) -> list[str]:
        th = th or QualityThresholds()
        out = []
        for key, r in self.per_contract.iterrows():
            n = max(int(r["rows"]), 1)
            checks = [
                (r["duplicates"] / n > th.max_duplicate_rate, f"duplicate rate {r['duplicates'] / n:.4%}"),
                (r["out_of_order"] > th.max_out_of_order, f"{int(r['out_of_order'])} rows out of order"),
                (r["bad_timestamps"] > th.max_bad_timestamps, f"{int(r['bad_timestamps'])} bad timestamps"),
                (r["negative_latency"] > th.max_negative_latency,
                 f"{int(r['negative_latency'])} rows with ts_recv < ts_event"),
                (r["sequence_regressions"] > th.max_sequence_regressions,
                 f"{int(r['sequence_regressions'])} sequence regressions"),
                (th.max_sequence_jumps is not None and r["sequence_jumps"] > th.max_sequence_jumps,
                 f"{int(r['sequence_jumps'])} sequence jumps (missing messages)"),
                (r["invalid_book_rows"] / n > th.max_invalid_book_rate,
                 f"invalid book / trade rate {r['invalid_book_rows'] / n:.4%}"),
                (r["stale_rows"] / n > th.max_stale_rate, f"stale rate {r['stale_rows'] / n:.4%}"),
                (r["out_of_session"] / n > th.max_out_of_session_rate,
                 f"out-of-session rate {r['out_of_session'] / n:.4%}"),
                (r["missing_days"] > th.max_missing_days, f"{int(r['missing_days'])} trading days without events"),
                (r["worst_session_coverage"] < th.min_session_coverage,
                 f"session coverage {r['worst_session_coverage']:.1%}"),
                (th.max_session_gap_s is not None and r["max_session_gap_s"] > th.max_session_gap_s,
                 f"in-session gap {r['max_session_gap_s']:.1f}s"),
            ]
            out += [f"{key}: {msg}" for bad, msg in checks if bad]
        if th.require_holidays:
            out += [f"{ex}: holiday list not loaded (missing days cannot be told from holidays; "
                    f"load the exchange holiday list or override with require_holidays=False)"
                    for ex, info in self.exchange_calendars.items() if not info.get("holidays_loaded", True)]
        return out

    def gate(self, th: QualityThresholds | None = None) -> "QualityReport":
        problems = self.failures(th)
        if problems:
            raise DataQualityError("data quality gate failed:\n  " + "\n  ".join(problems))
        return self

    # ------------------------------------------------------------------ output
    def to_dict(self) -> dict:
        return {"labels": self.labels, "exchange_calendars": self.exchange_calendars,
                "gap_threshold_s": self.gap_threshold_s, "max_quote_age_s": self.max_quote_age_s,
                "notes": self.notes, "totals": self.totals().to_dict(),
                "per_contract": json.loads(self.per_contract.to_json(orient="index"))}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, default=str)

    def to_markdown(self, provenance: Provenance | None = None, th: QualityThresholds | None = None) -> str:
        lines = ["# Data-quality report", ""]
        lines.append(f"> {provenance.header()}" if provenance else
                     "> data: " + " | ".join(f"{k}: {v}" for k, v in self.labels.items()))
        lines += ["", f"Session gaps > {self.gap_threshold_s:g}s counted; stale = quote older than "
                  f"{self.max_quote_age_s:g}s at a trade.", ""]
        for n in self.notes:
            lines.append(f"* {n}")
        cols = ["rows", "quotes", "trades", "order_msgs", "duplicates", "out_of_order", "bad_timestamps",
                "negative_latency", "sequence_regressions", "sequence_jumps", "invalid_book_rows",
                "locked_quotes", "stale_rows", "out_of_session", "trading_days", "missing_days",
                "worst_session_coverage", "max_session_gap_s", "gaps_over_threshold"]
        t = self.per_contract[cols].T
        lines += ["", "| check | " + " | ".join(t.columns) + " |", "|---|" + "---|" * len(t.columns)]
        for name, row in t.iterrows():
            fmt = (lambda v: f"{v:.1%}") if name == "worst_session_coverage" else \
                  (lambda v: f"{v:.1f}") if name == "max_session_gap_s" else (lambda v: f"{int(v)}")
            lines.append(f"| {name} | " + " | ".join(fmt(v) for v in row) + " |")
        fails = self.failures(th)
        lines += ["", "**Gate:** " + ("passed" if not fails else "FAILED"), ""]
        lines += [f"* {f}" for f in fails]
        return "\n".join(lines) + "\n"


def _labels(events) -> dict:
    out = {}
    for c in ("data_class", "granularity", "provider", "dataset"):
        if c in events:
            vals = sorted(map(str, events[c].dropna().unique()))
            out[c] = vals[0] if len(vals) == 1 else vals
    return out


def _session_stats(ts, cal, gap_threshold_s):
    """Session coverage for one contract's timestamps (sorted)."""
    phase = cal.session_phase(ts)
    closed = np.isin(phase, CLOSED_PHASES)
    main_phases = getattr(cal, "main_phases", None)
    main = np.isin(phase, main_phases) if main_phases else ~closed
    days = cal.trade_date(ts)
    out_of_session = int(closed.sum())
    if not len(ts):
        return out_of_session, 0, 0, 1.0, 0.0, 0
    first, last = pd.Timestamp(days.min()).date(), pd.Timestamp(days.max()).date()
    expected = cal.trading_days(first, last) if hasattr(cal, "trading_days") else \
        sorted({pd.Timestamp(d).date() for d in np.unique(days)})
    missing, coverage, max_gap, n_gaps = 0, [], 0.0, 0
    for d in expected:
        sel = main & (days == np.datetime64(d))
        bounds = cal.session_bounds_ns(d) if hasattr(cal, "session_bounds_ns") else None
        t = ts[sel]
        if not len(t):
            missing += 1
            coverage.append(0.0)
            continue
        if bounds is None:
            coverage.append(1.0)
            edges = t
        else:
            o, c = bounds
            coverage.append(float((t[-1] - t[0]) / (c - o)))
            edges = np.concatenate([[o], t, [c]])
        gaps = np.diff(edges) / 1e9
        if len(gaps):
            max_gap = max(max_gap, float(gaps.max()))
            n_gaps += int((gaps > gap_threshold_s).sum())
    return out_of_session, len(expected), missing, float(min(coverage)) if coverage else 1.0, max_gap, n_gaps


def quality_report(events: pd.DataFrame, clock="ts_event", gap_threshold_s=60.0, max_quote_age_s=5.0,
                   sequence_col=None, sequence_scope="contract", calendars=None) -> QualityReport:
    """Measure data quality per contract of a labelled (or single-instrument legacy) frame.

    ``calendars`` maps exchange -> calendar to override the registered ones
    (e.g. an NSE calendar with the holiday list loaded).
    """
    if sequence_scope not in ("contract", "stream"):
        raise ValueError("sequence_scope must be 'contract' or 'stream'")
    key_col = "contract_key" if "contract_key" in events else "instrument"
    calendars = {k.upper(): v for k, v in (calendars or {}).items()}
    notes = []

    stream_regress = stream_jumps = 0
    if sequence_col and sequence_scope == "stream":
        d = np.diff(events[sequence_col].to_numpy(np.int64))
        stream_regress, stream_jumps = int((d < 0).sum()), int((d > 1).sum())

    rows, cal_info = [], {}
    for key, sub in events.groupby(key_col, sort=True):
        ts_raw = pd.to_numeric(sub[clock], errors="coerce").to_numpy(float)
        bad_ts = int((~np.isfinite(ts_raw) | (ts_raw <= 0)).sum())
        _, rep = validate_events(sub, drop_invalid=False, order_by="file", gap_threshold_s=gap_threshold_s)
        et = sub["event_type"]
        r = {"contract": key, "rows": len(sub), "quotes": int(et.eq(QUOTE).sum()),
             "trades": int(et.eq(TRADE).sum()), "order_msgs": int(et.eq(MBO).sum()),
             "duplicates": rep.duplicates, "out_of_order": rep.out_of_order, "bad_timestamps": bad_ts,
             "locked_quotes": rep.locked_quotes, "one_sided_quotes": rep.one_sided_quotes}
        for f in INVALID_BOOK_FIELDS:
            r[f] = getattr(rep, f)
        r["invalid_book_rows"] = sum(r[f] for f in INVALID_BOOK_FIELDS)

        if "ts_recv" in sub and "ts_event" in sub:
            r["negative_latency"] = int((sub["ts_recv"].to_numpy(np.int64) < sub["ts_event"].to_numpy(np.int64)).sum())
        else:
            r["negative_latency"] = 0
        if sequence_col and sequence_scope == "contract" and sequence_col in sub:
            d = np.diff(sub[sequence_col].to_numpy(np.int64))
            r["sequence_regressions"], r["sequence_jumps"] = int((d < 0).sum()), int((d > 1).sum())
        else:
            r["sequence_regressions"] = r["sequence_jumps"] = 0

        ordered = sub.sort_values(clock, kind="stable")
        r["stale_rows"] = int(flag_stale_quotes(ordered, max_quote_age_s=max_quote_age_s,
                                                clock=clock)[0]["stale"].sum()) if len(sub) else 0

        exchange = str(sub["exchange"].iloc[0]).upper() if "exchange" in sub else None
        cal = None
        if exchange:
            cal = calendars.get(exchange) or get_calendar(exchange)
            cal_info[exchange] = {"calendar": type(cal).__name__,
                                  "holidays_loaded": bool(getattr(cal, "holidays_loaded", True))}
        if cal is not None:
            ts = ordered[clock].to_numpy(np.int64)
            (r["out_of_session"], r["trading_days"], r["missing_days"], r["worst_session_coverage"],
             r["max_session_gap_s"], r["gaps_over_threshold"]) = _session_stats(ts, cal, gap_threshold_s)
        else:
            r.update(out_of_session=0, trading_days=0, missing_days=0, worst_session_coverage=1.0,
                     max_session_gap_s=rep.max_gap_seconds, gaps_over_threshold=rep.gaps_over_threshold)
        rows.append(r)

    per = pd.DataFrame(rows).set_index("contract") if rows else pd.DataFrame()
    if sequence_col and sequence_scope == "stream" and len(per):
        per["sequence_regressions"] = 0
        per["sequence_jumps"] = 0
        notes.append(f"stream sequence ({sequence_col}): {stream_regress} regressions, {stream_jumps} jumps")
        per.loc[per.index[0], ["sequence_regressions", "sequence_jumps"]] = [stream_regress, stream_jumps]
    if "contract_key" not in events:
        notes.append("frame has no exchange labels: session checks skipped")
    for ex, info in cal_info.items():
        if not info["holidays_loaded"]:
            notes.append(f"{ex} holiday list not loaded: exchange holidays appear as missing days")
    lab = _labels(events)
    if lab.get("granularity") == Granularity.DEPTH_SNAPSHOT.value:
        notes.append("granularity depth_snapshot: conflated snapshots - updates between snapshots are "
                     "missing; not exchange-level tick data")
    return QualityReport(per, lab, cal_info, gap_threshold_s, max_quote_age_s, notes)
