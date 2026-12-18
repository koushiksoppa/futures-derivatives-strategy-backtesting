"""NSE historical F&O order and trade files (NSE Data & Analytics) -> labelled events.

Source of every layout, code and conversion below: *NSE Historical Data -
Order and Trade Specification*, version 1.19 (03 Aug 2026, Non-Confidential),
sections 2.1.3 / 2.1.4 (trim), 3.1.3 / 3.1.4 (full), 3.1.10 (trigger files),
4 (jiffy conversion), 5.1-5.5 (size changes, file splits, value ranges,
volumes) and FAQ 7.1 Q3 (Limit Price Indicator). The layouts were checked
against NSE's official sample file ``Sample_FOsegment.zip`` (300,000 order
and 300,000 trade records, full version): every record parsed with the
documented offsets and codes.

Supported F&O record layouts
----------------------------
=================  ======  ==========================  =======================================
layout             bytes   dates (trade date)          basis
=================  ======  ==========================  =======================================
orders full        112     from 01-Feb-2022            documented (s3.1.3), verified on sample
trades full        124     from 07-Sep-2020            documented (s3.1.4), verified on sample
orders trim         91     from 18-May-2026            documented (s2.1.3)
trades trim        103     from 18-May-2026            documented (s2.1.4)
orders full        111     before 01-Feb-2022          derived: s5.1 says the Limit Price
                                                       Indicator (the last field) was added
trades full        123     before 07-Sep-2020          derived: s5.1 says the trade number
                                                       grew by one digit (17 -> was 16)
=================  ======  ==========================  =======================================

Derived layouts are refused unless ``allow_derived_layouts=True``: their
offsets follow from the size-change table but have not been checked against
a genuine file of that period.

Rules
-----
* Fixed-length records, LF-delimited; a CR, a short / long record or a
  missing final LF is an error. The layout is chosen from the record length
  and must be valid for the file's trade date and variant (full / trim).
* Segment must be ``FAOb``; the specification writes blanks as ``b`` and the
  official sample contains the literal letter ``b``, so both ``b`` and a space
  are accepted as padding (in the segment and the left-padded symbol) and the
  form seen is reported.
* Every coded field is checked against its documented values; numeric
  fields must be all digits; dates (DDMMMYYYY, month case-insensitive) must
  parse; futures have strike 0 and option type FF, options a positive strike;
  stop-loss orders (On Stop Flag Y) have a positive trigger price and others
  a zero one; market orders have a zero limit price; trade price and
  quantity, original order quantity and order numbers are positive.
* Limit Price Indicator: ``Y`` positive, ``N`` negative (spread orders); FAQ
  7.1 Q3 says to treat blank or other values as ``Y`` - that is applied, the
  raw value is kept per row and the count is reported.
* Timestamps: jiffies (1/65536 s) since the epoch constant of s4,
  315,513,000 s after 1970-01-01 UTC (= 1980-01-01 00:00 IST; the table
  calls it GMT, but its own worked example only reproduces with this value).
  Converted exactly to integer nanoseconds (resolution 15,258.79 ns). The
  IST date of every record must equal the file's trade date.
* Quantities are in lots (contracts), s5.5; converting to shares needs the
  dated lot size from the contract master.
* ``errors="raise"`` (default) rejects a file with any invalid record;
  ``errors="report"`` drops invalid records and lists every rule broken in
  ``adapter.report`` - nothing is dropped silently.
* Trigger files (``<file>.trg``, MD5 and / or byte size, s3.1.10) are verified
  when present next to the file; ``require_trigger=True`` makes them
  mandatory.

Output (standard event rows, ``fdsb.tick.schema``)
----------------------------------------------------
Orders  -> ``event_type = MBO``: ``order_id``, ``side`` (B/S), ``action``
(A = entry, C = cancel, M = modify), ``price`` (signed rupees), ``size``
(original quantity, lots) plus every flag of the record.
Trades  -> ``event_type = TRADE``: ``trade_px``, ``trade_sz`` (lots),
``trade_id``, ``buy_order_id``, ``sell_order_id``; ``aggressor = 0`` (the
files do not say which side initiated).
"""

from __future__ import annotations

import gzip
import hashlib
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from fdsb.events.adapters import ProviderAdapter
from fdsb.events.classification import Granularity, LabelError
from fdsb.events.contracts import NO_ALIASES, ContractId, UnderlyingAliases

SPEC = "NSE Historical Data - Order and Trade Specification v1.19 (03 Aug 2026)"
JIFFIES_PER_SECOND = 65536
JIFFY_EPOCH_UNIX_S = 315_513_000            # s4 constant AE (microseconds / 1e6)
NS_PER_JIFFY_NUM, NS_PER_JIFFY_DEN = 1_953_125, 128      # 1e9 / 65536 exactly
IST = "Asia/Kolkata"


class NSEFormatError(ValueError):
    """The file or its records do not conform to the NSE specification."""


# ------------------------------------------------------------------ layouts
@dataclass(frozen=True)
class Field:
    name: str
    width: int
    kind: str                              # "num", "alpha", "date", "symbol"
    allowed: tuple = ()                    # documented codes for coded fields


@dataclass(frozen=True)
class Layout:
    key: str
    file_kind: str                         # orders / trades
    variant: str                           # full / trim
    fields: tuple
    effective_from: date | None
    effective_to: date | None              # inclusive
    basis: str                             # documented / derived
    source: str

    @property
    def length(self) -> int:
        return sum(f.width for f in self.fields)

    def offsets(self) -> dict:
        out, o = {}, 0
        for f in self.fields:
            out[f.name] = (o, o + f.width)
            o += f.width
        return out

    def valid_on(self, d: date | None) -> bool:
        if d is None:
            return True
        return (self.effective_from is None or d >= self.effective_from) and \
               (self.effective_to is None or d <= self.effective_to)


REC = Field("record_indicator", 2, "alpha", ("RM", "PO"))
SEG = Field("segment", 4, "alpha", ("FAOb", "FAO "))
INSTR = Field("instrument", 6, "alpha", ("FUTIDX", "OPTIDX", "FUTSTK", "OPTSTK"))
OPT = Field("option_type", 2, "alpha", ("CA", "PA", "CE", "PE", "FF"))
YN = ("Y", "N")
ALGO = ("0", "1", "2", "3")
CLIENT = ("1", "2", "3")


def _contract_fields():
    return (Field("symbol", 10, "symbol"), INSTR, Field("expiry", 9, "date"), Field("strike_paise", 8, "num"), OPT)


_ORDER_HEAD = (REC, SEG, Field("order_number", 16, "num"), Field("jiffies", 14, "num"),
               Field("buy_sell", 1, "alpha", ("B", "S")), Field("activity_type", 1, "alpha", ("1", "3", "4")))
_ORDER_FULL_TAIL = (Field("volume_disclosed", 8, "num"), Field("volume_original", 8, "num"),
                    Field("limit_price_paise", 8, "num"), Field("trigger_price_paise", 8, "num"),
                    Field("mkt_flag", 1, "alpha", YN), Field("on_stop_flag", 1, "alpha", YN),
                    Field("io_flag", 1, "alpha", YN), Field("spread_type", 1, "alpha", ("S", "2", "3", "*")),
                    Field("algo_indicator", 1, "alpha", ALGO), Field("client_flag", 1, "alpha", CLIENT))
LPI = Field("limit_price_indicator", 1, "lpi")
_ORDER_TRIM_TAIL = (Field("volume_original", 8, "num"), Field("limit_price_paise", 8, "num"),
                    Field("spread_type", 1, "alpha", ("S", "2", "3", "*")), LPI)


def _trade_full(trade_number_width):
    return (REC, SEG, Field("trade_number", trade_number_width, "num"), Field("jiffies", 14, "num"),
            *_contract_fields(), Field("trade_price_paise", 8, "num"), Field("trade_quantity", 8, "num"),
            Field("buy_order_number", 16, "num"), Field("buy_algo_indicator", 1, "alpha", ALGO),
            Field("buy_client_flag", 1, "alpha", CLIENT), Field("sell_order_number", 16, "num"),
            Field("sell_algo_indicator", 1, "alpha", ALGO), Field("sell_client_flag", 1, "alpha", CLIENT))


LAYOUTS = (
    Layout("fao_orders_full_112", "orders", "full", (*_ORDER_HEAD, *_contract_fields(), *_ORDER_FULL_TAIL, LPI),
           date(2022, 2, 1), None, "documented", f"{SPEC} s3.1.3; s5.1 row 2"),
    Layout("fao_orders_full_111", "orders", "full", (*_ORDER_HEAD, *_contract_fields(), *_ORDER_FULL_TAIL),
           None, date(2022, 1, 31), "derived", f"{SPEC} s5.1 row 2 (Limit Price Indicator added 01-Feb-2022)"),
    Layout("fao_trades_full_124", "trades", "full", _trade_full(17),
           date(2020, 9, 7), None, "documented", f"{SPEC} s3.1.4; s5.1 row 1"),
    Layout("fao_trades_full_123", "trades", "full", _trade_full(16),
           None, date(2020, 9, 6), "derived", f"{SPEC} s5.1 row 1 (trade number 16 -> 17 digits 07-Sep-2020)"),
    Layout("fao_orders_trim_91", "orders", "trim", (*_ORDER_HEAD, *_contract_fields(), *_ORDER_TRIM_TAIL),
           date(2026, 5, 18), None, "documented", f"{SPEC} s2.1.3; s5.2 row 2"),
    Layout("fao_trades_trim_103", "trades", "trim",
           (REC, SEG, Field("jiffies", 14, "num"), *_contract_fields(), Field("trade_price_paise", 8, "num"),
            Field("trade_quantity", 8, "num"), Field("buy_order_number", 16, "num"),
            Field("sell_order_number", 16, "num")),
           date(2026, 5, 18), None, "documented", f"{SPEC} s2.1.4; s5.2 row 2"),
)
assert {(lay.key, lay.length) for lay in LAYOUTS} == {
    ("fao_orders_full_112", 112), ("fao_orders_full_111", 111), ("fao_trades_full_124", 124),
    ("fao_trades_full_123", 123), ("fao_orders_trim_91", 91), ("fao_trades_trim_103", 103)}


def find_layout(file_kind: str, variant: str | None, length: int) -> Layout:
    cands = [lay for lay in LAYOUTS if lay.file_kind == file_kind and lay.length == length
             and (variant is None or lay.variant == variant)]
    if not cands:
        known = sorted(f"{lay.key} ({lay.length} bytes)" for lay in LAYOUTS if lay.file_kind == file_kind)
        raise NSEFormatError(f"no documented FAO {file_kind} layout has {length}-byte records "
                             f"(known: {', '.join(known)})")
    return cands[0]


# ------------------------------------------------------------------ file names and timestamps
FILE_RE = re.compile(r"^FAO_(Orders|Trades)(_T)?_(\d{2})(\d{2})(\d{4})(?:_(\d{2}))?\.DAT(\.gz)?$", re.IGNORECASE)


@dataclass(frozen=True)
class FileInfo:
    file_kind: str
    variant: str
    trade_date: date | None
    stream: int | None
    compressed: bool
    name_parsed: bool


def parse_file_name(name: str) -> FileInfo | None:
    m = FILE_RE.match(Path(name).name)
    if not m:
        return None
    kind = m.group(1).lower()
    try:
        d = date(int(m.group(5)), int(m.group(4)), int(m.group(3)))
    except ValueError as exc:
        raise NSEFormatError(f"invalid date in file name {name}") from exc
    return FileInfo(kind, "trim" if m.group(2) else "full", d, int(m.group(6)) if m.group(6) else None,
                    bool(m.group(7)), True)


def jiffies_to_ns(jiffies) -> np.ndarray:
    """Exact jiffies -> UTC epoch nanoseconds (floor to the nanosecond)."""
    j = np.asarray(jiffies, dtype=np.int64)
    q, r = np.divmod(j, NS_PER_JIFFY_DEN)
    return q * NS_PER_JIFFY_NUM + (r * NS_PER_JIFFY_NUM) // NS_PER_JIFFY_DEN + JIFFY_EPOCH_UNIX_S * 1_000_000_000


# ------------------------------------------------------------------ trigger files
def read_trigger(path) -> dict:
    """MD5 and / or byte size from a ``.trg`` file (s3.1.10)."""
    text = Path(path).read_text(encoding="ascii", errors="strict")
    md5 = re.findall(r"\b[0-9a-fA-F]{32}\b", text)
    rest = re.sub(r"\b[0-9a-fA-F]{32}\b", " ", text)
    rest = re.sub(r"\S*\.DAT(\.gz)?\S*", " ", rest, flags=re.IGNORECASE)
    sizes = re.findall(r"\b\d+\b", rest)
    if len(md5) > 1 or len(sizes) > 1 or not (md5 or sizes):
        raise NSEFormatError(f"cannot read trigger file {Path(path).name}: expected one MD5 and/or one size")
    return {"md5": md5[0].lower() if md5 else None, "size": int(sizes[0]) if sizes else None}


def verify_trigger(data_path, trigger_path=None) -> dict:
    data_path = Path(data_path)
    trg = Path(trigger_path) if trigger_path else data_path.with_name(data_path.name + ".trg")
    expected = read_trigger(trg)
    result = {"trigger": trg.name, **expected}
    if expected["size"] is not None and data_path.stat().st_size != expected["size"]:
        raise NSEFormatError(f"{data_path.name}: {data_path.stat().st_size} bytes, trigger says {expected['size']}")
    if expected["md5"] is not None:
        h = hashlib.md5()
        with open(data_path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != expected["md5"]:
            raise NSEFormatError(f"{data_path.name}: MD5 {h.hexdigest()} does not match trigger {expected['md5']}")
    return result


# ------------------------------------------------------------------ parsing
@dataclass
class RawChunk:
    data: bytes
    layout: Layout
    info: FileInfo
    first_record: int                     # 1-based record number in the file


@dataclass
class ParseReport:
    records: int = 0
    accepted: int = 0
    errors: dict = field(default_factory=dict)          # rule -> [count, first record numbers]
    segment_forms: dict = field(default_factory=dict)
    padding_forms: dict = field(default_factory=dict)
    lpi_treated_as_positive: int = 0
    record_indicators: dict = field(default_factory=dict)
    layouts: set = field(default_factory=set)
    trigger: dict | None = None

    def add_error(self, rule, record_numbers):
        if len(record_numbers):
            e = self.errors.setdefault(rule, [0, []])
            e[0] += int(len(record_numbers))
            e[1] = (e[1] + [int(x) for x in record_numbers[:5]])[:5]

    def count(self, dest: dict, values):
        u, c = np.unique(values, return_counts=True)
        for k, v in zip(u, c):
            k = k.decode() if isinstance(k, bytes) else str(k)
            dest[k] = dest.get(k, 0) + int(v)


def _column(a: np.ndarray, start: int, end: int) -> np.ndarray:
    return np.ascontiguousarray(a[:, start:end]).view(f"S{end - start}").ravel()


def _text(x: np.ndarray) -> np.ndarray:
    """Fixed-width bytes -> object array of str, decoding each distinct value once."""
    u, inv = np.unique(x, return_inverse=True)
    return np.array([v.decode("ascii") for v in u], dtype=object)[inv]


def _digit(x: np.ndarray) -> np.ndarray:
    """One-character numeric code (already validated) -> int8."""
    return (x.view(np.uint8) - 48).astype(np.int8)


def _digits(a: np.ndarray, start: int, end: int):
    block = a[:, start:end].astype(np.int64) - 48
    ok = ((block >= 0) & (block <= 9)).all(axis=1)
    powers = 10 ** np.arange(end - start - 1, -1, -1, dtype=np.int64)
    return np.where(ok, (np.where(ok[:, None], block, 0) * powers).sum(axis=1), 0), ok


_SYMBOL_RE = re.compile(r"^[A-Z0-9&\-_.]+$")


def _strip_symbol(raw: bytes) -> tuple[str | None, str]:
    s = raw.decode("ascii", errors="replace")
    stripped = s.lstrip("b ")
    pad = s[: len(s) - len(stripped)]
    form = "b" if set(pad) == {"b"} else "space" if set(pad) == {" "} else "mixed" if pad else "none"
    return (stripped if _SYMBOL_RE.match(stripped) else None), form


def _parse_expiry(raw: bytes) -> date | None:
    try:
        return datetime.strptime(raw.decode("ascii").upper(), "%d%b%Y").date()
    except (ValueError, UnicodeDecodeError):
        return None


class NSEFaoHistAdapter(ProviderAdapter):
    """NSE F&O historical order / trade files -> MBO / TRADE events."""

    provider = "nse"
    dataset = "fao_hist_order_trade"
    granularities = frozenset({Granularity.ORDER_LEVEL, Granularity.TRADE_TICK})
    version = "1.19"
    timestamp_source = "exchange"
    timestamp_resolution_ns = 15_259            # 1 / 65536 s, rounded up
    licence = ("NSE Data & Analytics historical order & trade data: licensed to the subscriber; "
               "do not redistribute raw or normalized records")

    def __init__(self, trade_date=None, file_kind=None, variant=None, aliases: UnderlyingAliases = NO_ALIASES,
                 errors="raise", allow_derived_layouts=False, require_trigger=False, chunk_records=500_000):
        if errors not in ("raise", "report"):
            raise ValueError("errors must be 'raise' or 'report'")
        self.trade_date = pd.Timestamp(trade_date).date() if trade_date is not None else None
        self.file_kind, self.variant = file_kind, variant
        self.aliases, self.errors = aliases, errors
        self.allow_derived_layouts, self.require_trigger = allow_derived_layouts, require_trigger
        self.chunk_records = int(chunk_records)
        self._requested: Granularity | None = None
        self.report = ParseReport()

    # ------------------------------------------------------------------ ProviderAdapter
    def provenance(self, data_class, granularity, source_files=(), derived_from=(), notes=""):
        self._requested = Granularity(granularity)
        notes = (notes + " " if notes else "") + f"layouts per {SPEC}; quantities in lots"
        return super().provenance(data_class, granularity, source_files, derived_from, notes)

    def file_info(self, path) -> FileInfo:
        parsed = parse_file_name(path)
        kind = self.file_kind or (parsed.file_kind if parsed else None)
        if kind not in ("orders", "trades"):
            raise NSEFormatError(f"{Path(path).name}: not an NSE FAO file name; pass file_kind='orders'|'trades'")
        if parsed and self.file_kind and parsed.file_kind != self.file_kind:
            raise NSEFormatError(f"{Path(path).name} is a {parsed.file_kind} file, not {self.file_kind}")
        variant = self.variant or (parsed.variant if parsed else None)
        if parsed and self.variant and parsed.variant != self.variant:
            raise NSEFormatError(f"{Path(path).name} is a {parsed.variant} file, not {self.variant}")
        d = self.trade_date or (parsed.trade_date if parsed else None)
        if parsed and self.trade_date and parsed.trade_date != self.trade_date:
            raise NSEFormatError(f"{Path(path).name} is dated {parsed.trade_date}, not {self.trade_date}")
        compressed = Path(path).suffix.lower() == ".gz"
        return FileInfo(kind, variant, d, parsed.stream if parsed else None, compressed, parsed is not None)

    def read_raw(self, path):
        path = Path(path)
        info = self.file_info(path)
        want = {"orders": Granularity.ORDER_LEVEL, "trades": Granularity.TRADE_TICK}[info.file_kind]
        if self._requested is not None and self._requested is not want:
            raise LabelError(f"{info.file_kind} files are {want.value}, not {self._requested.value}")
        trg = path.with_name(path.name + ".trg")
        if trg.exists():
            self.report.trigger = verify_trigger(path, trg)
        elif self.require_trigger:
            raise NSEFormatError(f"{path.name}: trigger file {trg.name} is required but missing")

        opener = gzip.open if info.compressed else open
        with opener(path, "rb") as f:
            first = f.readline()
            if not first:
                raise NSEFormatError(f"{path.name} is empty")
            if not first.endswith(b"\n"):
                raise NSEFormatError(f"{path.name}: first record is not LF-terminated")
            if first.endswith(b"\r\n"):
                raise NSEFormatError(f"{path.name}: CR LF line endings - records must end with LF only")
            layout = find_layout(info.file_kind, info.variant, len(first) - 1)
            if layout.basis == "derived" and not self.allow_derived_layouts:
                raise NSEFormatError(f"{layout.key} is derived from the size-change table and not verified "
                                     f"against a genuine file; pass allow_derived_layouts=True to use it")
            if info.trade_date is None:
                raise NSEFormatError(f"{path.name}: trade date unknown - pass trade_date= (file name has none)")
            if not layout.valid_on(info.trade_date):
                raise NSEFormatError(f"{layout.key} is not valid on {info.trade_date} "
                                     f"(from {layout.effective_from} to {layout.effective_to or 'date'})")
            self.report.layouts.add(layout.key)
            rec_len = layout.length + 1
            buf, n = first, 1
            while True:
                block = f.read(rec_len * self.chunk_records)
                buf += block
                usable = len(buf) - len(buf) % rec_len if block else len(buf)
                if not block and len(buf) % rec_len:
                    raise NSEFormatError(f"{path.name}: file ends with a partial record "
                                         f"({len(buf) % rec_len} bytes) - truncated or not LF-terminated")
                if usable:
                    yield RawChunk(buf[:usable], layout, info, n)
                    n += usable // rec_len
                    buf = buf[usable:]
                if not block:
                    break

    def normalize(self, chunk: RawChunk, registry=None):
        lay, rep = chunk.layout, self.report
        L = lay.length
        a = np.frombuffer(chunk.data, dtype=np.uint8).reshape(-1, L + 1)
        n = len(a)
        recno = np.arange(chunk.first_record, chunk.first_record + n, dtype=np.int64)
        rep.records += n
        bad = np.zeros(n, bool)

        def fail(rule, mask):
            nonlocal bad
            if mask.any():
                rep.add_error(rule, recno[mask])
                bad |= mask

        fail("record not LF-terminated / wrong length", a[:, L] != 10)
        fail("CR inside record", (a[:, :L] == 13).any(axis=1))
        off = lay.offsets()
        raw, num = {}, {}
        for f in lay.fields:
            s, e = off[f.name]
            if f.kind == "num":
                num[f.name], ok = _digits(a, s, e)
                fail(f"{f.name}: non-digit characters", ~ok)
            else:
                raw[f.name] = _column(a, s, e)
                if f.allowed:
                    fail(f"{f.name}: value outside {list(f.allowed)}",
                         ~np.isin(raw[f.name], np.array([v.encode() for v in f.allowed])))

        rep.count(rep.segment_forms, raw["segment"])
        rep.count(rep.record_indicators, raw["record_indicator"])
        sym_raw = raw["symbol"]
        uniq = {u: _strip_symbol(u) for u in np.unique(sym_raw)}
        symbol = np.array([uniq[s][0] for s in sym_raw], dtype=object)
        fail("symbol: invalid characters or padding", pd.isna(symbol))
        rep.count(rep.padding_forms, np.array([uniq[s][1] for s in sym_raw]))
        exp_u = {u: _parse_expiry(u) for u in np.unique(raw["expiry"])}
        expiry = np.array([exp_u[x] for x in raw["expiry"]], dtype=object)
        fail("expiry: not a DDMMMYYYY date", pd.isna(expiry))

        instr, opt, strike = raw["instrument"], raw["option_type"], num["strike_paise"]
        is_fut = np.isin(instr, [b"FUTIDX", b"FUTSTK"])
        fail("future with option type other than FF", is_fut & (opt != b"FF"))
        fail("option with option type FF", ~is_fut & (opt == b"FF"))
        fail("future with non-zero strike", is_fut & (strike != 0))
        fail("option with zero strike", ~is_fut & (strike <= 0))

        jif = num["jiffies"]
        fail("jiffies: zero", jif <= 0)
        ts = jiffies_to_ns(np.where(jif > 0, jif, 0))
        day = pd.to_datetime(ts, utc=True).tz_convert(IST).date
        fail(f"timestamp not on trade date {chunk.info.trade_date}", np.asarray(day) != chunk.info.trade_date)

        if lay.file_kind == "orders":
            fail("order_number: zero", num["order_number"] <= 0)
            fail("volume_original: zero", num["volume_original"] <= 0)
            if "mkt_flag" in raw:
                fail("market order with non-zero limit price",
                     (raw["mkt_flag"] == b"Y") & (num["limit_price_paise"] != 0))
                stop = raw["on_stop_flag"] == b"Y"
                fail("stop-loss order without trigger price", stop & (num["trigger_price_paise"] <= 0))
                fail("trigger price on a non-stop-loss order", ~stop & (num["trigger_price_paise"] != 0))
            if "limit_price_indicator" in raw:
                lpi = raw["limit_price_indicator"]
                nonstd = ~np.isin(lpi, [b"Y", b"N"])
                rep.lpi_treated_as_positive += int((nonstd & ~bad).sum())
        else:
            fail("trade_price: zero", num["trade_price_paise"] <= 0)
            fail("trade_quantity: zero", num["trade_quantity"] <= 0)
            fail("buy/sell order number: zero", (num["buy_order_number"] <= 0) | (num["sell_order_number"] <= 0))
            if "trade_number" in num:
                fail("trade_number: zero", num["trade_number"] <= 0)

        if bad.any() and self.errors == "raise":
            raise NSEFormatError(self._error_text())
        keep = ~bad
        rep.accepted += int(keep.sum())
        s0, e0 = off["symbol"][0], off["option_type"][1]          # contract fields are contiguous
        return self._events(lay, chunk.info, keep, recno, ts, jif, raw, num, symbol, expiry, _column(a, s0, e0))

    # ------------------------------------------------------------------ helpers
    def _error_text(self) -> str:
        lines = [f"{rule}: {cnt} record(s), e.g. #{', #'.join(map(str, first))}"
                 for rule, (cnt, first) in sorted(self.report.errors.items())]
        return "invalid NSE records:\n  " + "\n  ".join(lines)

    def _events(self, lay, info, keep, recno, ts, jif, raw, num, symbol, expiry, contract_raw):
        k = keep
        b = {name: x[k] for name, x in raw.items()}
        # one native key + ContractId per distinct contract (the raw contract fields), not per row
        u, first, inv = np.unique(contract_raw[k], return_index=True, return_inverse=True)
        sym_k, exp_k, strike_k = symbol[k], expiry[k], num["strike_paise"][k]
        native_u, contracts = [], {}
        for i in first:
            it, o = b["instrument"][i].decode(), b["option_type"][i].decode()
            key = f"{it}|{sym_k[i]}|{exp_k[i].isoformat()}|{strike_k[i]}|{o}"
            und = self.aliases.canonical("NSE", sym_k[i])
            if it.startswith("FUT"):
                contracts[key] = ContractId.future("NSE", "NFO", und, exp_k[i])
            else:
                sp = int(strike_k[i])
                contracts[key] = ContractId.option("NSE", "NFO", und, exp_k[i], f"{sp // 100}.{sp % 100:02d}",
                                                   "CE" if o in ("CE", "CA") else "PE")
            native_u.append(key)
        opt = _text(b["option_type"])
        ev = pd.DataFrame({"ts_event": ts[k], "ts_recv": ts[k], "sequence": recno[k],
                           "instrument": np.array(native_u, dtype=object)[inv],
                           "jiffies": jif[k], "record_indicator": _text(b["record_indicator"]),
                           "nse_instrument_type": _text(b["instrument"]), "nse_option_type": opt,
                           "exercise_style": np.where(np.isin(b["option_type"], [b"CA", b"PA"]), "american",
                                                      np.where(b["option_type"] == b"FF", "", "european")),
                           "file_record_no": recno[k], "stream": info.stream if info.stream is not None else -1,
                           "layout": lay.key})
        if lay.file_kind == "orders":
            px = num["limit_price_paise"][k] / 100.0
            if "limit_price_indicator" in b:
                lpi_raw = _text(b["limit_price_indicator"])
                positive = b["limit_price_indicator"] != b"N"
            else:
                lpi_raw, positive = np.full(int(k.sum()), "", dtype=object), np.ones(int(k.sum()), bool)
            act = _digit(b["activity_type"])
            ev = ev.assign(event_type="MBO", order_id=num["order_number"][k], side=_text(b["buy_sell"]),
                           action=np.select([act == 1, act == 3, act == 4], ["A", "C", "M"], ""),
                           activity_type=act, price=np.where(positive, px, -px),
                           size=num["volume_original"][k].astype(float), spread_type=_text(b["spread_type"]),
                           limit_price_indicator_raw=lpi_raw)
            if "mkt_flag" in b:
                ev = ev.assign(disclosed_size=num["volume_disclosed"][k].astype(float),
                               trigger_px=num["trigger_price_paise"][k] / 100.0,
                               is_market=b["mkt_flag"] == b"Y", is_stop=b["on_stop_flag"] == b"Y",
                               is_ioc=b["io_flag"] == b"Y", algo_indicator=_digit(b["algo_indicator"]),
                               client_flag=_digit(b["client_flag"]))
        else:
            ev = ev.assign(event_type="TRADE", trade_px=num["trade_price_paise"][k] / 100.0,
                           trade_sz=num["trade_quantity"][k].astype(float), aggressor=np.int8(0),
                           buy_order_id=num["buy_order_number"][k], sell_order_id=num["sell_order_number"][k])
            if "trade_number" in num:
                ev["trade_id"] = num["trade_number"][k]
            if "buy_algo_indicator" in b:
                ev = ev.assign(buy_algo_indicator=_digit(b["buy_algo_indicator"]),
                               buy_client_flag=_digit(b["buy_client_flag"]),
                               sell_algo_indicator=_digit(b["sell_algo_indicator"]),
                               sell_client_flag=_digit(b["sell_client_flag"]))
        return ev, contracts


def ingest_nse_file(path, granularity=None, data_class="actual", raw_store=None, sink=None, **adapter_kw):
    """Preserve an NSE file (and its ``.trg`` if present) and ingest it.

    ``granularity`` defaults from the file kind (orders -> order_level,
    trades -> trade_tick). Returns (IngestResult, adapter.report)."""
    from fdsb.events.adapters import ingest
    from fdsb.events.raw import RawStore

    adapter = NSEFaoHistAdapter(**adapter_kw)
    info = adapter.file_info(path)
    g = granularity or {"orders": "order_level", "trades": "trade_tick"}[info.file_kind]
    store = raw_store or RawStore()
    trg = Path(path).with_name(Path(path).name + ".trg")
    if trg.exists():
        store.preserve(trg, adapter.provider, adapter.dataset, data_class)
    return ingest(adapter, path, g, data_class, store, sink=sink), adapter.report
