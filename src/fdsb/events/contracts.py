"""Exchange-independent contract identity.

A ``ContractId`` names one listed instrument by what it *is* (exchange,
segment, underlying, kind, expiry, strike, call/put), never by a vendor or
exchange numeric token. Tokens are reused after expiry (NSE does this), so
``ContractRegistry`` maps ``(source, native id)`` to a ``ContractId`` only
within a validity window of trade dates.

Canonical key (stable across vendors, used as the ``instrument`` /
``contract_key`` value and as a storage partition)::

    NSE:NFO:NIFTY:OPT:2026-12-29:26000:CE
    NSE:NFO:BANKNIFTY:FUT:2026-12-29
    CME:GLBX:ES:FUT:2027-03-19
    NSE:IDX:NIFTY:IDX

Lot size, tick size and fees are *not* part of the identity: they change
over time and live in dated specifications.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation

import pandas as pd


class ContractKind(str, enum.Enum):
    FUTURE = "FUT"
    OPTION = "OPT"
    INDEX = "IDX"
    EQUITY = "EQ"


class OptionType(str, enum.Enum):
    CALL = "CE"
    PUT = "PE"

    @classmethod
    def parse(cls, value) -> "OptionType":
        v = str(value).strip().upper()
        if v in ("CE", "C", "CALL"):
            return cls.CALL
        if v in ("PE", "P", "PUT"):
            return cls.PUT
        raise ValueError(f"unknown option type {value!r} (expected CE/PE, C/P or CALL/PUT)")


def _to_date(value) -> date | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, date) and not isinstance(value, pd.Timestamp):
        return value if type(value) is date else value.date()
    return pd.Timestamp(value).date()


def _to_strike(value) -> Decimal | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        d = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"invalid strike {value!r}") from exc
    return d


def format_strike(strike: Decimal) -> str:
    """26000 -> '26000', 22.50 -> '22.5' (no float artefacts, no exponent)."""
    return format(strike.normalize(), "f")


def _check_token(name, value):
    if not value or ":" in value or value != value.strip():
        raise ValueError(f"{name} must be a non-empty string without ':' (got {value!r})")


@dataclass(frozen=True)
class ContractId:
    exchange: str                      # NSE, CME, ...
    segment: str                       # NFO (NSE F&O), IDX, GLBX, ...
    underlying: str                    # NIFTY, BANKNIFTY, ES, RELIANCE
    kind: ContractKind
    expiry: date | None = None
    strike: Decimal | None = None
    option_type: OptionType | None = None

    def __post_init__(self):
        set_ = object.__setattr__
        set_(self, "exchange", str(self.exchange).upper())
        set_(self, "segment", str(self.segment).upper())
        set_(self, "underlying", str(self.underlying).upper())
        set_(self, "kind", ContractKind(self.kind))
        set_(self, "expiry", _to_date(self.expiry))
        set_(self, "strike", _to_strike(self.strike))
        if self.option_type is not None:
            set_(self, "option_type", OptionType.parse(self.option_type))
        for name in ("exchange", "segment", "underlying"):
            _check_token(name, getattr(self, name))

        k = self.kind
        if k is ContractKind.OPTION:
            if self.expiry is None or self.strike is None or self.option_type is None:
                raise ValueError("an option needs expiry, strike and option_type")
            if self.strike <= 0:
                raise ValueError(f"strike must be positive (got {self.strike})")
        elif k is ContractKind.FUTURE:
            if self.expiry is None:
                raise ValueError("a future needs an expiry")
            if self.strike is not None or self.option_type is not None:
                raise ValueError("a future has no strike or option_type")
        elif self.expiry is not None or self.strike is not None or self.option_type is not None:
            raise ValueError(f"{k.name.lower()} has no expiry, strike or option_type")

    # ------------------------------------------------------------------ constructors
    @classmethod
    def future(cls, exchange, segment, underlying, expiry) -> "ContractId":
        return cls(exchange, segment, underlying, ContractKind.FUTURE, expiry)

    @classmethod
    def option(cls, exchange, segment, underlying, expiry, strike, option_type) -> "ContractId":
        return cls(exchange, segment, underlying, ContractKind.OPTION, expiry, strike, option_type)

    @classmethod
    def index(cls, exchange, underlying, segment="IDX") -> "ContractId":
        return cls(exchange, segment, underlying, ContractKind.INDEX)

    @classmethod
    def from_key(cls, key: str) -> "ContractId":
        parts = key.split(":")
        if len(parts) < 4:
            raise ValueError(f"not a contract key: {key!r}")
        exchange, segment, underlying, kind = parts[:4]
        kind = ContractKind(kind)
        if kind is ContractKind.OPTION and len(parts) == 7:
            return cls(exchange, segment, underlying, kind, parts[4], parts[5], parts[6])
        if kind is ContractKind.FUTURE and len(parts) == 5:
            return cls(exchange, segment, underlying, kind, parts[4])
        if kind in (ContractKind.INDEX, ContractKind.EQUITY) and len(parts) == 4:
            return cls(exchange, segment, underlying, kind)
        raise ValueError(f"malformed {kind.name.lower()} key: {key!r}")

    # ------------------------------------------------------------------ views
    @property
    def key(self) -> str:
        parts = [self.exchange, self.segment, self.underlying, self.kind.value]
        if self.expiry is not None:
            parts.append(self.expiry.isoformat())
        if self.strike is not None:
            parts.append(format_strike(self.strike))
        if self.option_type is not None:
            parts.append(self.option_type.value)
        return ":".join(parts)

    @property
    def is_option(self) -> bool:
        return self.kind is ContractKind.OPTION

    def columns(self) -> dict:
        """Values of the per-row contract columns (see ``fdsb.events.schema``)."""
        return {
            "contract_key": self.key,
            "exchange": self.exchange,
            "segment": self.segment,
            "underlying": self.underlying,
            "contract_kind": self.kind.value,
            "expiry": self.expiry.isoformat() if self.expiry else None,
            "strike": float(self.strike) if self.strike is not None else float("nan"),
            "option_type": self.option_type.value if self.option_type else None,
        }

    def __str__(self):
        return self.key


class UnderlyingAliases:
    """Explicit, configurable underlying names: ``(exchange, native name) -> canonical``.

    Exchanges and vendors name the same underlying differently (Kite lists the
    index as ``NIFTY 50`` while its F&O contracts use ``NIFTY``). Nothing is
    mapped implicitly: an unlisted name is used as it is. The native name is
    always kept next to the canonical one (``native_underlying`` columns), so
    the original exchange spelling is never lost.
    """

    def __init__(self, records=(), source: str = ""):
        self.source = source
        self._map: dict[tuple[str, str], str] = {}
        for r in records:
            ex, native, canon = (str(r["exchange"]).strip().upper(), str(r["native"]).strip().upper(),
                                 str(r["canonical"]).strip().upper())
            _check_token("canonical", canon)
            prev = self._map.get((ex, native))
            if prev is not None and prev != canon:
                raise ValueError(f"{ex} {native!r} is aliased to both {prev} and {canon}")
            self._map[(ex, native)] = canon

    @classmethod
    def from_csv(cls, path) -> "UnderlyingAliases":
        df = pd.read_csv(path, dtype=str)
        missing = {"exchange", "native", "canonical"} - set(df.columns)
        if missing:
            raise ValueError(f"alias file needs columns exchange, native, canonical (missing {sorted(missing)})")
        return cls(df.to_dict("records"), source=str(path))

    def canonical(self, exchange: str, native: str) -> str:
        n = str(native).strip().upper()
        return self._map.get((str(exchange).strip().upper(), n), n)

    def is_aliased(self, exchange: str, native: str) -> bool:
        return (str(exchange).strip().upper(), str(native).strip().upper()) in self._map

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([{"exchange": e, "native": n, "canonical": c}
                             for (e, n), c in sorted(self._map.items())],
                            columns=["exchange", "native", "canonical"])

    def __len__(self):
        return len(self._map)


NO_ALIASES = UnderlyingAliases()


@dataclass(frozen=True)
class _Mapping:
    contract: ContractId
    valid_from: date
    valid_to: date | None       # inclusive; None = open-ended


@dataclass
class ContractRegistry:
    """Dated ``(source, native id) -> ContractId`` mapping.

    ``source`` names the identifier space (e.g. ``"nse_token"``,
    ``"databento_instrument_id"``). A native id may be reused for a different
    contract once the previous validity window has ended; overlapping windows
    that disagree are rejected.
    """

    _maps: dict = field(default_factory=dict)

    def register(self, source: str, native_id, contract: ContractId, valid_from, valid_to=None):
        vf, vt = _to_date(valid_from), _to_date(valid_to)
        if vf is None:
            raise ValueError("valid_from is required")
        if vt is not None and vt < vf:
            raise ValueError("valid_to is before valid_from")
        entries = self._maps.setdefault((source, str(native_id)), [])
        for e in entries:
            overlaps = (vt is None or e.valid_from <= vt) and (e.valid_to is None or vf <= e.valid_to)
            if overlaps and e.contract != contract:
                raise ValueError(f"{source} id {native_id} already maps to {e.contract.key} "
                                 f"from {e.valid_from} to {e.valid_to or 'open'}")
        # the same mapping seen again (e.g. in consecutive daily snapshots): merge overlapping windows
        same = [e for e in entries if e.contract == contract
                and (vt is None or e.valid_from <= vt) and (e.valid_to is None or vf <= e.valid_to)]
        for e in same:
            entries.remove(e)
            vf = min(vf, e.valid_from)
            vt = None if (vt is None or e.valid_to is None) else max(vt, e.valid_to)
        entries.append(_Mapping(contract, vf, vt))
        entries.sort(key=lambda e: e.valid_from)

    def resolve(self, source: str, native_id, on) -> ContractId:
        d = _to_date(on)
        for e in self._maps.get((source, str(native_id)), []):
            if e.valid_from <= d and (e.valid_to is None or d <= e.valid_to):
                return e.contract
        raise KeyError(f"no contract for {source} id {native_id} on {d}")

    def contracts(self) -> list[ContractId]:
        return sorted({e.contract for es in self._maps.values() for e in es}, key=lambda c: c.key)
