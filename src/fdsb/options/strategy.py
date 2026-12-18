"""Multi-leg options strategies: legs, strategies and the standard builders.

An ``OptionLeg`` is one listed contract (``ContractId`` - underlying, expiry,
strike, CE / PE) bought (+1) or sold (-1) in ``lots``. Its size in units is
``lots * lot_size``; one point of price is worth ``multiplier`` per unit. Lot
size and multiplier are inputs (from the dated contract master or the
exchange specification), never assumed. ``premium`` is the per-unit entry
price - a quote or an actual fill - and stays ``None`` until it is known.

An ``OptionStrategy`` is a named set of legs on one underlying. Legs may have
different expiries (e.g. calendars); expiry payoffs are only defined when all
option legs share one expiry.

Builders (all strikes, expiries, sides, lots, lot sizes and multipliers are
parameters)::

    long_call  short_call  long_put  short_put
    bull_call_spread  bear_put_spread  bull_put_spread  bear_call_spread
    long_straddle  short_straddle  long_strangle  short_strangle
    iron_condor  butterfly (long or short, calls or puts)

``custom(name, legs)`` builds anything else from leg tuples.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date

from fdsb.events.contracts import ContractId, ContractKind, OptionType


@dataclass(frozen=True)
class OptionLeg:
    contract: ContractId
    side: int                     # +1 buy, -1 sell
    lots: float
    lot_size: float = 1.0
    multiplier: float = 1.0
    premium: float | None = None  # per-unit entry price (quote or fill)
    label: str = ""

    def __post_init__(self):
        if self.side not in (1, -1):
            raise ValueError("side must be +1 (buy) or -1 (sell)")
        if not self.lots > 0 or not self.lot_size > 0 or not self.multiplier > 0:
            raise ValueError("lots, lot_size and multiplier must be positive")
        if self.contract.kind not in (ContractKind.OPTION, ContractKind.FUTURE):
            raise ValueError("legs must be options or futures")
        if self.premium is not None and self.premium < 0:
            raise ValueError("premium must be non-negative")

    @property
    def key(self) -> str:
        return self.contract.key

    @property
    def is_option(self) -> bool:
        return self.contract.kind is ContractKind.OPTION

    @property
    def is_call(self) -> bool:
        return self.contract.option_type is OptionType.CALL

    @property
    def strike(self) -> float | None:
        return float(self.contract.strike) if self.contract.strike is not None else None

    @property
    def expiry(self) -> date:
        return self.contract.expiry

    @property
    def units(self) -> float:
        """Signed value units: side x lots x lot size x multiplier (currency per point)."""
        return self.side * self.lots * self.lot_size * self.multiplier

    def with_premium(self, premium: float) -> "OptionLeg":
        return replace(self, premium=float(premium))


@dataclass(frozen=True)
class OptionStrategy:
    name: str
    legs: tuple
    notes: str = ""
    meta: dict = field(default_factory=dict, compare=False)

    def __post_init__(self):
        legs = tuple(self.legs)
        object.__setattr__(self, "legs", legs)
        if not legs:
            raise ValueError("a strategy needs at least one leg")
        unds = {lg.contract.underlying for lg in legs}
        if len(unds) != 1:
            raise ValueError(f"all legs must share one underlying, got {sorted(unds)}")
        keys = [lg.key for lg in legs]
        if len(set(keys)) != len(keys):
            raise ValueError("each contract may appear in only one leg (combine quantities instead)")

    @property
    def underlying(self) -> str:
        return self.legs[0].contract.underlying

    @property
    def expiries(self) -> list[date]:
        return sorted({lg.expiry for lg in self.legs})

    @property
    def single_expiry(self) -> bool:
        return len({lg.expiry for lg in self.legs if lg.is_option}) <= 1

    @property
    def has_premiums(self) -> bool:
        return all(lg.premium is not None for lg in self.legs)

    def leg_names(self) -> list[str]:
        """Unique display names: the label when it is unique within the strategy, else the contract key."""
        labels = [lg.label for lg in self.legs]
        return [lg.label if lg.label and labels.count(lg.label) == 1 else lg.key for lg in self.legs]

    def with_premiums(self, prices: Mapping[str, float]) -> "OptionStrategy":
        """Copy with entry prices set from {contract key or leg label: price}."""
        legs = []
        for lg in self.legs:
            p = prices.get(lg.key, prices.get(lg.label)) if lg.label else prices.get(lg.key)
            legs.append(lg if p is None else lg.with_premium(p))
        return replace(self, legs=tuple(legs))

    def reversed(self) -> "OptionStrategy":
        """The closing strategy: every leg with the opposite side."""
        return replace(self, name=f"close {self.name}", legs=tuple(replace(lg, side=-lg.side) for lg in self.legs))

    def scaled(self, factor: float) -> "OptionStrategy":
        return replace(self, legs=tuple(replace(lg, lots=lg.lots * factor) for lg in self.legs))

    def net_premium(self) -> float:
        """Cash paid to open (positive = debit, negative = credit). Needs every leg's premium."""
        if not self.has_premiums:
            raise ValueError(f"{self.name}: premiums missing for {[lg.key for lg in self.legs if lg.premium is None]}")
        return sum(lg.units * lg.premium for lg in self.legs)


# ------------------------------------------------------------------ builders
def _opt(underlying, expiry, strike, kind, exchange, segment):
    return ContractId.option(exchange, segment, underlying, expiry, strike, kind)


def _leg(underlying, expiry, strike, kind, side, lots, lot_size, multiplier, exchange, segment, label,
         premiums=None):
    c = _opt(underlying, expiry, strike, kind, exchange, segment)
    p = (premiums or {}).get(label)
    return OptionLeg(c, side, lots, lot_size, multiplier, p, label)


def _common(kw):
    return dict(lots=kw.pop("lots", 1), lot_size=kw.pop("lot_size", 1.0), multiplier=kw.pop("multiplier", 1.0),
                exchange=kw.pop("exchange", "NSE"), segment=kw.pop("segment", "NFO"), premiums=kw.pop("premiums", None))


def _make(name, underlying, expiry, specs, notes="", **kw):
    """specs: [(label, strike, 'CE'|'PE', side, lot ratio)]."""
    c = _common(kw)
    if kw:
        raise TypeError(f"unexpected arguments {sorted(kw)}")
    legs = [_leg(underlying, expiry, k, t, s, c["lots"] * ratio, c["lot_size"], c["multiplier"], c["exchange"],
                 c["segment"], label, c["premiums"]) for label, k, t, s, ratio in specs]
    return OptionStrategy(name, tuple(legs), notes)


def _ordered(name, *strikes):
    if any(not a < b for a, b in zip(strikes, strikes[1:])):
        raise ValueError(f"{name}: strikes must be strictly increasing, got {strikes}")


def long_call(underlying, expiry, strike, **kw):
    return _make("long call", underlying, expiry, [("call", strike, "CE", +1, 1)], **kw)


def short_call(underlying, expiry, strike, **kw):
    return _make("short call", underlying, expiry, [("call", strike, "CE", -1, 1)], **kw)


def long_put(underlying, expiry, strike, **kw):
    return _make("long put", underlying, expiry, [("put", strike, "PE", +1, 1)], **kw)


def short_put(underlying, expiry, strike, **kw):
    return _make("short put", underlying, expiry, [("put", strike, "PE", -1, 1)], **kw)


def bull_call_spread(underlying, expiry, lower, upper, **kw):
    _ordered("bull call spread", lower, upper)
    return _make("bull call spread", underlying, expiry,
                 [("long call", lower, "CE", +1, 1), ("short call", upper, "CE", -1, 1)], **kw)


def bear_call_spread(underlying, expiry, lower, upper, **kw):
    _ordered("bear call spread", lower, upper)
    return _make("bear call spread", underlying, expiry,
                 [("short call", lower, "CE", -1, 1), ("long call", upper, "CE", +1, 1)], **kw)


def bull_put_spread(underlying, expiry, lower, upper, **kw):
    _ordered("bull put spread", lower, upper)
    return _make("bull put spread", underlying, expiry,
                 [("long put", lower, "PE", +1, 1), ("short put", upper, "PE", -1, 1)], **kw)


def bear_put_spread(underlying, expiry, lower, upper, **kw):
    _ordered("bear put spread", lower, upper)
    return _make("bear put spread", underlying, expiry,
                 [("short put", lower, "PE", -1, 1), ("long put", upper, "PE", +1, 1)], **kw)


def long_straddle(underlying, expiry, strike, **kw):
    return _make("long straddle", underlying, expiry, [("call", strike, "CE", +1, 1), ("put", strike, "PE", +1, 1)], **kw)


def short_straddle(underlying, expiry, strike, **kw):
    return _make("short straddle", underlying, expiry, [("call", strike, "CE", -1, 1), ("put", strike, "PE", -1, 1)], **kw)


def long_strangle(underlying, expiry, put_strike, call_strike, **kw):
    _ordered("long strangle", put_strike, call_strike)
    return _make("long strangle", underlying, expiry,
                 [("put", put_strike, "PE", +1, 1), ("call", call_strike, "CE", +1, 1)], **kw)


def short_strangle(underlying, expiry, put_strike, call_strike, **kw):
    _ordered("short strangle", put_strike, call_strike)
    return _make("short strangle", underlying, expiry,
                 [("put", put_strike, "PE", -1, 1), ("call", call_strike, "CE", -1, 1)], **kw)


def iron_condor(underlying, expiry, long_put_strike, short_put_strike, short_call_strike, long_call_strike, **kw):
    """Short iron condor: credit, profit between the short strikes, defined risk."""
    _ordered("iron condor", long_put_strike, short_put_strike, short_call_strike, long_call_strike)
    return _make("iron condor", underlying, expiry,
                 [("long put", long_put_strike, "PE", +1, 1), ("short put", short_put_strike, "PE", -1, 1),
                  ("short call", short_call_strike, "CE", -1, 1), ("long call", long_call_strike, "CE", +1, 1)], **kw)


def butterfly(underlying, expiry, lower, middle, upper, option_type="CE", side=+1, **kw):
    """Long (side=+1) or short (side=-1) butterfly: 1 x lower, -2 x middle, 1 x upper (calls or puts)."""
    _ordered("butterfly", lower, middle, upper)
    if side not in (1, -1):
        raise ValueError("side must be +1 (long) or -1 (short)")
    t = OptionType.parse(option_type).value
    name = f"{'long' if side > 0 else 'short'} {'call' if t == 'CE' else 'put'} butterfly"
    notes = "" if abs((middle - lower) - (upper - middle)) < 1e-9 else "broken-wing (unequal wings)"
    return _make(name, underlying, expiry,
                 [("lower", lower, t, side, 1), ("middle", middle, t, -side, 2), ("upper", upper, t, side, 1)],
                 notes=notes, **kw)


def custom(name, legs, notes=""):
    """legs: iterable of OptionLeg."""
    return OptionStrategy(name, tuple(legs), notes)


BUILDERS = {
    "long_call": long_call, "short_call": short_call, "long_put": long_put, "short_put": short_put,
    "bull_call_spread": bull_call_spread, "bear_put_spread": bear_put_spread,
    "bull_put_spread": bull_put_spread, "bear_call_spread": bear_call_spread,
    "long_straddle": long_straddle, "short_straddle": short_straddle,
    "long_strangle": long_strangle, "short_strangle": short_strangle,
    "iron_condor": iron_condor, "butterfly": butterfly,
}
