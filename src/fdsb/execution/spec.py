"""Instrument specifications for the multi-instrument execution engine.

``InstrumentSpec`` carries what execution needs per contract: tick size
(limit prices must lie on the grid), lot size and price multiplier (value of
one price point for one lot = ``lot_size * multiplier``), currency, a cost
model and an optional position limit. Quantities in the engine are always
**lots** (contracts), the unit NSE order / trade files and CME use.

Specs are built from the platform's dated sources rather than typed in:
``from_contract_spec`` (CME / ICE table in ``fdsb.contracts``) and
``from_nse_spec`` (``fdsb.india.contracts.NSEContractMaster.spec`` - lot and
tick size as of a date, with the snapshot recorded in ``source``).

Cost model: ``fee(side, lots, price, spec) -> currency``. Any callable with
that signature works, including ``fdsb.trading.costs.ZerodhaFuturesCharges``
(it reads ``spec.lot_size`` and ``spec.multiplier``). The default is a flat
fee per lot.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from fdsb.events.contracts import ContractId


@dataclass(frozen=True)
class InstrumentSpec:
    key: str                                  # contract key, e.g. NSE:NFO:NIFTY:OPT:2026-12-29:26000:CE
    tick_size: float
    lot_size: float = 1.0                     # units per lot (NSE lot size; 1 for CME)
    multiplier: float = 1.0                   # currency per price point per unit (ES: 50)
    currency: str = "USD"
    fee_per_lot: float = 0.0                  # used when ``fee`` is None
    fee: Callable | None = field(default=None, compare=False)
    max_position_lots: float | None = None
    source: str = ""

    def __post_init__(self):
        if not self.tick_size > 0 or not self.lot_size > 0 or not self.multiplier > 0:
            raise ValueError(f"{self.key}: tick size, lot size and multiplier must be positive")
        ContractId.from_key(self.key)          # must be a valid contract key

    @property
    def point_value(self) -> float:
        """Currency value of a one-point price move for one lot."""
        return self.lot_size * self.multiplier

    def cost(self, side: int, lots: float, price: float) -> float:
        if self.fee is not None:
            return float(self.fee(side, lots, price, self))
        return abs(lots) * self.fee_per_lot

    def on_tick(self, price: float) -> bool:
        n = price / self.tick_size
        return math.isclose(n, round(n), rel_tol=0, abs_tol=1e-6)

    @classmethod
    def from_contract_spec(cls, key: str, spec, fee_per_lot: float | None = None, **kw) -> "InstrumentSpec":
        """From ``fdsb.contracts.ContractSpec`` (multiplier, tick size, commission)."""
        return cls(key, spec.tick_size, 1.0, spec.multiplier, spec.currency,
                   spec.commission if fee_per_lot is None else fee_per_lot,
                   source=f"fdsb.contracts:{spec.symbol}", **kw)

    @classmethod
    def from_nse_spec(cls, spec, fee=None, fee_per_lot: float = 0.0, **kw) -> "InstrumentSpec":
        """From ``fdsb.india.contracts.ContractSpec`` (dated lot / tick size)."""
        return cls(spec.contract.key, spec.tick_size, float(spec.lot_size), 1.0, "INR", fee_per_lot, fee,
                   source=spec.source, **kw)
