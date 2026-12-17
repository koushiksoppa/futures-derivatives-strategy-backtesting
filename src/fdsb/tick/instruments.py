"""Dated instrument definitions and symbology for individual futures expiries.

* ``InstrumentRegistry`` holds definition records (one row per definition
  message, valid from its ``ts_recv``) and returns the definition in force
  at a given time - tick size, multiplier, expiry, activation, class.
  Every expiry is its own instrument; nothing is spliced or back-adjusted.
* ``SymbologyMap`` resolves venue ``instrument_id`` -> ``raw_symbol`` per
  UTC date, because ids can be re-used for different contracts on
  different days.
* ``select_front_month`` applies an explicit, logged rule (most cleared
  volume on the previous session among outrights, else nearest expiry).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fdsb.contracts import ContractSpec, CONTRACTS

# Default execution economics when only exchange specs are known (read-only use)
_ECONOMICS_BY_ASSET = {"ES": CONTRACTS["ES=F"]}


@dataclass(frozen=True)
class InstrumentInfo:
    instrument_id: int
    raw_symbol: str
    asset: str
    exchange: str
    instrument_class: str
    security_type: str
    tick_size: float
    multiplier: float
    expiration_ns: int
    activation_ns: int
    maturity_year: int
    maturity_month: int
    currency: str
    valid_from_ns: int

    @property
    def is_outright(self):
        return self.instrument_class == "F"

    @property
    def expiration(self):
        return pd.Timestamp(self.expiration_ns, tz="UTC")

    def contract_spec(self, commission=None, initial_margin=None) -> ContractSpec:
        econ = _ECONOMICS_BY_ASSET.get(self.asset)
        return ContractSpec(
            symbol=self.raw_symbol, name=f"{self.asset} {self.raw_symbol}",
            asset_class=econ.asset_class if econ else "Unknown", exchange=self.exchange,
            multiplier=self.multiplier, tick_size=self.tick_size,
            initial_margin=initial_margin if initial_margin is not None else (econ.initial_margin if econ else np.nan),
            commission=commission if commission is not None else (econ.commission if econ else 0.0),
            currency=self.currency or "USD",
        )


class InstrumentRegistry:
    def __init__(self, definitions: pd.DataFrame):
        need = {"instrument_id", "raw_symbol", "valid_from_ns", "tick_size", "multiplier", "expiration_ns"}
        missing = need - set(definitions.columns)
        if missing:
            raise ValueError(f"definition table missing {sorted(missing)}")
        self.defs = definitions.sort_values("valid_from_ns", kind="stable").reset_index(drop=True)

    def _row_to_info(self, r):
        g = lambda k, d=None: r[k] if k in r and pd.notna(r[k]) else d  # noqa: E731
        return InstrumentInfo(
            int(r["instrument_id"]), str(r["raw_symbol"]), str(g("asset", "")), str(g("exchange", "")),
            str(g("instrument_class", "")), str(g("security_type", "")), float(r["tick_size"]),
            float(r["multiplier"]), int(r["expiration_ns"]), int(g("activation_ns", 0)),
            int(g("maturity_year", 0)), int(g("maturity_month", 0)), str(g("currency", "")),
            int(r["valid_from_ns"]))

    def get(self, raw_symbol=None, instrument_id=None, at_ns=None) -> InstrumentInfo:
        d = self.defs
        if raw_symbol is not None:
            d = d[d["raw_symbol"] == raw_symbol]
        if instrument_id is not None:
            d = d[d["instrument_id"] == instrument_id]
        if at_ns is not None:
            d = d[d["valid_from_ns"] <= at_ns]
        if "security_update_action" in d:
            d = d[d["security_update_action"] != "D"]
        if d.empty:
            raise KeyError(f"no definition for symbol={raw_symbol} id={instrument_id} at={at_ns}")
        return self._row_to_info(d.iloc[-1])

    def outrights(self, asset=None, at_ns=None):
        d = self.defs if at_ns is None else self.defs[self.defs["valid_from_ns"] <= at_ns]
        d = d.drop_duplicates("raw_symbol", keep="last")
        if "instrument_class" in d:
            d = d[d["instrument_class"] == "F"]
        if asset is not None and "asset" in d:
            d = d[d["asset"] == asset]
        return [self._row_to_info(r) for _, r in d.sort_values("expiration_ns").iterrows()]


class SymbologyMap:
    """Dated instrument_id -> raw_symbol intervals [start_date, end_date) in UTC dates."""

    def __init__(self, intervals: pd.DataFrame):
        self.intervals = intervals.astype({"instrument_id": "int64"}).reset_index(drop=True)

    @classmethod
    def from_dbn_metadata(cls, metadata):
        """Build from DBN metadata ``mappings`` (stype_out = instrument_id)."""
        rows = []
        for raw, spans in (metadata.mappings or {}).items():
            for sp in spans:
                rows.append({"raw_symbol": raw, "instrument_id": int(sp["symbol"]),
                             "start_date": np.datetime64(sp["start_date"], "D"),
                             "end_date": np.datetime64(sp["end_date"], "D")})
        return cls(pd.DataFrame(rows, columns=["raw_symbol", "instrument_id", "start_date", "end_date"]))

    def resolve(self, instrument_ids, ts_ns) -> np.ndarray:
        ids = np.asarray(instrument_ids, dtype=np.int64)
        days = np.asarray(ts_ns, dtype=np.int64).astype("datetime64[ns]").astype("datetime64[D]")
        out = np.full(len(ids), None, dtype=object)
        for r in self.intervals.itertuples(index=False):
            m = (ids == r.instrument_id) & (days >= r.start_date) & (days < r.end_date)
            out[m] = r.raw_symbol
        return out


def select_front_month(registry: InstrumentRegistry, trade_date, asset="ES", cleared_volume=None):
    """Explicit front-month rule for one trade date.

    1. Among outrights of ``asset`` not yet expired at the trade date, pick
       the one with the largest cleared volume on the previous session
       (``cleared_volume``: Series raw_symbol -> volume, e.g. statistics
       stat_type 6), if provided.
    2. Otherwise the nearest expiry.
    Returns (raw_symbol, reason).
    """
    td_ns = pd.Timestamp(trade_date, tz="UTC").value
    live = [i for i in registry.outrights(asset) if i.expiration_ns > td_ns and i.activation_ns <= td_ns]
    if not live:
        raise KeyError(f"no live {asset} outright on {trade_date}")
    if cleared_volume is not None:
        vols = {i.raw_symbol: float(cleared_volume.get(i.raw_symbol, 0) or 0) for i in live}
        best = max(vols, key=vols.get)
        if vols[best] > 0:
            return best, f"max cleared volume ({vols[best]:,.0f})"
    return live[0].raw_symbol, "nearest expiry (no volume information)"
