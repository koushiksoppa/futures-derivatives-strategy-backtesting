"""NSE F&O contract master: identity, dated specifications, token mapping, option chains.

Built on the dated instrument snapshots of ``fdsb.india.instruments``
(``InstrumentMaster``, Kite dump layout). Each listed row becomes an
exchange-independent ``ContractId``:

    instrument_type FUT     -> NSE:NFO:<name>:FUT:<expiry>
    instrument_type CE / PE -> NSE:NFO:<name>:OPT:<expiry>:<strike>:CE|PE
    segment INDICES         -> NSE:IDX:<name>:IDX

Rules:

* Specifications (lot size, tick size) are looked up in the latest snapshot
  taken on or before the date asked for - never from a later snapshot and
  never from a hard-coded table.
* Tokens (``instrument_token``, ``exchange_token``) map to a contract only
  from the snapshot that lists it until its expiry; a token re-used for a
  new contract after that resolves to the new contract (``registry``).
* Weekly / monthly expiries are *inferred* from what is listed (the last
  listed expiry of a calendar month is "monthly"), not from weekday rules,
  because NSE expiry days change by circular. The inference is labelled
  ``basis="inferred"``, ``verified=False`` until authoritative exchange
  contract data is supplied.
* Underlying names come from the dump unless an explicit
  ``UnderlyingAliases`` maps them (e.g. Kite's index name ``NIFTY 50`` to
  ``NIFTY``); the original spelling is kept in ``native_underlying``.
* Rows that are not futures, options or indices (e.g. spread contracts) are
  skipped and counted, never guessed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from fdsb.events.contracts import NO_ALIASES, ContractId, ContractKind, ContractRegistry, UnderlyingAliases
from fdsb.india.instruments import InstrumentMaster

KITE_EXCHANGES = {"NFO": ("NSE", "NFO"), "BFO": ("BSE", "BFO")}
TOKEN_SOURCES = ("kite_instrument_token", "nse_exchange_token")


def contract_from_kite(row, aliases: UnderlyingAliases = NO_ALIASES) -> ContractId | None:
    """``ContractId`` for one Kite instrument-dump row, or None for unsupported types.

    The underlying is ``aliases.canonical(exchange, name)``; without an alias the
    dump's own name is used unchanged."""
    it = str(row["instrument_type"]).upper()
    seg = str(row.get("segment", "")).upper()
    if seg == "INDICES":
        ex = str(row["exchange"]).upper()
        return ContractId.index(ex, aliases.canonical(ex, row["name"]))
    if str(row["exchange"]).upper() not in KITE_EXCHANGES:
        return None
    exchange, segment = KITE_EXCHANGES[str(row["exchange"]).upper()]
    name = aliases.canonical(exchange, row["name"])
    expiry = row["expiry"]
    if expiry is None or (isinstance(expiry, float) and np.isnan(expiry)) or pd.isna(expiry):
        return None
    if it == "FUT":
        return ContractId.future(exchange, segment, name, expiry)
    if it in ("CE", "PE"):
        return ContractId.option(exchange, segment, name, expiry, str(row["strike"]), it)
    return None


@dataclass(frozen=True)
class ContractSpec:
    """Dated specification of one contract (from one instrument snapshot)."""
    contract: ContractId
    lot_size: int
    tick_size: float
    snapshot_date: date
    instrument_token: int
    exchange_token: int
    tradingsymbol: str
    source: str


class NSEContractMaster:
    """Dated F&O contract master over ``InstrumentMaster`` snapshots."""

    def __init__(self, master: InstrumentMaster, aliases: UnderlyingAliases = NO_ALIASES):
        self.master = master
        self.aliases = aliases
        self._tables: dict[date, pd.DataFrame] = {}
        self.skipped: dict[date, int] = {}

    @classmethod
    def from_dumps(cls, dumps: dict, aliases: UnderlyingAliases = NO_ALIASES) -> "NSEContractMaster":
        items = sorted(dumps.items(), key=lambda kv: pd.Timestamp(kv[0]))
        m = InstrumentMaster.from_dump(items[0][1], items[0][0])
        for d, dump in items[1:]:
            m.add_snapshot(dump, d)
        return cls(m, aliases)

    # ------------------------------------------------------------------ snapshot tables
    def snapshot_dates(self) -> list[date]:
        return sorted(self.master.snapshots)

    def _snapshot_date(self, on) -> date:
        on_d = pd.Timestamp(on).date()
        dates = [d for d in self.snapshot_dates() if d <= on_d]
        if not dates:
            raise KeyError(f"no instrument snapshot on or before {on_d}")
        return dates[-1]

    def table(self, on) -> pd.DataFrame:
        """Contracts listed in the snapshot in force on ``on`` with identity and spec columns."""
        snap = self._snapshot_date(on)
        if snap not in self._tables:
            raw = self.master.snapshots[snap]
            ids = [contract_from_kite(r, self.aliases) for r in raw.to_dict("records")]
            keep = np.array([c is not None for c in ids], dtype=bool)
            self.skipped[snap] = int((~keep).sum())
            df = raw[keep].reset_index(drop=True)
            cids = [c for c in ids if c is not None]
            ident = pd.DataFrame([c.columns() for c in cids])
            df = pd.concat([df.drop(columns=["exchange", "segment", "expiry", "strike"]), ident], axis=1)
            df["native_underlying"] = df["name"].astype(str).str.strip()          # exchange spelling, kept
            df["contract"] = cids
            df["snapshot_date"] = snap
            if df["contract_key"].duplicated().any():
                dup = df.loc[df["contract_key"].duplicated(), "contract_key"].iloc[0]
                raise ValueError(f"snapshot {snap} lists {dup} twice")
            self._tables[snap] = df
        return self._tables[snap]

    # ------------------------------------------------------------------ specs
    def spec(self, contract, on) -> ContractSpec:
        key = contract.key if isinstance(contract, ContractId) else str(contract)
        df = self.table(on)
        row = df[df["contract_key"] == key]
        if row.empty:
            raise KeyError(f"{key} is not listed in the snapshot in force on {pd.Timestamp(on).date()}")
        r = row.iloc[0]
        return ContractSpec(r["contract"], int(r["lot_size"]), float(r["tick_size"]), r["snapshot_date"],
                            int(r["instrument_token"]), int(r["exchange_token"]), str(r["tradingsymbol"]),
                            f"instrument snapshot {r['snapshot_date']}")

    # ------------------------------------------------------------------ token mapping
    def registry(self) -> ContractRegistry:
        """Token -> contract, valid from the first snapshot listing it until expiry (inclusive)."""
        reg = ContractRegistry()
        for snap in self.snapshot_dates():
            df = self.table(snap)
            for r in df[["instrument_token", "exchange_token", "contract"]].itertuples(index=False):
                c = r.contract
                valid_to = c.expiry if c.expiry is not None else None
                if valid_to is not None and valid_to < snap:
                    continue                                  # already expired when listed
                reg.register("kite_instrument_token", r.instrument_token, c, snap, valid_to)
                reg.register("nse_exchange_token", r.exchange_token, c, snap, valid_to)
        return reg

    # ------------------------------------------------------------------ expiries and chains
    def expiries(self, underlying, on, kind="OPT") -> list[date]:
        """Listed expiries on or after ``on`` for ``underlying`` (``kind`` OPT or FUT)."""
        df = self.table(on)
        on_d = pd.Timestamp(on).date()
        sel = df[(df["underlying"] == underlying.upper()) & (df["contract_kind"] == ContractKind(kind).value)]
        exp = sorted({date.fromisoformat(e) for e in sel["expiry"].dropna()})
        return [e for e in exp if e >= on_d]

    def classify_expiries(self, underlying, on, kind="OPT", authoritative=None) -> pd.DataFrame:
        """Listed expiries with a weekly / monthly classification and its basis.

        ``monthly_inferred`` is True for the last listed expiry of a calendar
        month. It is an *inference* from what the snapshot lists, not exchange
        contract data: ``basis`` says "inferred" and ``verified`` is False.
        Pass ``authoritative`` ({expiry date: "weekly" | "monthly"}, taken from
        exchange contract data) to set ``expiry_type`` with ``basis`` =
        "authoritative"; ``inference_agrees`` then shows where the inference
        was right. Expiries missing from ``authoritative`` stay inferred.
        """
        exp = self.expiries(underlying, on, kind)
        on_d = pd.Timestamp(on).date()
        month = [(e.year, e.month) for e in exp]
        last = {m: e for m, e in zip(month, exp)}
        df = pd.DataFrame({"expiry": exp,
                           "monthly_inferred": pd.array([last[m] == e for m, e in zip(month, exp)], dtype=bool),
                           "days_to_expiry": [(e - on_d).days for e in exp]})
        df["expiry_type"] = np.where(df["monthly_inferred"], "monthly", "weekly")
        df["basis"] = "inferred"
        df["verified"] = False
        df["inference_agrees"] = pd.array([pd.NA] * len(df), dtype="boolean")
        auth = {pd.Timestamp(k).date(): str(v).lower() for k, v in (authoritative or {}).items()}
        bad = set(auth.values()) - {"weekly", "monthly"}
        if bad:
            raise ValueError(f"authoritative expiry types must be weekly or monthly, got {sorted(bad)}")
        for i, e in enumerate(df["expiry"]):
            if e in auth:
                df.loc[i, ["expiry_type", "basis", "verified"]] = [auth[e], "authoritative", True]
                df.loc[i, "inference_agrees"] = (auth[e] == "monthly") == bool(df.loc[i, "monthly_inferred"])
        return df

    def chain(self, underlying, expiry, on) -> pd.DataFrame:
        """Option chain listed on ``on``: one row per strike with the CE and PE contracts."""
        df = self.table(on)
        exp = pd.Timestamp(expiry).date().isoformat()
        sel = df[(df["underlying"] == underlying.upper()) & (df["contract_kind"] == "OPT") & (df["expiry"] == exp)]
        if sel.empty:
            raise KeyError(f"no {underlying} options expiring {exp} in the snapshot for {on}")
        cols = ["contract_key", "instrument_token", "exchange_token", "tradingsymbol", "lot_size", "tick_size"]
        ce = sel[sel["option_type"] == "CE"].set_index("strike")[cols].add_prefix("ce_")
        pe = sel[sel["option_type"] == "PE"].set_index("strike")[cols].add_prefix("pe_")
        out = ce.join(pe, how="outer").sort_index()
        out.index.name = "strike"
        return out.reset_index()
