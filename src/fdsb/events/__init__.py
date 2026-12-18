"""Market-independent historical event data: labels, contract identity, provenance,
raw preservation, exchange calendars and provider adapters.

Builds on the existing tick row schema (``fdsb.tick.schema``) and engine; nothing
here depends on a broker SDK.
"""

from fdsb.events.classification import (
    CandleDataError, DataClass, Granularity, LabelError, is_exchange_tick, reject_candles,
)
from fdsb.events.contracts import ContractId, ContractKind, ContractRegistry, OptionType, UnderlyingAliases
from fdsb.events.provenance import Provenance, SourceFile
from fdsb.events.schema import annotate, check_labels, data_class_of, split_by_contract

__all__ = ["CandleDataError", "DataClass", "Granularity", "LabelError", "is_exchange_tick",
           "reject_candles", "ContractId", "ContractKind", "ContractRegistry", "OptionType", "UnderlyingAliases",
           "Provenance", "SourceFile", "annotate", "check_labels", "data_class_of",
           "split_by_contract"]
