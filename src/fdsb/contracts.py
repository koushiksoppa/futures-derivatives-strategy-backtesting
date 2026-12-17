"""Futures contract specifications.

Multipliers and tick sizes follow exchange specifications. Margins are
indicative round numbers (exchanges change them frequently) and are only
used to monitor margin utilisation / leverage, not to size positions.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ContractSpec:
    symbol: str
    name: str
    asset_class: str
    exchange: str
    multiplier: float          # currency per 1.0 price point
    tick_size: float           # minimum price increment
    initial_margin: float      # indicative, per contract (USD)
    commission: float = 2.0    # per contract per side (USD)
    currency: str = "USD"

    @property
    def tick_value(self):
        return self.multiplier * self.tick_size

    def notional(self, price):
        return price * self.multiplier


CONTRACTS = {c.symbol: c for c in [
    # equity index
    ContractSpec("ES=F", "E-mini S&P 500", "Equity", "CME", 50, 0.25, 15_000),
    ContractSpec("NQ=F", "E-mini Nasdaq-100", "Equity", "CME", 20, 0.25, 21_000),
    ContractSpec("YM=F", "E-mini Dow", "Equity", "CBOT", 5, 1.0, 11_000),
    ContractSpec("RTY=F", "E-mini Russell 2000", "Equity", "CME", 50, 0.10, 8_000),
    # rates
    ContractSpec("ZN=F", "10Y T-Note", "Rates", "CBOT", 1_000, 1 / 64, 2_200),
    ContractSpec("ZB=F", "30Y T-Bond", "Rates", "CBOT", 1_000, 1 / 32, 4_400),
    ContractSpec("ZF=F", "5Y T-Note", "Rates", "CBOT", 1_000, 1 / 128, 1_500),
    # energy
    ContractSpec("CL=F", "WTI Crude Oil", "Energy", "NYMEX", 1_000, 0.01, 6_500),
    ContractSpec("NG=F", "Henry Hub Natural Gas", "Energy", "NYMEX", 10_000, 0.001, 4_500),
    # metals
    ContractSpec("GC=F", "Gold", "Metals", "COMEX", 100, 0.10, 10_000),
    ContractSpec("SI=F", "Silver", "Metals", "COMEX", 5_000, 0.005, 15_000),
    ContractSpec("HG=F", "Copper", "Metals", "COMEX", 25_000, 0.0005, 6_000),
    # agriculture (quoted in cents/bushel -> $0.01 * 5000 bu = $50 per point)
    ContractSpec("ZC=F", "Corn", "Agriculture", "CBOT", 50, 0.25, 1_200),
    ContractSpec("ZW=F", "Wheat", "Agriculture", "CBOT", 50, 0.25, 1_800),
    ContractSpec("ZS=F", "Soybeans", "Agriculture", "CBOT", 50, 0.25, 2_200),
    # FX
    ContractSpec("6E=F", "Euro FX", "FX", "CME", 125_000, 0.00005, 2_500),
    ContractSpec("6J=F", "Japanese Yen", "FX", "CME", 12_500_000, 0.0000005, 3_500),
    ContractSpec("6B=F", "British Pound", "FX", "CME", 62_500, 0.0001, 2_200),
    ContractSpec("6A=F", "Australian Dollar", "FX", "CME", 100_000, 0.00005, 1_800),
    # India (NSE) index derivatives - lot sizes as contract multipliers
    ContractSpec("NIFTY", "NIFTY 50 Futures", "Equity", "NSE", 75, 0.05, 120_000, 0.5, "INR"),
    ContractSpec("BANKNIFTY", "Bank NIFTY Futures", "Equity", "NSE", 35, 0.05, 110_000, 0.5, "INR"),
]}


def get_contract(symbol) -> ContractSpec:
    try:
        return CONTRACTS[symbol]
    except KeyError as exc:
        raise KeyError(f"No contract spec for {symbol!r}") from exc


def by_asset_class():
    groups = {}
    for spec in CONTRACTS.values():
        groups.setdefault(spec.asset_class, []).append(spec.symbol)
    return groups
