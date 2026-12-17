from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

TRADING_DAYS = 252
RISK_FREE_RATE = 0.03  # USD, long-run average used for Sharpe
INITIAL_CAPITAL = 10_000_000  # USD
