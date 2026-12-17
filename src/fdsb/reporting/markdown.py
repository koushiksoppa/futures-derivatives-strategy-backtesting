"""Minimal markdown report writer (no tabulate dependency)."""

from pathlib import Path

import numpy as np
import pandas as pd

from fdsb.config import REPORTS_DIR

PCT_ROWS = {"CAGR", "Volatility", "Max Drawdown", "VaR 99% (1d)", "CVaR 99% (1d)", "Best Month",
            "Worst Month", "Hit Rate", "hit_rate"}


def _fmt(value, pct=False):
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return "-"
        return f"{value * 100:.2f}%" if pct else f"{value:.3f}"
    return str(value)


def df_to_markdown(df: pd.DataFrame, pct_rows=PCT_ROWS, index=True):
    cols = list(df.columns)
    header = ([df.index.name or ""] if index else []) + [str(c) for c in cols]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for idx, row in df.iterrows():
        pct_row = str(idx) in pct_rows
        cells = [_fmt(row[c], pct_row or str(c) in pct_rows) for c in cols]
        lines.append("| " + " | ".join(([str(idx)] if index else []) + cells) + " |")
    return "\n".join(lines)


class Report:
    def __init__(self, title):
        self.parts = [f"# {title}\n"]

    def h2(self, text):
        self.parts.append(f"\n## {text}\n")

    def text(self, text):
        self.parts.append(text + "\n")

    def table(self, df, **kw):
        self.parts.append(df_to_markdown(df, **kw) + "\n")

    def image(self, path, alt=""):
        rel = Path(path).relative_to(REPORTS_DIR).as_posix()
        self.parts.append(f"![{alt}]({rel})\n")

    def save(self, name):
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        path = REPORTS_DIR / f"{name}.md"
        path.write_text("\n".join(self.parts), encoding="utf-8")
        return path
