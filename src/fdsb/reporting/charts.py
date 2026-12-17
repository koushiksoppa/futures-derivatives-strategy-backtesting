"""Chart helpers - every function saves a PNG and returns its path."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fdsb.analytics.metrics import drawdown  # noqa: E402
from fdsb.config import FIGURES_DIR  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
})


def save(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = Path(FIGURES_DIR) / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def equity_drawdown(returns: dict, name, title, log=True):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1.2]})
    for k, r in returns.items():
        a1.plot((1 + r.fillna(0)).cumprod(), label=k, lw=1.1)
        a2.plot(drawdown(r) * 100, lw=0.8)
    if log:
        a1.set_yscale("log")
    a1.set_title(title)
    a1.legend(fontsize=8, loc="upper left")
    a2.set_ylabel("Drawdown %")
    return save(fig, name)


def bar(series, name, title, xlabel=""):
    fig, ax = plt.subplots(figsize=(8, max(3, 0.32 * len(series) + 1)))
    s = series.sort_values()
    ax.barh([str(i) for i in s.index], s.values, color=np.where(s.values >= 0, "#27ae60", "#c0392b"))
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    return save(fig, name)


def grouped_bar(df, name, title, ylabel=""):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    df.plot(kind="bar", ax=ax, width=0.8)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=20)
    return save(fig, name)


def lines(df, name, title, ylabel="", logy=False):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for c in df.columns:
        ax.plot(df.index, df[c], label=str(c), lw=1)
    if logy:
        ax.set_yscale("log")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    return save(fig, name)


def cumulative_attribution(attr: pd.DataFrame, name, title):
    fig, ax = plt.subplots(figsize=(11, 5))
    for c in attr.columns:
        ax.plot(attr.index, attr[c].cumsum() / 1e6, label=c, lw=1.1)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Cumulative P&L ($m)")
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=4)
    return save(fig, name)


def iv_vs_rv(df, name):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    a1.plot(df.index, df["implied"] * 100, label="ATM implied (VIX x 0.9)", lw=0.9)
    a1.plot(df.index, df["realised"] * 100, label="Realised next 21d", lw=0.9)
    a1.set_ylabel("vol %")
    a1.legend(fontsize=8)
    a1.set_title("S&P 500: implied vs subsequently realised volatility")
    a2.fill_between(df.index, 0, df["premium"] * 100, where=df["premium"] >= 0, color="#27ae60", alpha=0.6)
    a2.fill_between(df.index, 0, df["premium"] * 100, where=df["premium"] < 0, color="#c0392b", alpha=0.6)
    a2.set_ylabel("IV - RV (vol pts)")
    return save(fig, name)


def term_structure_demo(spot, raw, back, ratio, held, name):
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(spot.index, spot, label="Spot", color="black", lw=0.9)
    ax.plot(raw.index, raw, label="Raw splice (roll gaps)", lw=0.9)
    ax.plot(back.index, back, label="Back-adjusted", lw=0.9)
    ax.plot(ratio.index, ratio, label="Ratio-adjusted", lw=0.9, ls="--")
    rolls = held.index[held.ne(held.shift()) & held.shift().notna()]
    for d in rolls:
        ax.axvline(d, color="grey", lw=0.3, alpha=0.5)
    ax.set_title("Continuous contract construction (synthetic contango market)")
    ax.legend(fontsize=8)
    return save(fig, name)


def latency_curve(sweep, name):
    fig, ax = plt.subplots(figsize=(8, 4))
    x = [str(i) for i in sweep.index]
    ax.plot(x, sweep["net_per_trade"], marker="o", label="net $/trade")
    ax.plot(x, sweep["avg_gross_ticks"] * 12.5, marker="s", label="gross $/trade")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("latency (ms)")
    ax.set_ylabel("$ per contract")
    ax.set_title("Order-book imbalance strategy: edge vs latency")
    ax.legend(fontsize=8)
    return save(fig, name)


def heatmap(table, name, title, fmt="{:.1f}"):
    fig, ax = plt.subplots(figsize=(7, 4))
    vals = table.to_numpy(dtype=float)
    im = ax.imshow(vals, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(table.shape[1]), [str(c) for c in table.columns])
    ax.set_yticks(range(table.shape[0]), [str(i) for i in table.index])
    ax.set_xlabel(table.columns.name or "")
    ax.set_ylabel(table.index.name or "")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            ax.text(j, i, fmt.format(vals[i, j]), ha="center", va="center", fontsize=8)
    ax.grid(False)
    fig.colorbar(im, ax=ax)
    ax.set_title(title)
    return save(fig, name)


# ------------------------------------------------------------------ tick engine / simulation
def mc_fan(paths, initial, name, title, n_show=60):
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(paths.shape[1])
    for q_lo, q_hi, a in ((1, 99, 0.15), (5, 95, 0.25), (25, 75, 0.35)):
        ax.fill_between(x, np.percentile(paths, q_lo, axis=0) - initial,
                        np.percentile(paths, q_hi, axis=0) - initial, alpha=a, color="#2980b9",
                        label=f"{q_lo}-{q_hi}th pct", lw=0)
    for p in paths[:n_show]:
        ax.plot(x, p - initial, color="grey", lw=0.3, alpha=0.4)
    ax.plot(x, np.median(paths, axis=0) - initial, color="black", lw=1.2, label="median")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("trade #")
    ax.set_ylabel("cumulative P&L ($)")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper left")
    return save(fig, name)


def histograms(series: dict, name, title, xlabel):
    fig, axes = plt.subplots(1, len(series), figsize=(5.5 * len(series), 3.8))
    axes = np.atleast_1d(axes)
    for ax, (label, vals) in zip(axes, series.items()):
        ax.hist(vals, bins=60, color="#34495e", alpha=0.85)
        for q in (5, 50, 95):
            ax.axvline(np.percentile(vals, q), color="#c0392b", ls="--", lw=0.8)
        ax.set_title(label, fontsize=9)
        ax.set_xlabel(xlabel)
    fig.suptitle(title)
    return save(fig, name)


def ci_bars(table, name, title):
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(table) + 1.5))
    y = np.arange(len(table))
    ax.errorbar(table["estimate"], y, xerr=[table["estimate"] - table["ci_low"],
                                             table["ci_high"] - table["estimate"]],
                fmt="o", color="#2c3e50", capsize=4)
    ax.set_yticks(y, table.index)
    ax.axvline(0, color="grey", lw=0.6)
    ax.set_title(title)
    return save(fig, name)


def tornado(df, name, title, base_value):
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(df) + 1.5))
    vals = df["net_pnl"].to_numpy() - base_value
    ax.barh(df["label"], vals, color=np.where(vals >= 0, "#27ae60", "#c0392b"))
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("change in net P&L vs base ($)")
    ax.set_title(title)
    return save(fig, name)
