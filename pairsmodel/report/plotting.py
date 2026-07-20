"""Educational performance charts for pairs backtests."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pairsmodel.backtest.engine import BacktestResult
from pairsmodel.config import EngineConfig
from pairsmodel.report.explanations import POSITION_CONVENTION

log = logging.getLogger(__name__)


def _style_axes(axes: list) -> None:
    for ax in axes:
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="grey", labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")
        ax.yaxis.label.set_color("grey")
        ax.xaxis.label.set_color("grey")
        ax.title.set_color("white")


def _legend(ax) -> None:
    ax.legend(
        fontsize=7,
        facecolor="#21262d",
        labelcolor="white",
        framealpha=0.8,
        loc="upper left",
    )


def _position_change_points(positions: pd.Series) -> tuple[pd.Index, pd.Index]:
    """Return entry and exit timestamps from position series."""
    pos = positions.fillna(0)
    diff = pos.diff()
    # First bar: treat non-zero as entry
    entries = pos.index[(diff.abs() > 0) & (pos.abs() > 0)]
    if len(pos) and pos.iloc[0] != 0:
        entries = entries.union(pd.Index([pos.index[0]]))
    exits = pos.index[(diff.abs() > 0) & (pos == 0)]
    return entries, exits


def save_educational_plot(
    config: EngineConfig,
    result: BacktestResult,
    prices: pd.DataFrame,
    out_path: Path | None = None,
) -> Path:
    """Write annotated multi-panel PNG; return path written."""
    cfg = config
    out_path = Path(out_path or cfg.output_png)

    fig = plt.figure(figsize=(14, 12), facecolor="#0d1117")
    fig.suptitle(
        f"Statistical Arbitrage — {cfg.ticker_a} / {cfg.ticker_b}",
        color="white",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    gs = gridspec.GridSpec(5, 1, figure=fig, hspace=0.55, height_ratios=[1, 1, 1.15, 1.15, 0.7])
    ax_price = fig.add_subplot(gs[0])
    ax_spread = fig.add_subplot(gs[1])
    ax_zscore = fig.add_subplot(gs[2])
    ax_equity = fig.add_subplot(gs[3])
    ax_dd = fig.add_subplot(gs[4])
    _style_axes([ax_price, ax_spread, ax_zscore, ax_equity, ax_dd])

    idx = result.z_score.dropna().index
    if len(idx) == 0:
        idx = result.equity_curve.index
    aligned = prices.reindex(idx).dropna(how="any")
    if aligned.empty:
        aligned = prices

    # --- Panel 1: normalized prices ---
    ax_price.plot(
        aligned[cfg.ticker_a] / aligned[cfg.ticker_a].iloc[0],
        color="#58a6ff",
        lw=1.0,
        label=cfg.ticker_a,
    )
    ax_price.plot(
        aligned[cfg.ticker_b] / aligned[cfg.ticker_b].iloc[0],
        color="#f78166",
        lw=1.0,
        label=cfg.ticker_b,
    )
    ax_price.set_title(
        "Normalized Price (Base = 1.0) — individual stock growth (not the trade)",
        fontsize=9,
    )
    _legend(ax_price)

    # --- Panel 2: spread ---
    spread = result.spread.reindex(idx)
    ax_spread.plot(spread, color="#d2a8ff", lw=0.8, label="Hedge Spread")
    if spread.notna().any():
        ax_spread.axhline(
            float(spread.mean()),
            color="grey",
            lw=0.7,
            ls="--",
            label="Sample mean",
        )
    ax_spread.axhline(0, color="#484f58", lw=0.5, ls=":")
    ax_spread.set_title(
        "Hedge-Ratio Log-Price Spread — residual gap the strategy trades",
        fontsize=9,
    )
    _legend(ax_spread)

    # --- Panel 3: z-score + positions ---
    z = result.z_score
    pos = result.positions.reindex(z.index).fillna(0)
    ax_zscore.plot(z, color="#79c0ff", lw=0.8, label="Z-Score")
    ax_zscore.axhline(
        cfg.z_entry, color="#3fb950", lw=0.9, ls="--", label=f"+entry {cfg.z_entry}"
    )
    ax_zscore.axhline(
        -cfg.z_entry, color="#f85149", lw=0.9, ls="--", label=f"-entry {cfg.z_entry}"
    )
    ax_zscore.axhline(
        cfg.z_exit, color="#a5d6ff", lw=0.7, ls="-.", label=f"exit {cfg.z_exit}"
    )
    if cfg.z_exit != 0:
        ax_zscore.axhline(-cfg.z_exit, color="#a5d6ff", lw=0.7, ls="-.")
    ax_zscore.axhline(0, color="grey", lw=0.6, ls=":")
    if cfg.z_stop is not None:
        ax_zscore.axhline(cfg.z_stop, color="#ffa657", lw=0.7, ls=":", label=f"stop ±{cfg.z_stop}")
        ax_zscore.axhline(-cfg.z_stop, color="#ffa657", lw=0.7, ls=":")

    ax_zscore.fill_between(
        z.index,
        cfg.z_entry,
        z,
        where=(z >= cfg.z_entry),
        alpha=0.12,
        color="#3fb950",
    )
    ax_zscore.fill_between(
        z.index,
        -cfg.z_entry,
        z,
        where=(z <= -cfg.z_entry),
        alpha=0.12,
        color="#f85149",
    )
    # Position shading (fixed vertical span; ylim set after markers)
    z_finite = z.dropna()
    pad = 0.5
    if len(z_finite):
        y_lo = float(min(z_finite.min(), -cfg.z_entry, -(cfg.z_stop or cfg.z_entry)) - pad)
        y_hi = float(max(z_finite.max(), cfg.z_entry, (cfg.z_stop or cfg.z_entry)) + pad)
    else:
        y_lo, y_hi = -4.0, 4.0
    ax_zscore.fill_between(
        pos.index,
        y_lo,
        y_hi,
        where=(pos > 0),
        alpha=0.08,
        color="#3fb950",
        label="Long A / short B",
    )
    ax_zscore.fill_between(
        pos.index,
        y_lo,
        y_hi,
        where=(pos < 0),
        alpha=0.08,
        color="#f85149",
        label="Short A / long B",
    )

    entries, exits = _position_change_points(pos)
    if len(entries):
        ez = z.reindex(entries).dropna()
        if len(ez):
            ax_zscore.scatter(
                ez.index, ez.values, marker="^", s=28, color="#3fb950", zorder=5, label="Entry"
            )
    if len(exits):
        xz = z.reindex(exits).dropna()
        if len(xz):
            ax_zscore.scatter(
                xz.index, xz.values, marker="v", s=28, color="#f85149", zorder=5, label="Exit"
            )

    ax_zscore.set_ylim(y_lo, y_hi)
    ax_zscore.set_title(
        "Rolling Z-Score — bands, position shading, entry/exit markers",
        fontsize=9,
    )
    ax_zscore.legend(
        fontsize=6,
        facecolor="#21262d",
        labelcolor="white",
        framealpha=0.8,
        ncol=4,
        loc="upper left",
    )

    # --- Panel 4: equity + buy-and-hold ---
    equity = result.equity_curve
    ax_equity.plot(equity, color="#ffa657", lw=1.2, label="Strategy NAV")
    bh_a = aligned[cfg.ticker_a] / aligned[cfg.ticker_a].iloc[0]
    bh_b = aligned[cfg.ticker_b] / aligned[cfg.ticker_b].iloc[0]
    bh_eq = 0.5 * (bh_a + bh_b)
    # Align BH to equity index
    bh_a_e = bh_a.reindex(equity.index).ffill()
    bh_eq_e = bh_eq.reindex(equity.index).ffill()
    ax_equity.plot(bh_a_e, color="#58a6ff", lw=0.8, alpha=0.7, label=f"Buy&Hold {cfg.ticker_a}")
    ax_equity.plot(
        bh_eq_e, color="#8b949e", lw=0.8, alpha=0.7, ls="--", label="Buy&Hold equal A+B"
    )
    ax_equity.axhline(1.0, color="grey", lw=0.6, ls=":")
    ax_equity.fill_between(
        equity.index,
        1.0,
        equity,
        where=(equity >= 1.0),
        alpha=0.12,
        color="#3fb950",
    )
    ax_equity.fill_between(
        equity.index,
        1.0,
        equity,
        where=(equity < 1.0),
        alpha=0.12,
        color="#f85149",
    )
    stats_text = (
        f"Total Ret: {result.total_return * 100:.1f}%  |  "
        f"Sharpe: {result.sharpe_ratio:.2f}  |  "
        f"MaxDD: {result.max_drawdown * 100:.1f}%"
    )
    ax_equity.set_title(
        f"Equity Curve vs buy-and-hold  ({stats_text})",
        fontsize=9,
    )
    _legend(ax_equity)

    # --- Panel 5: drawdown ---
    if len(equity):
        peak = equity.cummax()
        dd = (equity - peak) / peak.replace(0, np.nan)
        ax_dd.fill_between(dd.index, 0, dd, color="#f85149", alpha=0.35, label="Drawdown")
        ax_dd.plot(dd, color="#f85149", lw=0.7)
    ax_dd.set_title("Strategy Drawdown (peak-to-trough)", fontsize=9)
    ax_dd.set_ylabel("DD")
    _legend(ax_dd)

    fig.text(
        0.5,
        0.01,
        POSITION_CONVENTION,
        ha="center",
        va="bottom",
        color="#8b949e",
        fontsize=8,
    )

    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    log.info("Performance chart saved → %s", out_path.resolve())
    return out_path.resolve()
