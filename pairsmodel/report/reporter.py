"""Console and chart reporting."""

from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import pandas as pd

from pairsmodel.backtest.engine import BacktestResult
from pairsmodel.config import EngineConfig
from pairsmodel.signals.cointegration import CointegrationResult

log = logging.getLogger(__name__)


class Reporter:
    def __init__(self, config: EngineConfig):
        self.config = config

    def print_stats(
        self,
        result: BacktestResult,
        coint: CointegrationResult | None = None,
        title: str = "PAIRS TRADING ENGINE — PERFORMANCE SUMMARY",
    ) -> None:
        cfg = self.config
        divider = "=" * 52
        print(f"\n{divider}")
        print(f"  {title}")
        print(
            f"  {cfg.ticker_a} / {cfg.ticker_b}  |  "
            f"{cfg.start_date} → {cfg.end_date}"
        )
        print(divider)
        print(f"  Total Return          : {result.total_return * 100:>10.2f} %")
        print(f"  Annualized Return     : {result.annualized_return * 100:>10.2f} %")
        print(f"  Sharpe Ratio (ann.)   : {result.sharpe_ratio:>10.3f}")
        print(f"  Sortino Ratio (ann.)  : {result.sortino_ratio:>10.3f}")
        print(f"  Calmar Ratio          : {result.calmar_ratio:>10.3f}")
        print(f"  Max Drawdown          : {result.max_drawdown * 100:>10.2f} %")
        print(f"  Win Rate              : {result.win_rate * 100:>10.1f} %")
        print(f"  Avg Hold (days)       : {result.avg_hold_days:>10.1f}")
        pf = result.profit_factor
        pf_str = f"{pf:>10.2f}" if pf != float("inf") else f"{'inf':>10}"
        print(f"  Profit Factor         : {pf_str}")
        print(f"  Number of Trades      : {result.num_trades:>10d}")
        print(f"  Rolling Window        : {cfg.roll_window:>10d}  days")
        print(f"  Hedge Window         : {cfg.hedge_window:>10d}  days")
        print(
            f"  Z-Score Entry / Exit  :  ±{cfg.z_entry:.1f}  /  {cfg.z_exit:.1f}"
        )
        if cfg.z_stop is not None:
            print(f"  Z-Score Stop          : {cfg.z_stop:>10.1f}")
        if cfg.max_hold_days is not None:
            print(f"  Max Hold Days         : {cfg.max_hold_days:>10d}")
        if coint is not None:
            print(divider)
            print(f"  Hedge β (full sample) : {coint.beta:>10.4f}")
            print(f"  ADF p-value           : {coint.adf_pvalue:>10.4f}")
            hl = coint.half_life
            hl_str = f"{hl:>10.1f}" if hl != float("inf") else f"{'inf':>10}"
            print(f"  Half-life (days)      : {hl_str}")
        print(divider + "\n")

    def print_screen(self, ranked: pd.DataFrame) -> None:
        divider = "=" * 72
        print(f"\n{divider}")
        print("  PAIR SCREEN — RANKED COINTEGRATED PAIRS")
        print(divider)
        if ranked.empty:
            print("  No pairs passed filters.")
            print(divider + "\n")
            return
        display = ranked.copy()
        display["half_life"] = display["half_life"].map(
            lambda x: f"{x:.1f}" if x != float("inf") else "inf"
        )
        cols = [
            "ticker_a",
            "ticker_b",
            "beta",
            "adf_pvalue",
            "half_life",
            "corr",
            "n_obs",
        ]
        print(display[cols].to_string(index=True, float_format=lambda v: f"{v:.4f}"))
        print(divider + "\n")

    def save_plot(
        self, result: BacktestResult, prices: pd.DataFrame
    ) -> None:
        cfg = self.config
        fig = plt.figure(figsize=(14, 10), facecolor="#0d1117")
        fig.suptitle(
            f"Statistical Arbitrage — {cfg.ticker_a} / {cfg.ticker_b}",
            color="white",
            fontsize=14,
            fontweight="bold",
            y=0.98,
        )

        gs = gridspec.GridSpec(4, 1, figure=fig, hspace=0.55)
        ax_price = fig.add_subplot(gs[0])
        ax_spread = fig.add_subplot(gs[1])
        ax_zscore = fig.add_subplot(gs[2])
        ax_equity = fig.add_subplot(gs[3])

        for ax in [ax_price, ax_spread, ax_zscore, ax_equity]:
            ax.set_facecolor("#161b22")
            ax.tick_params(colors="grey", labelsize=8)
            for spine in ax.spines.values():
                spine.set_edgecolor("#30363d")
            ax.yaxis.label.set_color("grey")
            ax.xaxis.label.set_color("grey")
            ax.title.set_color("white")

        idx = result.z_score.dropna().index
        if len(idx) == 0:
            idx = result.equity_curve.index
        aligned = prices.reindex(idx).dropna(how="any")
        if aligned.empty:
            aligned = prices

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
        ax_price.set_title("Normalized Price (Base = 1.0)", fontsize=9)
        ax_price.legend(
            fontsize=8,
            facecolor="#21262d",
            labelcolor="white",
            framealpha=0.8,
            loc="upper left",
        )

        ax_spread.plot(result.spread, color="#d2a8ff", lw=0.8, label="Hedge Spread")
        ax_spread.set_title("Hedge-Ratio Log-Price Spread", fontsize=9)
        ax_spread.legend(
            fontsize=8, facecolor="#21262d", labelcolor="white", framealpha=0.8
        )

        ax_zscore.plot(result.z_score, color="#79c0ff", lw=0.8, label="Z-Score")
        ax_zscore.axhline(
            cfg.z_entry, color="#3fb950", lw=0.9, ls="--", label=f"+{cfg.z_entry}"
        )
        ax_zscore.axhline(
            -cfg.z_entry, color="#f85149", lw=0.9, ls="--", label=f"-{cfg.z_entry}"
        )
        ax_zscore.axhline(0, color="grey", lw=0.6, ls=":")
        if cfg.z_stop is not None:
            ax_zscore.axhline(cfg.z_stop, color="#ffa657", lw=0.7, ls=":")
            ax_zscore.axhline(-cfg.z_stop, color="#ffa657", lw=0.7, ls=":")
        ax_zscore.fill_between(
            result.z_score.index,
            cfg.z_entry,
            result.z_score,
            where=(result.z_score >= cfg.z_entry),
            alpha=0.15,
            color="#3fb950",
        )
        ax_zscore.fill_between(
            result.z_score.index,
            -cfg.z_entry,
            result.z_score,
            where=(result.z_score <= -cfg.z_entry),
            alpha=0.15,
            color="#f85149",
        )
        ax_zscore.set_title("Rolling Z-Score with Entry Bands", fontsize=9)
        ax_zscore.legend(
            fontsize=8,
            facecolor="#21262d",
            labelcolor="white",
            framealpha=0.8,
            ncol=3,
        )

        ax_equity.plot(
            result.equity_curve, color="#ffa657", lw=1.2, label="Strategy NAV"
        )
        ax_equity.axhline(1.0, color="grey", lw=0.6, ls=":")
        ax_equity.fill_between(
            result.equity_curve.index,
            1.0,
            result.equity_curve,
            where=(result.equity_curve >= 1.0),
            alpha=0.15,
            color="#3fb950",
        )
        ax_equity.fill_between(
            result.equity_curve.index,
            1.0,
            result.equity_curve,
            where=(result.equity_curve < 1.0),
            alpha=0.15,
            color="#f85149",
        )
        stats_text = (
            f"Total Ret: {result.total_return * 100:.1f}%  |  "
            f"Sharpe: {result.sharpe_ratio:.2f}  |  "
            f"MaxDD: {result.max_drawdown * 100:.1f}%"
        )
        ax_equity.set_title(f"Equity Curve  ({stats_text})", fontsize=9)
        ax_equity.legend(
            fontsize=8, facecolor="#21262d", labelcolor="white", framealpha=0.8
        )

        out_path = cfg.output_png
        fig.savefig(
            out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor()
        )
        plt.close(fig)
        log.info("Performance chart saved → %s", out_path.resolve())
