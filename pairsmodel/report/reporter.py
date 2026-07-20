"""Console and chart reporting."""

from __future__ import annotations

import logging

import pandas as pd

from pairsmodel.backtest.engine import BacktestResult
from pairsmodel.config import EngineConfig
from pairsmodel.report.explanations import (
    DISCLAIMER,
    SCREEN_FOOTER,
    adf_cue,
    half_life_cue,
    how_to_read_summary,
)
from pairsmodel.report.plotting import save_educational_plot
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
            print(
                f"  ADF p-value           : {coint.adf_pvalue:>10.4f}"
                f"  ({adf_cue(coint.adf_pvalue)})"
            )
            hl = coint.half_life
            hl_str = f"{hl:.1f}" if hl != float("inf") else "inf"
            print(
                f"  Half-life (days)      : {hl_str:>10}"
                f"  ({half_life_cue(hl)})"
            )
        print(divider)
        print("  How to read this")
        print(divider)
        for line in how_to_read_summary():
            print(f"  • {line}")
        print(divider + "\n")

    def print_screen(self, ranked: pd.DataFrame) -> None:
        divider = "=" * 72
        print(f"\n{divider}")
        print("  PAIR SCREEN — RANKED COINTEGRATED PAIRS")
        print(divider)
        if ranked.empty:
            print("  No pairs passed filters.")
            print(f"  {DISCLAIMER}")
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
        print(divider)
        print(f"  {SCREEN_FOOTER}")
        print(f"  {DISCLAIMER}")
        print(divider + "\n")

    def save_plot(
        self, result: BacktestResult, prices: pd.DataFrame
    ) -> None:
        path = save_educational_plot(self.config, result, prices)
        print(f"Performance chart saved → {path}")
