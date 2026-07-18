"""Walk-forward out-of-sample backtesting."""

from __future__ import annotations

import logging
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from pairsmodel.backtest.engine import BacktestResult, Backtester
from pairsmodel.backtest.metrics import compute_metrics
from pairsmodel.config import EngineConfig, WalkForwardConfig
from pairsmodel.signals.spread import SpreadCalculator

log = logging.getLogger(__name__)


@dataclass
class WalkForwardResult:
    oos_equity: pd.Series = field(default_factory=pd.Series)
    oos_returns: pd.Series = field(default_factory=pd.Series)
    oos_positions: pd.Series = field(default_factory=pd.Series)
    fold_summaries: list[dict] = field(default_factory=list)
    total_return: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown: float = 0.0
    num_folds: int = 0


class WalkForwardBacktester:
    def __init__(
        self,
        config: EngineConfig,
        wf_config: WalkForwardConfig | None = None,
    ):
        self.config = config
        self.wf_config = wf_config or WalkForwardConfig()

    def run(self, prices: pd.DataFrame) -> WalkForwardResult:
        cfg = self.config
        wfc = self.wf_config
        dates = prices.index
        n = len(dates)
        need = wfc.train_days + wfc.test_days
        if n < need:
            raise ValueError(
                f"Need at least {need} days for walk-forward; have {n}"
            )

        oos_rets: list[pd.Series] = []
        oos_pos: list[pd.Series] = []
        fold_summaries: list[dict] = []

        start = 0
        fold = 0
        while start + need <= n:
            train_slice = dates[start : start + wfc.train_days]
            test_slice = dates[
                start + wfc.train_days : start + wfc.train_days + wfc.test_days
            ]
            train_prices = prices.loc[train_slice]
            # Include train+test for signal warm-up continuity on test window
            window_prices = prices.loc[dates[start : start + need]]

            fold_cfg = deepcopy(cfg)
            if wfc.tune_z_entry:
                fold_cfg.z_entry = self._tune_z_entry(train_prices, fold_cfg)

            calc = SpreadCalculator(fold_cfg)
            signal_df = calc.compute(window_prices)
            test_signal = signal_df.loc[signal_df.index.isin(test_slice)]
            if test_signal.empty:
                start += wfc.step_days
                continue

            bt = Backtester(fold_cfg)
            result = bt.run(test_signal, window_prices)
            oos_rets.append(result.net_returns)
            oos_pos.append(result.positions)
            fold_summaries.append(
                {
                    "fold": fold,
                    "train_start": str(train_slice[0].date()),
                    "train_end": str(train_slice[-1].date()),
                    "test_start": str(test_slice[0].date()),
                    "test_end": str(test_slice[-1].date()),
                    "z_entry": fold_cfg.z_entry,
                    "sharpe": result.sharpe_ratio,
                    "total_return": result.total_return,
                    "num_trades": result.num_trades,
                }
            )
            fold += 1
            start += wfc.step_days

        if not oos_rets:
            raise ValueError("Walk-forward produced no out-of-sample folds")

        oos_returns = pd.concat(oos_rets).sort_index()
        # Deduplicate overlapping folds if step < test (keep first)
        oos_returns = oos_returns[~oos_returns.index.duplicated(keep="first")]
        oos_positions = pd.concat(oos_pos).sort_index()
        oos_positions = oos_positions[~oos_positions.index.duplicated(keep="first")]

        equity = (1 + oos_returns.fillna(0)).cumprod()
        trade_occurs = oos_positions.shift(1).fillna(0).diff().abs() > 0
        metrics = compute_metrics(oos_returns, oos_positions, trade_occurs)

        log.info(
            "Walk-forward complete — %d folds | OOS Sharpe: %.3f | OOS Return: %.2f%%",
            fold,
            metrics.sharpe_ratio,
            metrics.total_return * 100,
        )

        return WalkForwardResult(
            oos_equity=equity,
            oos_returns=oos_returns,
            oos_positions=oos_positions,
            fold_summaries=fold_summaries,
            total_return=metrics.total_return,
            sharpe_ratio=metrics.sharpe_ratio,
            max_drawdown=metrics.max_drawdown,
            num_folds=fold,
        )

    def _tune_z_entry(self, train_prices: pd.DataFrame, cfg: EngineConfig) -> float:
        best_z = cfg.z_entry
        best_sharpe = -np.inf
        for z in self.wf_config.z_entry_grid:
            trial = deepcopy(cfg)
            trial.z_entry = z
            calc = SpreadCalculator(trial)
            try:
                sig = calc.compute(train_prices)
                if sig.empty:
                    continue
                res = Backtester(trial).run(sig, train_prices)
                if res.sharpe_ratio > best_sharpe:
                    best_sharpe = res.sharpe_ratio
                    best_z = z
            except Exception:
                continue
        return best_z


def backtest_result_from_walkforward(
    wf: WalkForwardResult, signal_df: pd.DataFrame
) -> BacktestResult:
    """Adapt walk-forward OOS series into a BacktestResult for reporting."""
    aligned_z = signal_df["z_score"].reindex(wf.oos_equity.index)
    aligned_spread = signal_df["spread"].reindex(wf.oos_equity.index)
    aligned_beta = (
        signal_df["beta"].reindex(wf.oos_equity.index)
        if "beta" in signal_df.columns
        else pd.Series(dtype=float)
    )
    trade_occurs = wf.oos_positions.shift(1).fillna(0).diff().abs() > 0
    metrics = compute_metrics(wf.oos_returns, wf.oos_positions, trade_occurs)
    return BacktestResult(
        equity_curve=wf.oos_equity,
        positions=wf.oos_positions,
        z_score=aligned_z,
        spread=aligned_spread,
        beta=aligned_beta,
        net_returns=wf.oos_returns,
        total_return=metrics.total_return,
        annualized_return=metrics.annualized_return,
        sharpe_ratio=metrics.sharpe_ratio,
        sortino_ratio=metrics.sortino_ratio,
        calmar_ratio=metrics.calmar_ratio,
        max_drawdown=metrics.max_drawdown,
        win_rate=metrics.win_rate,
        avg_hold_days=metrics.avg_hold_days,
        profit_factor=metrics.profit_factor,
        num_trades=metrics.num_trades,
        metrics=metrics,
    )
