"""Vectorized-ish pairs backtester with realistic costs and risk exits."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from pairsmodel.backtest.metrics import PerformanceMetrics, compute_metrics
from pairsmodel.config import EngineConfig

log = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    equity_curve: pd.Series = field(default_factory=pd.Series)
    positions: pd.Series = field(default_factory=pd.Series)
    z_score: pd.Series = field(default_factory=pd.Series)
    spread: pd.Series = field(default_factory=pd.Series)
    beta: pd.Series = field(default_factory=pd.Series)
    net_returns: pd.Series = field(default_factory=pd.Series)
    total_return: float = 0.0
    annualized_return: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    max_drawdown: float = 0.0
    win_rate: float = 0.0
    avg_hold_days: float = 0.0
    profit_factor: float = 0.0
    num_trades: int = 0
    metrics: PerformanceMetrics | None = None


class Backtester:
    """
    Position convention:
        +1  → long A / short B  (spread expected to widen back up)
        -1  → short A / long B  (spread expected to mean-revert down)
         0  → flat
    """

    def __init__(self, config: EngineConfig):
        self.config = config

    def run(
        self, signal_df: pd.DataFrame, prices: pd.DataFrame
    ) -> BacktestResult:
        cfg = self.config
        log.info(
            "Running backtest (entry |z|=%.1f, exit z=%.1f, stop=%s, max_hold=%s)",
            cfg.z_entry,
            cfg.z_exit,
            cfg.z_stop,
            cfg.max_hold_days,
        )

        z = signal_df["z_score"]
        spread = signal_df["spread"]
        beta = signal_df["beta"] if "beta" in signal_df.columns else pd.Series(1.0, index=z.index)

        raw_signal = self._generate_positions(z)
        aligned = prices.loc[signal_df.index]
        ret_a = aligned[cfg.ticker_a].pct_change()
        ret_b = aligned[cfg.ticker_b].pct_change()

        position_lagged = raw_signal.shift(1).fillna(0)

        if cfg.use_dollar_neutral:
            # Equal dollar long/short: portfolio return ≈ 0.5*(pos*ret_a - pos*ret_b)
            # With pos in {-1,0,1}: long spread → +0.5 ret_a - 0.5 ret_b
            gross_ret = position_lagged * 0.5 * (ret_a - ret_b)
        else:
            gross_ret = position_lagged * (ret_a - ret_b)

        trade_occurs = position_lagged.diff().abs() > 0
        # Cost per leg * 2 legs; include commission + slippage
        cost_per_leg = (cfg.trading_cost_bps + cfg.slippage_bps) / 10_000
        # Position change of 1 (0→1) touches 2 legs; change of 2 (long→short) touches 4 legs
        turnover = position_lagged.diff().abs().fillna(0)
        # Each unit of |Δpos| flips one unit of each leg notionally → 2 legs * |Δpos|
        # For dollar-neutral, notional per leg is 0.5 of gross book.
        leg_notional = 0.5 if cfg.use_dollar_neutral else 1.0
        trade_cost = turnover * 2 * leg_notional * cost_per_leg

        net_ret = gross_ret.fillna(0) - trade_cost
        equity_curve = (1 + net_ret).cumprod()

        metrics = compute_metrics(net_ret, raw_signal, trade_occurs)

        log.info(
            "Backtest complete — Total Return: %.2f%%  |  Sharpe: %.3f  |  MaxDD: %.2f%%",
            metrics.total_return * 100,
            metrics.sharpe_ratio,
            metrics.max_drawdown * 100,
        )

        return BacktestResult(
            equity_curve=equity_curve,
            positions=raw_signal,
            z_score=z,
            spread=spread,
            beta=beta,
            net_returns=net_ret,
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

    def _generate_positions(self, z: pd.Series) -> pd.Series:
        cfg = self.config
        position = 0.0
        hold_days = 0
        signals = []

        for z_val in z:
            if not np.isfinite(z_val):
                signals.append(position)
                continue

            exited_today = False
            if position != 0:
                hold_days += 1
                stop_hit = cfg.z_stop is not None and abs(z_val) >= cfg.z_stop
                max_hold_hit = (
                    cfg.max_hold_days is not None and hold_days >= cfg.max_hold_days
                )
                mean_revert_exit = (
                    (position == 1 and z_val >= cfg.z_exit)
                    or (position == -1 and z_val <= cfg.z_exit)
                )
                if stop_hit or max_hold_hit or mean_revert_exit:
                    position = 0.0
                    hold_days = 0
                    exited_today = True

            # Do not re-enter on the same bar as an exit
            if position == 0 and not exited_today:
                if z_val >= cfg.z_entry:
                    position = -1.0
                    hold_days = 0
                elif z_val <= -cfg.z_entry:
                    position = 1.0
                    hold_days = 0

            signals.append(position)

        return pd.Series(signals, index=z.index, name="position")
