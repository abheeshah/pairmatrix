"""Performance metrics for pairs backtests."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


@dataclass
class PerformanceMetrics:
    total_return: float
    annualized_return: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown: float
    win_rate: float
    avg_hold_days: float
    profit_factor: float
    num_trades: int


def compute_metrics(
    net_ret: pd.Series,
    positions: pd.Series,
    trade_occurs: pd.Series,
) -> PerformanceMetrics:
    equity = (1 + net_ret.fillna(0)).cumprod()
    total_return = float(equity.iloc[-1] - 1.0) if len(equity) else 0.0
    n_years = max(len(net_ret) / TRADING_DAYS_PER_YEAR, 1e-9)
    ann_return = float((1 + total_return) ** (1 / n_years) - 1)

    daily_std = float(net_ret.std())
    sharpe = (
        float(net_ret.mean() / daily_std * np.sqrt(TRADING_DAYS_PER_YEAR))
        if daily_std > 0
        else 0.0
    )

    downside = net_ret[net_ret < 0]
    down_std = float(downside.std()) if len(downside) else 0.0
    sortino = (
        float(net_ret.mean() / down_std * np.sqrt(TRADING_DAYS_PER_YEAR))
        if down_std > 0
        else 0.0
    )

    rolling_peak = equity.cummax()
    drawdown = (equity - rolling_peak) / rolling_peak.replace(0, np.nan)
    max_dd = float(drawdown.min()) if len(drawdown) else 0.0
    calmar = float(ann_return / abs(max_dd)) if max_dd < 0 else 0.0

    num_trades = int(trade_occurs.sum())
    hold_lengths, trade_pnls = _trade_stats(net_ret, positions)
    wins = [p for p in trade_pnls if p > 0]
    losses = [p for p in trade_pnls if p < 0]
    win_rate = float(len(wins) / len(trade_pnls)) if trade_pnls else 0.0
    avg_hold = float(np.mean(hold_lengths)) if hold_lengths else 0.0
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    profit_factor = (
        float(gross_profit / gross_loss) if gross_loss > 0 else float("inf") if gross_profit > 0 else 0.0
    )

    return PerformanceMetrics(
        total_return=total_return,
        annualized_return=ann_return,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        calmar_ratio=calmar,
        max_drawdown=max_dd,
        win_rate=win_rate,
        avg_hold_days=avg_hold,
        profit_factor=profit_factor,
        num_trades=num_trades,
    )


def _trade_stats(
    net_ret: pd.Series, positions: pd.Series
) -> tuple[list[int], list[float]]:
    """Per-trade holding days and PnL from position series."""
    pos = positions.fillna(0).to_numpy()
    rets = net_ret.fillna(0).to_numpy()
    holds: list[int] = []
    pnls: list[float] = []

    i = 0
    n = len(pos)
    while i < n:
        if pos[i] == 0:
            i += 1
            continue
        side = pos[i]
        start = i
        pnl = 0.0
        while i < n and pos[i] == side:
            # PnL attributed on day i uses lagged position; approximate with same-day ret
            # when i > start (entry day has no overnight exposure under lag convention).
            if i > start:
                pnl += rets[i]
            i += 1
        holds.append(i - start)
        pnls.append(pnl)
    return holds, pnls
