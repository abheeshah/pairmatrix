"""Configuration dataclasses for the pairs trading engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class EngineConfig:
    ticker_a: str = "PEP"
    ticker_b: str = "KO"
    start_date: str = "2015-01-01"
    end_date: str = "2025-01-01"
    roll_window: int = 21
    hedge_window: int = 60  # rolling OLS lookback for beta
    z_entry: float = 2.0
    z_exit: float = 0.0
    z_stop: Optional[float] = 3.5  # stop if |z| exceeds this; None disables
    max_hold_days: Optional[int] = 42  # None disables
    trading_cost_bps: float = 5.0  # commission round-trip per leg
    slippage_bps: float = 1.0  # extra slippage per leg on position change
    use_dollar_neutral: bool = True
    output_png: Path = Path("pairs_trading_performance.png")
    output_report: Path = Path("pairs_trading_report.md")
    write_report: bool = True
    cache_dir: Path = Path("data/cache")
    use_cache: bool = True


@dataclass
class WalkForwardConfig:
    train_days: int = 252
    test_days: int = 63
    step_days: int = 63
    tune_z_entry: bool = False
    z_entry_grid: tuple[float, ...] = (1.5, 2.0, 2.5)


@dataclass
class ScreenConfig:
    watchlist_path: Path = Path("watchlists/consumer_staples.yml")
    start_date: str = "2015-01-01"
    end_date: str = "2025-01-01"
    min_obs: int = 252
    max_adf_pvalue: float = 0.05
    max_half_life: float = 60.0
    min_half_life: float = 1.0
    cache_dir: Path = Path("data/cache")
    use_cache: bool = True
