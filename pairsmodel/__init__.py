"""Statistical arbitrage pairs trading research engine."""

from pairsmodel.config import EngineConfig, ScreenConfig, WalkForwardConfig
from pairsmodel.engine import PairsTradingEngine

__all__ = [
    "EngineConfig",
    "ScreenConfig",
    "WalkForwardConfig",
    "PairsTradingEngine",
]

__version__ = "0.2.0"
