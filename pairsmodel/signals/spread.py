"""Spread and rolling Z-score construction."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from pairsmodel.config import EngineConfig
from pairsmodel.signals.cointegration import engle_granger
from pairsmodel.signals.hedge import lag_series, rolling_ols_beta

log = logging.getLogger(__name__)


class SpreadCalculator:
    """Computes hedge-ratio log-price spread and rolling Z-score."""

    def __init__(self, config: EngineConfig):
        self.config = config

    def compute(self, prices: pd.DataFrame) -> pd.DataFrame:
        cfg = self.config
        log.info(
            "Computing hedge-ratio spread (hedge_window=%d, z_window=%d)",
            cfg.hedge_window,
            cfg.roll_window,
        )

        log_a = np.log(prices[cfg.ticker_a])
        log_b = np.log(prices[cfg.ticker_b])

        beta_raw = rolling_ols_beta(log_a, log_b, cfg.hedge_window)
        # Lag beta so today's tradeable spread uses yesterday's estimate
        beta = lag_series(beta_raw, 1)

        df = pd.DataFrame(index=prices.index)
        df["log_a"] = log_a
        df["log_b"] = log_b
        df["beta"] = beta
        df["spread"] = df["log_a"] - df["beta"] * df["log_b"]

        df["roll_mean"] = df["spread"].rolling(cfg.roll_window).mean()
        df["roll_std"] = df["spread"].rolling(cfg.roll_window).std(ddof=1)
        df["z_score"] = (df["spread"] - df["roll_mean"]) / df["roll_std"]

        df.dropna(inplace=True)
        log.info("Signal computation complete. %d rows after warm-up drop.", len(df))
        return df

    def diagnose(self, prices: pd.DataFrame):
        """Full-sample Engle–Granger diagnostics (reporting only)."""
        cfg = self.config
        log_a = np.log(prices[cfg.ticker_a])
        log_b = np.log(prices[cfg.ticker_b])
        return engle_granger(log_a, log_b)
