"""Price data loading with optional local CSV cache."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

from pairsmodel.config import EngineConfig

log = logging.getLogger(__name__)


class DataLoader:
    def __init__(self, config: EngineConfig):
        self.config = config

    def _cache_path(self, tickers: list[str]) -> Path:
        key = "_".join(sorted(tickers))
        start = self.config.start_date.replace("-", "")
        end = self.config.end_date.replace("-", "")
        return self.config.cache_dir / f"{key}_{start}_{end}.csv"

    def fetch(self, tickers: list[str] | None = None) -> pd.DataFrame:
        cfg = self.config
        tickers = tickers or [cfg.ticker_a, cfg.ticker_b]
        tickers = list(dict.fromkeys(tickers))  # preserve order, unique

        cache_path = self._cache_path(tickers)
        if cfg.use_cache and cache_path.exists():
            log.info("Loading cached prices from %s", cache_path)
            prices = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            missing = [t for t in tickers if t not in prices.columns]
            if not missing and not prices.empty:
                return prices[tickers].dropna(how="all")

        log.info(
            "Fetching %s from %s to %s via yfinance",
            tickers,
            cfg.start_date,
            cfg.end_date,
        )
        try:
            raw = yf.download(
                tickers,
                start=cfg.start_date,
                end=cfg.end_date,
                auto_adjust=True,
                progress=False,
            )
        except Exception as exc:
            log.error("yfinance download failed: %s", exc)
            raise

        if isinstance(raw.columns, pd.MultiIndex):
            prices = raw["Close"].copy()
        else:
            # Single ticker edge case
            prices = raw[["Close"]].rename(columns={"Close": tickers[0]})

        prices = prices.reindex(columns=tickers).dropna(how="all")
        if prices.empty:
            raise ValueError(
                "Downloaded price data is empty — check tickers / date range."
            )

        if cfg.use_cache:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            prices.to_csv(cache_path)
            log.info("Cached prices → %s", cache_path.resolve())

        log.info("Loaded %d trading days of price data", len(prices))
        return prices
