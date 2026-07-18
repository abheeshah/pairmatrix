"""Curated watchlist pair screening and ranking."""

from __future__ import annotations

import itertools
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from pairsmodel.config import EngineConfig, ScreenConfig
from pairsmodel.data.loader import DataLoader
from pairsmodel.signals.cointegration import engle_granger

log = logging.getLogger(__name__)


def load_watchlist(path: Path | str) -> list[str]:
    path = Path(path)
    with path.open() as f:
        data = yaml.safe_load(f)
    if isinstance(data, dict):
        tickers = data.get("tickers") or data.get("symbols") or []
    elif isinstance(data, list):
        tickers = data
    else:
        raise ValueError(f"Unrecognized watchlist format in {path}")
    tickers = [str(t).strip().upper() for t in tickers if t]
    if len(tickers) < 2:
        raise ValueError("Watchlist must contain at least 2 tickers")
    return tickers


class PairScreener:
    def __init__(self, config: ScreenConfig | None = None):
        self.config = config or ScreenConfig()

    def screen(self, tickers: list[str] | None = None) -> pd.DataFrame:
        cfg = self.config
        tickers = tickers or load_watchlist(cfg.watchlist_path)

        engine_cfg = EngineConfig(
            ticker_a=tickers[0],
            ticker_b=tickers[1],
            start_date=cfg.start_date,
            end_date=cfg.end_date,
            cache_dir=cfg.cache_dir,
            use_cache=cfg.use_cache,
        )
        prices = DataLoader(engine_cfg).fetch(tickers)
        prices = prices.dropna(how="any")
        if len(prices) < cfg.min_obs:
            raise ValueError(
                f"Insufficient overlapping history: {len(prices)} < {cfg.min_obs}"
            )

        rows = []
        pairs = list(itertools.combinations(tickers, 2))
        log.info("Screening %d pairs from %d tickers", len(pairs), len(tickers))

        for a, b in pairs:
            try:
                log_a = np.log(prices[a])
                log_b = np.log(prices[b])
                coint = engle_granger(log_a, log_b)
                corr = float(log_a.corr(log_b))
                rows.append(
                    {
                        "ticker_a": a,
                        "ticker_b": b,
                        "beta": coint.beta,
                        "adf_pvalue": coint.adf_pvalue,
                        "adf_stat": coint.adf_stat,
                        "half_life": coint.half_life,
                        "corr": corr,
                        "n_obs": coint.n_obs,
                        "residual_std": coint.residual_std,
                    }
                )
            except Exception as exc:
                log.warning("Skipping %s/%s: %s", a, b, exc)

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)
        hl = df["half_life"].replace([np.inf, -np.inf], np.nan)
        mask = (
            (df["adf_pvalue"] <= cfg.max_adf_pvalue)
            & (hl >= cfg.min_half_life)
            & (hl <= cfg.max_half_life)
            & (df["n_obs"] >= cfg.min_obs)
        )
        ranked = df.loc[mask].copy()
        # Prefer low p-value, then shorter half-life
        ranked = ranked.sort_values(
            by=["adf_pvalue", "half_life"], ascending=[True, True]
        ).reset_index(drop=True)
        log.info(
            "Screen complete: %d/%d pairs passed filters",
            len(ranked),
            len(df),
        )
        return ranked
