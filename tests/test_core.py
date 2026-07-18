"""Unit tests for hedge ratio, cointegration, backtester, and screener."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pairsmodel.backtest.engine import Backtester
from pairsmodel.config import EngineConfig
from pairsmodel.screen.ranker import PairScreener, load_watchlist
from pairsmodel.signals.cointegration import engle_granger, half_life_ou
from pairsmodel.signals.hedge import rolling_ols_beta
from pairsmodel.signals.spread import SpreadCalculator


def _make_cointegrated_prices(
    n: int = 500,
    beta: float = 1.3,
    seed: int = 42,
) -> pd.DataFrame:
    """Synthetic cointegrated pair with known beta."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-01", periods=n)
    # Common factor + idiosyncratic noise
    common = np.cumsum(rng.normal(0, 0.01, n))
    log_b = 4.0 + common + np.cumsum(rng.normal(0, 0.002, n))
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = 0.9 * spread[t - 1] + rng.normal(0, 0.01)
    log_a = beta * log_b + spread + 0.5
    prices = pd.DataFrame(
        {
            "AAA": np.exp(log_a),
            "BBB": np.exp(log_b),
        },
        index=dates,
    )
    return prices


def test_rolling_ols_beta_no_lookahead():
    prices = _make_cointegrated_prices()
    log_a = np.log(prices["AAA"])
    log_b = np.log(prices["BBB"])
    window = 60
    beta = rolling_ols_beta(log_a, log_b, window)

    # beta[t] must equal OLS on [t-window+1, t] only
    t = 200
    ys = log_a.iloc[t - window + 1 : t + 1].to_numpy()
    xs = log_b.iloc[t - window + 1 : t + 1].to_numpy()
    x_mean, y_mean = xs.mean(), ys.mean()
    expected = ((xs - x_mean) * (ys - y_mean)).sum() / ((xs - x_mean) ** 2).sum()
    assert beta.iloc[t] == pytest.approx(expected, rel=1e-9)

    # Changing future data must not change beta[t]
    log_a2 = log_a.copy()
    log_a2.iloc[t + 1 :] *= 1.5
    beta2 = rolling_ols_beta(log_a2, log_b, window)
    assert beta.iloc[t] == pytest.approx(beta2.iloc[t], rel=1e-12)


def test_spread_uses_lagged_beta():
    prices = _make_cointegrated_prices()
    cfg = EngineConfig(
        ticker_a="AAA",
        ticker_b="BBB",
        hedge_window=60,
        roll_window=21,
        use_cache=False,
    )
    df = SpreadCalculator(cfg).compute(prices)
    assert "beta" in df.columns
    assert df["beta"].notna().all()
    # Beta should be near true 1.3
    assert abs(df["beta"].median() - 1.3) < 0.35


def test_engle_granger_detects_cointegration():
    prices = _make_cointegrated_prices()
    result = engle_granger(np.log(prices["AAA"]), np.log(prices["BBB"]))
    assert result.adf_pvalue < 0.05
    assert abs(result.beta - 1.3) < 0.25
    assert result.half_life > 0
    assert result.half_life < 100


def test_half_life_mean_reverting():
    rng = np.random.default_rng(0)
    s = pd.Series(dtype=float)
    x = 0.0
    vals = []
    for _ in range(400):
        x = 0.85 * x + rng.normal(0, 1)
        vals.append(x)
    s = pd.Series(vals)
    hl = half_life_ou(s)
    # AR(1) phi≈0.85 → theta≈-0.15 → hl ≈ ln2/0.15 ≈ 4.6
    assert 2 < hl < 20


def test_backtester_costs_and_positions():
    prices = _make_cointegrated_prices(n=400)
    cfg = EngineConfig(
        ticker_a="AAA",
        ticker_b="BBB",
        hedge_window=40,
        roll_window=21,
        z_entry=1.5,
        z_exit=0.0,
        z_stop=4.0,
        max_hold_days=30,
        trading_cost_bps=5.0,
        slippage_bps=1.0,
        use_dollar_neutral=True,
        use_cache=False,
    )
    signal = SpreadCalculator(cfg).compute(prices)
    result = Backtester(cfg).run(signal, prices)
    assert len(result.equity_curve) == len(signal)
    assert result.num_trades >= 0
    assert result.positions.isin([-1.0, 0.0, 1.0]).all()
    assert np.isfinite(result.sharpe_ratio)
    assert result.sortino_ratio == result.sortino_ratio  # not NaN


def test_stop_loss_exits():
    """Force a stop by constructing extreme z and verifying flat after stop."""
    dates = pd.bdate_range("2020-01-01", periods=50)
    z = pd.Series(-2.5, index=dates)  # stay below exit so mean-revert doesn't fire
    z.iloc[:5] = 0.0
    z.iloc[5] = -2.5  # enter long
    z.iloc[10] = -4.0  # stop
    cfg = EngineConfig(z_entry=2.0, z_exit=0.0, z_stop=3.5, max_hold_days=None)
    pos = Backtester(cfg)._generate_positions(z)
    assert pos.iloc[5] == 1.0
    assert pos.iloc[10] == 0.0


def test_max_hold_exits():
    dates = pd.bdate_range("2020-01-01", periods=30)
    # Hold in band (-entry, exit) so only max-hold triggers exit
    z = pd.Series(-1.0, index=dates)
    z.iloc[0] = -2.5  # enter
    cfg = EngineConfig(z_entry=2.0, z_exit=0.0, z_stop=None, max_hold_days=5)
    pos = Backtester(cfg)._generate_positions(z)
    assert pos.iloc[0] == 1.0
    # hold_days increments each bar in position; on day 5 hold_days==5 → exit
    assert pos.iloc[5] == 0.0
    # Same-bar re-entry blocked; next bar can re-enter only if |z|>=entry
    assert pos.iloc[6] == 0.0  # z=-1.0, below entry threshold


def test_load_watchlist(tmp_path: Path):
    path = tmp_path / "wl.yml"
    path.write_text("tickers:\n  - PEP\n  - KO\n  - PG\n")
    tickers = load_watchlist(path)
    assert tickers == ["PEP", "KO", "PG"]


def test_screener_ranks_cointegrated_pair(tmp_path: Path, monkeypatch):
    prices = _make_cointegrated_prices(n=400)
    rng = np.random.default_rng(99)
    prices["CCC"] = np.exp(np.cumsum(rng.normal(0, 0.02, len(prices))) + 4.0)

    from pairsmodel.config import ScreenConfig
    import pairsmodel.screen.ranker as ranker_mod

    class FakeLoader:
        def __init__(self, config):
            self.config = config

        def fetch(self, tickers=None):
            return prices

    monkeypatch.setattr(ranker_mod, "DataLoader", FakeLoader)
    cfg = ScreenConfig(
        watchlist_path=tmp_path / "w.yml",
        min_obs=100,
        max_adf_pvalue=0.1,
        max_half_life=80.0,
        use_cache=False,
    )
    (tmp_path / "w.yml").write_text("tickers: [AAA, BBB, CCC]\n")
    ranked = PairScreener(cfg).screen(["AAA", "BBB", "CCC"])

    assert not ranked.empty
    top = ranked.iloc[0]
    assert {top["ticker_a"], top["ticker_b"]} == {"AAA", "BBB"}
