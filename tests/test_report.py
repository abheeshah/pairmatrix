"""Tests for explanations, educational plots, and report artifacts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pairsmodel.backtest.engine import BacktestResult
from pairsmodel.config import EngineConfig
from pairsmodel.report.artifact import write_report
from pairsmodel.report.explanations import METRICS, PARAMS, SIGNALS, how_to_read_summary
from pairsmodel.report.plotting import save_educational_plot
from pairsmodel.report.reporter import Reporter
from pairsmodel.signals.cointegration import CointegrationResult


def _synthetic_result(n: int = 120) -> tuple[BacktestResult, pd.DataFrame, EngineConfig]:
    dates = pd.bdate_range("2020-01-01", periods=n)
    rng = np.random.default_rng(0)
    prices = pd.DataFrame(
        {
            "AAA": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))),
            "BBB": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))),
        },
        index=dates,
    )
    z = pd.Series(rng.normal(0, 1, n), index=dates)
    z.iloc[40:55] = 2.5
    z.iloc[70:85] = -2.5
    pos = pd.Series(0.0, index=dates)
    pos.iloc[40:55] = -1.0
    pos.iloc[70:85] = 1.0
    spread = pd.Series(rng.normal(0, 0.02, n), index=dates)
    equity = (1 + pd.Series(rng.normal(0.0002, 0.005, n), index=dates)).cumprod()
    result = BacktestResult(
        equity_curve=equity,
        positions=pos,
        z_score=z,
        spread=spread,
        beta=pd.Series(1.0, index=dates),
        net_returns=equity.pct_change().fillna(0),
        total_return=float(equity.iloc[-1] - 1),
        annualized_return=0.05,
        sharpe_ratio=0.8,
        sortino_ratio=1.0,
        calmar_ratio=0.6,
        max_drawdown=-0.12,
        win_rate=0.55,
        avg_hold_days=10.0,
        profit_factor=1.4,
        num_trades=4,
    )
    cfg = EngineConfig(
        ticker_a="AAA",
        ticker_b="BBB",
        start_date="2020-01-01",
        end_date="2020-06-01",
        use_cache=False,
        write_report=True,
    )
    return result, prices, cfg


def test_glossary_covers_printed_metrics():
    expected_metrics = {
        "total_return",
        "annualized_return",
        "sharpe_ratio",
        "sortino_ratio",
        "calmar_ratio",
        "max_drawdown",
        "win_rate",
        "avg_hold_days",
        "profit_factor",
        "num_trades",
    }
    assert expected_metrics <= set(METRICS)
    assert {"hedge_beta", "adf_pvalue", "half_life"} <= set(SIGNALS)
    assert {"roll_window", "hedge_window", "z_entry", "z_exit"} <= set(PARAMS)
    assert len(how_to_read_summary()) >= 3


def test_save_plot_writes_png(tmp_path: Path):
    result, prices, cfg = _synthetic_result()
    out = tmp_path / "chart.png"
    cfg.output_png = out
    path = save_educational_plot(cfg, result, prices, out_path=out)
    assert path.exists()
    assert path.stat().st_size > 1000


def test_write_report_md_and_html(tmp_path: Path):
    result, prices, cfg = _synthetic_result()
    chart = tmp_path / "chart.png"
    save_educational_plot(cfg, result, prices, out_path=chart)
    md_path = tmp_path / "report.md"
    coint = CointegrationResult(
        beta=1.1,
        adf_stat=-3.5,
        adf_pvalue=0.01,
        half_life=12.0,
        n_obs=120,
        residual_std=0.02,
    )
    md, html = write_report(
        cfg,
        result,
        coint=coint,
        chart_path=chart,
        report_path=md_path,
    )
    assert md.exists() and html.exists()
    md_text = md.read_text(encoding="utf-8")
    html_text = html.read_text(encoding="utf-8")
    assert "AAA" in md_text and "BBB" in md_text
    assert "chart.png" in md_text
    assert "AAA" in html_text and "chart.png" in html_text
    assert "ADF" in md_text or "p-value" in md_text.lower() or "ADF p-value" in md_text


def test_reporter_print_stats_includes_how_to_read(capsys):
    result, prices, cfg = _synthetic_result()
    coint = CointegrationResult(
        beta=1.0,
        adf_stat=-4.0,
        adf_pvalue=0.02,
        half_life=15.0,
        n_obs=100,
        residual_std=0.01,
    )
    Reporter(cfg).print_stats(result, coint=coint)
    out = capsys.readouterr().out
    assert "How to read this" in out
    assert "likely mean-reverting" in out
    assert "not investment advice" in out.lower() or "Research" in out
