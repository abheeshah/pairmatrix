"""Markdown + HTML report artifacts for a completed backtest."""

from __future__ import annotations

import html
import logging
from pathlib import Path
from typing import Any, Optional

from pairsmodel.backtest.engine import BacktestResult
from pairsmodel.config import EngineConfig
from pairsmodel.report.explanations import (
    DISCLAIMER,
    METRICS,
    PARAMS,
    POSITION_CONVENTION,
    SIGNALS,
    STRATEGY_SUMMARY,
    adf_cue,
    half_life_cue,
    how_to_read_summary,
)
from pairsmodel.signals.cointegration import CointegrationResult

log = logging.getLogger(__name__)


def _pf_str(pf: float) -> str:
    return "inf" if pf == float("inf") else f"{pf:.2f}"


def _hl_str(hl: float) -> str:
    return "inf" if hl == float("inf") else f"{hl:.1f}"


def write_report(
    config: EngineConfig,
    result: BacktestResult,
    coint: CointegrationResult | None = None,
    chart_path: Path | None = None,
    report_path: Path | None = None,
    walk_forward_folds: Optional[list[dict[str, Any]]] = None,
) -> tuple[Path, Path]:
    """Write Markdown and HTML reports. Returns (md_path, html_path)."""
    cfg = config
    md_path = Path(report_path or cfg.output_report)
    html_path = md_path.with_suffix(".html")
    chart_path = Path(chart_path or cfg.output_png)
    # Relative image path from report directory
    try:
        img_rel = Path(chart_path).resolve().relative_to(md_path.resolve().parent)
    except ValueError:
        img_rel = Path(chart_path).name

    md = _render_markdown(cfg, result, coint, img_rel, walk_forward_folds)
    html_body = _render_html(cfg, result, coint, img_rel, walk_forward_folds)

    md_path.write_text(md, encoding="utf-8")
    html_path.write_text(html_body, encoding="utf-8")
    log.info("Report saved → %s and %s", md_path.resolve(), html_path.resolve())
    return md_path.resolve(), html_path.resolve()


def _perf_rows(result: BacktestResult) -> list[tuple[str, str, str]]:
    rows = [
        ("total_return", f"{result.total_return * 100:.2f}%"),
        ("annualized_return", f"{result.annualized_return * 100:.2f}%"),
        ("sharpe_ratio", f"{result.sharpe_ratio:.3f}"),
        ("sortino_ratio", f"{result.sortino_ratio:.3f}"),
        ("calmar_ratio", f"{result.calmar_ratio:.3f}"),
        ("max_drawdown", f"{result.max_drawdown * 100:.2f}%"),
        ("win_rate", f"{result.win_rate * 100:.1f}%"),
        ("avg_hold_days", f"{result.avg_hold_days:.1f}"),
        ("profit_factor", _pf_str(result.profit_factor)),
        ("num_trades", str(result.num_trades)),
    ]
    out: list[tuple[str, str, str]] = []
    for key, value in rows:
        exp = METRICS[key]
        out.append((exp.label, value, exp.blurb))
    return out


def _param_rows(cfg: EngineConfig) -> list[tuple[str, str, str]]:
    pairs = [
        ("roll_window", str(cfg.roll_window)),
        ("hedge_window", str(cfg.hedge_window)),
        ("z_entry", f"±{cfg.z_entry}"),
        ("z_exit", str(cfg.z_exit)),
        ("z_stop", str(cfg.z_stop) if cfg.z_stop is not None else "disabled"),
        (
            "max_hold_days",
            str(cfg.max_hold_days) if cfg.max_hold_days is not None else "disabled",
        ),
        ("trading_cost_bps", str(cfg.trading_cost_bps)),
        ("slippage_bps", str(cfg.slippage_bps)),
        ("dollar_neutral", "yes" if cfg.use_dollar_neutral else "no"),
    ]
    out: list[tuple[str, str, str]] = []
    for key, value in pairs:
        exp = PARAMS[key]
        out.append((exp.label, value, exp.blurb))
    return out


def _render_markdown(
    cfg: EngineConfig,
    result: BacktestResult,
    coint: CointegrationResult | None,
    img_rel: Path,
    folds: Optional[list[dict[str, Any]]],
) -> str:
    lines: list[str] = [
        f"# Pairs Trading Report — {cfg.ticker_a} / {cfg.ticker_b}",
        "",
        f"**Period:** {cfg.start_date} → {cfg.end_date}",
        "",
        "## What this strategy does",
        "",
        STRATEGY_SUMMARY,
        "",
        POSITION_CONVENTION,
        "",
        f"![Performance chart]({img_rel.as_posix()})",
        "",
        "## Performance",
        "",
        "| Metric | Value | Meaning |",
        "| --- | --- | --- |",
    ]
    for label, value, blurb in _perf_rows(result):
        lines.append(f"| {label} | {value} | {blurb} |")

    lines.extend(["", "## How to read this", ""])
    for bullet in how_to_read_summary():
        lines.append(f"- {bullet}")

    if coint is not None:
        lines.extend(
            [
                "",
                "## Cointegration diagnostics",
                "",
                "| Signal | Value | Meaning |",
                "| --- | --- | --- |",
                f"| {SIGNALS['hedge_beta'].label} | {coint.beta:.4f} | {SIGNALS['hedge_beta'].blurb} |",
                f"| {SIGNALS['adf_pvalue'].label} | {coint.adf_pvalue:.4f} ({adf_cue(coint.adf_pvalue)}) | {SIGNALS['adf_pvalue'].blurb} |",
                f"| {SIGNALS['half_life'].label} | {_hl_str(coint.half_life)} ({half_life_cue(coint.half_life)}) | {SIGNALS['half_life'].blurb} |",
            ]
        )

    lines.extend(
        [
            "",
            "## Parameters",
            "",
            "| Parameter | Value | Meaning |",
            "| --- | --- | --- |",
        ]
    )
    for label, value, blurb in _param_rows(cfg):
        lines.append(f"| {label} | {value} | {blurb} |")

    if folds:
        lines.extend(
            [
                "",
                "## Walk-forward folds (out-of-sample)",
                "",
                "| Fold | Test window | z_entry | Sharpe | Total return |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for fold in folds:
            lines.append(
                f"| {fold['fold']} | {fold['test_start']}→{fold['test_end']} | "
                f"{fold['z_entry']} | {fold['sharpe']:.2f} | "
                f"{fold['total_return'] * 100:.1f}% |"
            )

    lines.extend(["", f"*{DISCLAIMER}*", ""])
    return "\n".join(lines)


def _render_html(
    cfg: EngineConfig,
    result: BacktestResult,
    coint: CointegrationResult | None,
    img_rel: Path,
    folds: Optional[list[dict[str, Any]]],
) -> str:
    def esc(s: str) -> str:
        return html.escape(s)

    rows_perf = "".join(
        f"<tr><td>{esc(label)}</td><td>{esc(value)}</td>"
        f"<td>{esc(blurb)}</td></tr>"
        for label, value, blurb in _perf_rows(result)
    )
    rows_param = "".join(
        f"<tr><td>{esc(label)}</td><td>{esc(value)}</td>"
        f"<td>{esc(blurb)}</td></tr>"
        for label, value, blurb in _param_rows(cfg)
    )
    how = "".join(f"<li>{esc(b)}</li>" for b in how_to_read_summary())

    coint_block = ""
    if coint is not None:
        coint_block = f"""
<h2>Cointegration diagnostics</h2>
<table>
<thead><tr><th>Signal</th><th>Value</th><th>Meaning</th></tr></thead>
<tbody>
<tr><td>{esc(SIGNALS['hedge_beta'].label)}</td><td>{coint.beta:.4f}</td><td>{esc(SIGNALS['hedge_beta'].blurb)}</td></tr>
<tr><td>{esc(SIGNALS['adf_pvalue'].label)}</td><td>{coint.adf_pvalue:.4f} ({esc(adf_cue(coint.adf_pvalue))})</td><td>{esc(SIGNALS['adf_pvalue'].blurb)}</td></tr>
<tr><td>{esc(SIGNALS['half_life'].label)}</td><td>{esc(_hl_str(coint.half_life))} ({esc(half_life_cue(coint.half_life))})</td><td>{esc(SIGNALS['half_life'].blurb)}</td></tr>
</tbody>
</table>
"""

    folds_block = ""
    if folds:
        fold_rows = "".join(
            f"<tr><td>{f['fold']}</td><td>{esc(str(f['test_start']))}→{esc(str(f['test_end']))}</td>"
            f"<td>{f['z_entry']}</td><td>{f['sharpe']:.2f}</td>"
            f"<td>{f['total_return'] * 100:.1f}%</td></tr>"
            for f in folds
        )
        folds_block = f"""
<h2>Walk-forward folds (out-of-sample)</h2>
<table>
<thead><tr><th>Fold</th><th>Test window</th><th>z_entry</th><th>Sharpe</th><th>Total return</th></tr></thead>
<tbody>{fold_rows}</tbody>
</table>
"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Pairs Trading Report — {esc(cfg.ticker_a)} / {esc(cfg.ticker_b)}</title>
<style>
  body {{ font-family: Georgia, "Times New Roman", serif; max-width: 920px;
         margin: 2rem auto; padding: 0 1rem; color: #1f2328;
         background: linear-gradient(180deg, #f6f8fa 0%, #ffffff 40%); }}
  h1, h2 {{ font-family: "Segoe UI", Helvetica, sans-serif; color: #0d1117; }}
  table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
  th, td {{ border: 1px solid #d0d7de; padding: 0.45rem 0.6rem; text-align: left; vertical-align: top; }}
  th {{ background: #eaeef2; }}
  img {{ max-width: 100%; height: auto; border: 1px solid #d0d7de; }}
  .muted {{ color: #57606a; font-size: 0.95rem; }}
  .disclaimer {{ margin-top: 2rem; font-style: italic; color: #57606a; }}
</style>
</head>
<body>
<h1>Pairs Trading Report — {esc(cfg.ticker_a)} / {esc(cfg.ticker_b)}</h1>
<p><strong>Period:</strong> {esc(cfg.start_date)} → {esc(cfg.end_date)}</p>
<h2>What this strategy does</h2>
<p>{esc(STRATEGY_SUMMARY)}</p>
<p class="muted">{esc(POSITION_CONVENTION)}</p>
<p><img src="{esc(img_rel.as_posix())}" alt="Performance chart"/></p>
<h2>Performance</h2>
<table>
<thead><tr><th>Metric</th><th>Value</th><th>Meaning</th></tr></thead>
<tbody>{rows_perf}</tbody>
</table>
<h2>How to read this</h2>
<ul>{how}</ul>
{coint_block}
<h2>Parameters</h2>
<table>
<thead><tr><th>Parameter</th><th>Value</th><th>Meaning</th></tr></thead>
<tbody>{rows_param}</tbody>
</table>
{folds_block}
<p class="disclaimer">{esc(DISCLAIMER)}</p>
</body>
</html>
"""
