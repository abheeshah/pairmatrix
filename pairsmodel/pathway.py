"""Interactive pathway: pick a pair, then run backtest + report."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Callable

from pairsmodel.backtest.engine import BacktestResult
from pairsmodel.config import EngineConfig
from pairsmodel.engine import PairsTradingEngine

# (menu_key, ticker_a, ticker_b, label)
PRESET_PAIRS: list[tuple[str, str, str, str]] = [
    ("1", "PEP", "KO", "Pepsi vs Coke"),
    ("2", "XOM", "CVX", "Exxon vs Chevron"),
    ("3", "GS", "MS", "Goldman vs Morgan Stanley"),
    ("4", "WMT", "TGT", "Walmart vs Target"),
    ("5", "V", "MA", "Visa vs Mastercard"),
]

_TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")


def _normalize_ticker(raw: str) -> str:
    return raw.strip().upper()


def _validate_ticker(ticker: str) -> str | None:
    """Return an error message, or None if valid."""
    if not ticker:
        return "Ticker cannot be empty."
    if not _TICKER_RE.match(ticker):
        return f"Invalid ticker {ticker!r}. Use symbols like PEP or BRK.B."
    return None


def report_pair(ticker_a: str, ticker_b: str, *, label: str | None = None) -> BacktestResult:
    """Backtest a pair with engine defaults and write chart + report."""
    a = _normalize_ticker(ticker_a)
    b = _normalize_ticker(ticker_b)
    for err in (_validate_ticker(a), _validate_ticker(b)):
        if err:
            raise ValueError(err)
    if a == b:
        raise ValueError("Tickers must be different.")

    tag = f"{a}_{b}"
    title = label or f"{a} / {b}"
    print(f"\nRunning pathway: {title}\n")

    config = EngineConfig(
        ticker_a=a,
        ticker_b=b,
        output_png=Path(f"pairs_trading_{tag}.png"),
        output_report=Path(f"pairs_trading_report_{tag}.md"),
    )
    return PairsTradingEngine(config).run()


def report_pep_ko() -> BacktestResult:
    return report_pair("PEP", "KO", label="Pepsi vs Coke")


def report_xom_cvx() -> BacktestResult:
    return report_pair("XOM", "CVX", label="Exxon vs Chevron")


def report_gs_ms() -> BacktestResult:
    return report_pair("GS", "MS", label="Goldman vs Morgan Stanley")


def report_wmt_tgt() -> BacktestResult:
    return report_pair("WMT", "TGT", label="Walmart vs Target")


def report_v_ma() -> BacktestResult:
    return report_pair("V", "MA", label="Visa vs Mastercard")


_PRESET_HANDLERS: dict[str, Callable[[], BacktestResult]] = {
    "1": report_pep_ko,
    "2": report_xom_cvx,
    "3": report_gs_ms,
    "4": report_wmt_tgt,
    "5": report_v_ma,
}


def report_custom(
    input_fn: Callable[[str], str] = input,
    *,
    report_fn: Callable[..., BacktestResult] = report_pair,
) -> BacktestResult | None:
    """Prompt for two tickers and run the same report pathway."""
    try:
        raw_a = input_fn("Ticker A: ")
        raw_b = input_fn("Ticker B: ")
    except EOFError:
        print("No input received.", file=sys.stderr)
        return None

    a = _normalize_ticker(raw_a)
    b = _normalize_ticker(raw_b)
    for err in (_validate_ticker(a), _validate_ticker(b)):
        if err:
            print(err, file=sys.stderr)
            return None
    if a == b:
        print("Tickers must be different.", file=sys.stderr)
        return None

    return report_fn(a, b)


def _print_menu() -> None:
    print("\nPairs trading pathway")
    for key, a, b, label in PRESET_PAIRS:
        print(f"  {key}) {a} / {b}  — {label}")
    print("  6) Custom    — enter two tickers")
    print("  0) Quit")


def main_menu(
    input_fn: Callable[[str], str] = input,
    *,
    handlers: dict[str, Callable[[], BacktestResult]] | None = None,
    custom_fn: Callable[..., BacktestResult | None] = report_custom,
) -> int:
    """Interactive menu loop. Returns process exit code."""
    dispatch = handlers if handlers is not None else _PRESET_HANDLERS
    try:
        while True:
            _print_menu()
            try:
                choice = input_fn("Choice: ").strip()
            except EOFError:
                print()
                return 0

            if choice == "0":
                print("Bye.")
                return 0
            if choice == "6":
                custom_fn(input_fn=input_fn)
                continue
            handler = dispatch.get(choice)
            if handler is None:
                print(f"Unknown choice {choice!r}. Pick 0–6.")
                continue
            handler()
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 130
