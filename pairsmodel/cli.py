"""CLI for pairs trading research engine."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from pairsmodel.config import EngineConfig, ScreenConfig, WalkForwardConfig
from pairsmodel.engine import PairsTradingEngine
from pairsmodel.report.reporter import Reporter
from pairsmodel.screen.ranker import PairScreener

EPILOG = """
examples:
  python -m pairsmodel run
  python -m pairsmodel run --a PEP --b KO --start 2018-01-01
  python -m pairsmodel screen --watchlist consumer_staples --top
  python -m pairsmodel report --a PEP --b KO --output chart.png --report report.md

Pairs trading bets that two related stocks mean-revert together. When their
hedged gap gets unusually wide, the strategy shorts the rich name and buys
the cheap one. Open the HTML report after a run for plain-language explanations.
""".strip()


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def _add_run_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--a", default="PEP", help="Ticker A (long/short leg of the pair)")
    p.add_argument("--b", default="KO", help="Ticker B (hedge leg of the pair)")
    p.add_argument("--start", default="2015-01-01", help="Backtest start date (YYYY-MM-DD)")
    p.add_argument("--end", default="2025-01-01", help="Backtest end date (YYYY-MM-DD)")
    p.add_argument(
        "--roll-window",
        type=int,
        default=21,
        help="Days for rolling mean/std of the z-score (default: 21)",
    )
    p.add_argument(
        "--hedge-window",
        type=int,
        default=60,
        help="Days for rolling OLS hedge ratio β (default: 60)",
    )
    p.add_argument(
        "--z-entry",
        type=float,
        default=2.0,
        help="Enter when |z-score| reaches this level (default: 2.0)",
    )
    p.add_argument(
        "--z-exit",
        type=float,
        default=0.0,
        help="Flatten when z reverts toward this level (default: 0.0)",
    )
    p.add_argument(
        "--z-stop",
        type=float,
        default=3.5,
        help="Force exit if |z| exceeds this stop (default: 3.5)",
    )
    p.add_argument(
        "--max-hold",
        type=int,
        default=42,
        help="Force exit after this many trading days (default: 42)",
    )
    p.add_argument(
        "--cost-bps",
        type=float,
        default=5.0,
        help="Assumed commission round-trip per leg in bps (default: 5)",
    )
    p.add_argument(
        "--slippage-bps",
        type=float,
        default=1.0,
        help="Assumed slippage per leg on position change in bps (default: 1)",
    )
    p.add_argument(
        "--no-dollar-neutral",
        action="store_true",
        help="Disable equal-dollar long/short sizing",
    )
    p.add_argument(
        "--output",
        default="pairs_trading_performance.png",
        help="Path for the performance chart PNG",
    )
    p.add_argument(
        "--report",
        default="pairs_trading_report.md",
        help="Path for the Markdown report (HTML written alongside)",
    )
    p.add_argument(
        "--no-report",
        action="store_true",
        help="Skip writing Markdown/HTML report files",
    )
    p.add_argument("--cache-dir", default="data/cache", help="Price cache directory")
    p.add_argument("--no-cache", action="store_true", help="Bypass on-disk price cache")
    p.add_argument(
        "--walk-forward",
        action="store_true",
        help="Run out-of-sample walk-forward folds instead of one in-sample backtest",
    )
    p.add_argument(
        "--train-days",
        type=int,
        default=252,
        help="Walk-forward train window in trading days (default: 252)",
    )
    p.add_argument(
        "--test-days",
        type=int,
        default=63,
        help="Walk-forward test window in trading days (default: 63)",
    )
    p.add_argument(
        "--step-days",
        type=int,
        default=63,
        help="Walk-forward step between folds in trading days (default: 63)",
    )
    p.add_argument(
        "--tune-z",
        action="store_true",
        help="Tune z-entry on each train fold before testing (walk-forward)",
    )


def _engine_config_from_args(args: argparse.Namespace) -> EngineConfig:
    return EngineConfig(
        ticker_a=args.a.upper(),
        ticker_b=args.b.upper(),
        start_date=args.start,
        end_date=args.end,
        roll_window=args.roll_window,
        hedge_window=args.hedge_window,
        z_entry=args.z_entry,
        z_exit=args.z_exit,
        z_stop=args.z_stop,
        max_hold_days=args.max_hold,
        trading_cost_bps=args.cost_bps,
        slippage_bps=args.slippage_bps,
        use_dollar_neutral=not args.no_dollar_neutral,
        output_png=Path(args.output),
        output_report=Path(args.report),
        write_report=not args.no_report,
        cache_dir=Path(args.cache_dir),
        use_cache=not args.no_cache,
    )


def cmd_run(args: argparse.Namespace) -> int:
    cfg = _engine_config_from_args(args)
    wf_cfg = None
    if args.walk_forward:
        wf_cfg = WalkForwardConfig(
            train_days=args.train_days,
            test_days=args.test_days,
            step_days=args.step_days,
            tune_z_entry=args.tune_z,
        )
    engine = PairsTradingEngine(cfg)
    engine.run(walk_forward=args.walk_forward, wf_config=wf_cfg)
    return 0


def cmd_screen(args: argparse.Namespace) -> int:
    watchlist = Path(args.watchlist)
    if not watchlist.exists():
        # Allow bare name under watchlists/
        alt = Path("watchlists") / f"{args.watchlist}.yml"
        if alt.exists():
            watchlist = alt
        else:
            alt2 = Path("watchlists") / args.watchlist
            if alt2.exists():
                watchlist = alt2
            else:
                print(f"Watchlist not found: {args.watchlist}", file=sys.stderr)
                return 1

    cfg = ScreenConfig(
        watchlist_path=watchlist,
        start_date=args.start,
        end_date=args.end,
        max_adf_pvalue=args.max_pvalue,
        max_half_life=args.max_half_life,
        min_half_life=args.min_half_life,
        cache_dir=Path(args.cache_dir),
        use_cache=not args.no_cache,
    )
    screener = PairScreener(cfg)
    ranked = screener.screen()
    Reporter(EngineConfig()).print_screen(ranked)
    if args.top and not ranked.empty:
        top = ranked.iloc[0]
        print(
            f"Top pair: {top['ticker_a']} / {top['ticker_b']}  "
            f"(p={top['adf_pvalue']:.4f}, hl={top['half_life']:.1f})"
        )
        print(
            f"Run with:\n  python -m pairsmodel run "
            f"--a {top['ticker_a']} --b {top['ticker_b']}"
        )
    if args.csv:
        ranked.to_csv(args.csv, index=False)
        print(f"Wrote ranked pairs → {args.csv}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    """Run backtest and write plot + Markdown/HTML report (same engine as run)."""
    args.walk_forward = getattr(args, "walk_forward", False)
    return cmd_run(args)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pairsmodel",
        description=(
            "Statistical arbitrage pairs trading research engine. "
            "Backtest a pair, screen a watchlist, and write plain-language reports."
        ),
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser(
        "run",
        help="Backtest a single pair (prints stats, chart, and report)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_run_args(run)
    run.set_defaults(func=cmd_run)

    screen = sub.add_parser("screen", help="Screen a curated watchlist for cointegrated pairs")
    screen.add_argument(
        "--watchlist",
        default="watchlists/consumer_staples.yml",
        help="Path or name under watchlists/",
    )
    screen.add_argument("--start", default="2015-01-01", help="History start date")
    screen.add_argument("--end", default="2025-01-01", help="History end date")
    screen.add_argument(
        "--max-pvalue",
        type=float,
        default=0.05,
        help="Max ADF p-value to keep a pair (default: 0.05)",
    )
    screen.add_argument(
        "--max-half-life",
        type=float,
        default=60.0,
        help="Max OU half-life in days (default: 60)",
    )
    screen.add_argument(
        "--min-half-life",
        type=float,
        default=1.0,
        help="Min OU half-life in days (default: 1)",
    )
    screen.add_argument("--cache-dir", default="data/cache", help="Price cache directory")
    screen.add_argument("--no-cache", action="store_true", help="Bypass on-disk price cache")
    screen.add_argument("--top", action="store_true", help="Print top pair run hint")
    screen.add_argument("--csv", default=None, help="Write ranked CSV")
    screen.set_defaults(func=cmd_screen)

    report = sub.add_parser(
        "report",
        help="Same as run: backtest and write chart + Markdown/HTML report",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_run_args(report)
    report.set_defaults(func=cmd_report)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
