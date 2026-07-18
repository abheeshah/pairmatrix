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


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def cmd_run(args: argparse.Namespace) -> int:
    cfg = EngineConfig(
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
        cache_dir=Path(args.cache_dir),
        use_cache=not args.no_cache,
    )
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
    """Alias for run that emphasizes reporting (same engine)."""
    args.walk_forward = getattr(args, "walk_forward", False)
    return cmd_run(args)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pairsmodel",
        description="Statistical arbitrage pairs trading research engine",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Backtest a single pair")
    run.add_argument("--a", default="PEP", help="Ticker A")
    run.add_argument("--b", default="KO", help="Ticker B")
    run.add_argument("--start", default="2015-01-01")
    run.add_argument("--end", default="2025-01-01")
    run.add_argument("--roll-window", type=int, default=21)
    run.add_argument("--hedge-window", type=int, default=60)
    run.add_argument("--z-entry", type=float, default=2.0)
    run.add_argument("--z-exit", type=float, default=0.0)
    run.add_argument("--z-stop", type=float, default=3.5)
    run.add_argument("--max-hold", type=int, default=42)
    run.add_argument("--cost-bps", type=float, default=5.0)
    run.add_argument("--slippage-bps", type=float, default=1.0)
    run.add_argument("--no-dollar-neutral", action="store_true")
    run.add_argument("--output", default="pairs_trading_performance.png")
    run.add_argument("--cache-dir", default="data/cache")
    run.add_argument("--no-cache", action="store_true")
    run.add_argument("--walk-forward", action="store_true")
    run.add_argument("--train-days", type=int, default=252)
    run.add_argument("--test-days", type=int, default=63)
    run.add_argument("--step-days", type=int, default=63)
    run.add_argument("--tune-z", action="store_true")
    run.set_defaults(func=cmd_run)

    screen = sub.add_parser("screen", help="Screen a curated watchlist")
    screen.add_argument(
        "--watchlist",
        default="watchlists/consumer_staples.yml",
        help="Path or name under watchlists/",
    )
    screen.add_argument("--start", default="2015-01-01")
    screen.add_argument("--end", default="2025-01-01")
    screen.add_argument("--max-pvalue", type=float, default=0.05)
    screen.add_argument("--max-half-life", type=float, default=60.0)
    screen.add_argument("--min-half-life", type=float, default=1.0)
    screen.add_argument("--cache-dir", default="data/cache")
    screen.add_argument("--no-cache", action="store_true")
    screen.add_argument("--top", action="store_true", help="Print top pair run hint")
    screen.add_argument("--csv", default=None, help="Write ranked CSV")
    screen.set_defaults(func=cmd_screen)

    report = sub.add_parser("report", help="Run backtest and write report/plot")
    report.add_argument("--a", default="PEP")
    report.add_argument("--b", default="KO")
    report.add_argument("--start", default="2015-01-01")
    report.add_argument("--end", default="2025-01-01")
    report.add_argument("--roll-window", type=int, default=21)
    report.add_argument("--hedge-window", type=int, default=60)
    report.add_argument("--z-entry", type=float, default=2.0)
    report.add_argument("--z-exit", type=float, default=0.0)
    report.add_argument("--z-stop", type=float, default=3.5)
    report.add_argument("--max-hold", type=int, default=42)
    report.add_argument("--cost-bps", type=float, default=5.0)
    report.add_argument("--slippage-bps", type=float, default=1.0)
    report.add_argument("--no-dollar-neutral", action="store_true")
    report.add_argument("--output", default="pairs_trading_performance.png")
    report.add_argument("--cache-dir", default="data/cache")
    report.add_argument("--no-cache", action="store_true")
    report.add_argument("--walk-forward", action="store_true")
    report.add_argument("--train-days", type=int, default=252)
    report.add_argument("--test-days", type=int, default=63)
    report.add_argument("--step-days", type=int, default=63)
    report.add_argument("--tune-z", action="store_true")
    report.set_defaults(func=cmd_report)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
