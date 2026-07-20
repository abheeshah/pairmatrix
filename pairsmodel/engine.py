"""Top-level pairs trading engine orchestrator."""

from __future__ import annotations

import logging
from typing import Optional

from pairsmodel.backtest.engine import BacktestResult, Backtester
from pairsmodel.backtest.walkforward import (
    WalkForwardBacktester,
    backtest_result_from_walkforward,
)
from pairsmodel.config import EngineConfig, WalkForwardConfig
from pairsmodel.data.loader import DataLoader
from pairsmodel.report.artifact import write_report
from pairsmodel.report.reporter import Reporter
from pairsmodel.signals.spread import SpreadCalculator

log = logging.getLogger(__name__)


class PairsTradingEngine:
    """Coordinates data → signals → backtest → report."""

    def __init__(self, config: Optional[EngineConfig] = None):
        self.config = config or EngineConfig()
        self.loader = DataLoader(self.config)
        self.calculator = SpreadCalculator(self.config)
        self.backtester = Backtester(self.config)
        self.reporter = Reporter(self.config)

    def run(
        self,
        walk_forward: bool = False,
        wf_config: WalkForwardConfig | None = None,
    ) -> BacktestResult:
        log.info("PairsTradingEngine starting.")
        prices = self.loader.fetch()
        signal_df = self.calculator.compute(prices)
        coint = self.calculator.diagnose(prices)

        folds = None
        if walk_forward:
            wf = WalkForwardBacktester(self.config, wf_config).run(prices)
            result = backtest_result_from_walkforward(wf, signal_df)
            self.reporter.print_stats(
                result, coint=coint, title="WALK-FORWARD OOS — PERFORMANCE SUMMARY"
            )
            print(f"  Folds completed: {wf.num_folds}")
            folds = list(wf.fold_summaries)
            for fold in folds:
                print(
                    f"    fold {fold['fold']}: "
                    f"{fold['test_start']}→{fold['test_end']}  "
                    f"z={fold['z_entry']}  sharpe={fold['sharpe']:.2f}  "
                    f"ret={fold['total_return']*100:.1f}%"
                )
            print()
        else:
            result = self.backtester.run(signal_df, prices)
            self.reporter.print_stats(result, coint=coint)

        self.reporter.save_plot(result, prices)

        if self.config.write_report:
            md_path, html_path = write_report(
                self.config,
                result,
                coint=coint,
                chart_path=self.config.output_png,
                report_path=self.config.output_report,
                walk_forward_folds=folds,
            )
            print(f"Report saved → {md_path}")
            print(f"HTML report  → {html_path}")

        log.info("PairsTradingEngine finished.")
        return result
