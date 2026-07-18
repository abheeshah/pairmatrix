"""
Deprecated shim — prefer `python -m pairsmodel run`.

Statistical Arbitrage Pairs Trading Engine
"""

from pathlib import Path

from pairsmodel import EngineConfig, PairsTradingEngine

if __name__ == "__main__":
    engine = PairsTradingEngine(
        config=EngineConfig(
            ticker_a="PEP",
            ticker_b="KO",
            start_date="2015-01-01",
            end_date="2025-01-01",
            roll_window=21,
            hedge_window=60,
            z_entry=2.0,
            z_exit=0.0,
            trading_cost_bps=5.0,
            output_png=Path("pairs_trading_performance.png"),
        )
    )
    engine.run()
