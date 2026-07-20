"""
Statistical Arbitrage Pairs Trading Engine

Run with no flags for an interactive pathway:
  python pairs.py
"""

from pairsmodel.pathway import main_menu

if __name__ == "__main__":
    raise SystemExit(main_menu())
