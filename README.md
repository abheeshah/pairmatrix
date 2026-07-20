# PairMatrix

[![CI](https://github.com/abheeshah/pairsmodel/actions/workflows/ci.yml/badge.svg)](https://github.com/abheeshah/pairsmodel/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

Statistical arbitrage **pairs trading** research engine: screen related stocks, backtest a mean-reversion spread, and write plain-language charts + reports.

## What it does (in stock terms)

Pairs trading bets that two related names (for example Pepsi and Coke) will **move back together**. When their hedged gap gets unusually wide, the strategy shorts the expensive one and buys the cheap one, aiming to profit as the gap closes — not from the market going up.

## Install

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Alternatively, `pip install -r requirements.txt` then `pip install -e .` — `requirements.txt` is a convenience mirror; `pyproject.toml` is the source of truth.

## Quick start

```bash
# Interactive pathway: pick a preset pair or enter two tickers
python pairs.py
```

The menu offers classic pairs (PEP/KO, XOM/CVX, GS/MS, WMT/TGT, V/MA) plus a custom ticker path. Each choice runs a backtest with defaults and writes chart + report.

### Advanced CLI

```bash
# Flag-based backtest (2015–2025 defaults)
python -m pairsmodel run

# Custom pair and dates
python -m pairsmodel run --a PEP --b KO --start 2018-01-01 --end 2024-01-01

# Screen a watchlist, then backtest the top pair
python -m pairsmodel screen --watchlist consumer_staples --top
```

After a pathway run or `run` / `report` you get:


| Artifact        | Typical path                                                                  | Purpose                                                                      |
| --------------- | ----------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| Chart           | `pairs_trading_PEP_KO.png` (pathway) or `pairs_trading_performance.png` (CLI) | Prices, spread, z-score with trade markers, equity vs buy-and-hold, drawdown |
| Markdown report | `pairs_trading_report_PEP_KO.md` (pathway) or `pairs_trading_report.md` (CLI) | Metrics + glossary                                                           |
| HTML report     | Same stem with `.html`                                                        | Same content, open in a browser                                              |


Skip the report files with `--no-report` on the CLI. Change paths with `--output` and `--report`.

## Reading the output

- **ADF p-value** — prefer below ~0.05 (evidence the hedge residual mean-reverts).
- **Half-life** — rough days for a shock to decay halfway; often ~1–60 days is usable.
- **Z-score** — enter when `|z|` hits entry; exit as it returns toward zero.
- **Equity curve** — strategy account value. Panel 1 (stock prices) is *not* the trade P&L.

Open the HTML report for a full glossary of every metric and parameter.

## Disclaimer

Research and education only — **not investment advice**. Past backtests do not predict future results. Assumes shorting and transaction costs; real trading has more frictions.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Please follow the [Code of Conduct](CODE_OF_CONDUCT.md).

To report a vulnerability, see [SECURITY.md](SECURITY.md).

## License

This project is licensed under the [MIT License](LICENSE).