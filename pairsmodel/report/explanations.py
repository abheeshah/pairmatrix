"""Plain-language glossary for metrics, signals, and CLI knobs."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Explanation:
    """Short blurb plus optional how-to-read guidance."""

    label: str
    blurb: str
    how_to_read: str = ""


DISCLAIMER = (
    "Research / education only — not investment advice. "
    "Past backtests do not predict future results."
)

STRATEGY_SUMMARY = (
    "Pairs trading bets that two related stocks will move back together. "
    "When their hedged gap (spread) gets unusually wide, the strategy shorts "
    "the rich name and buys the cheap one, aiming to profit as the gap closes."
)

# Metrics shown in print_stats
METRICS: dict[str, Explanation] = {
    "total_return": Explanation(
        "Total Return",
        "Cumulative strategy profit/loss over the full period.",
        "Compare to buy-and-hold of either stock; this strategy is often near market-neutral.",
    ),
    "annualized_return": Explanation(
        "Annualized Return",
        "Compounded yearly return implied by the total return.",
        "Useful for comparing windows of different lengths.",
    ),
    "sharpe_ratio": Explanation(
        "Sharpe Ratio",
        "Return per unit of total volatility (annualized).",
        "Higher is better; roughly >1 is solid for research, context matters.",
    ),
    "sortino_ratio": Explanation(
        "Sortino Ratio",
        "Like Sharpe, but only penalizes downside volatility.",
        "Higher is better when you care more about losses than upside swings.",
    ),
    "calmar_ratio": Explanation(
        "Calmar Ratio",
        "Annualized return divided by worst peak-to-trough drawdown.",
        "Higher means more return for the pain of the worst decline.",
    ),
    "max_drawdown": Explanation(
        "Max Drawdown",
        "Largest drop from a peak to a later trough in strategy NAV.",
        "More negative = worse; watch this for risk of ruin feeling.",
    ),
    "win_rate": Explanation(
        "Win Rate",
        "Share of closed trades that made money.",
        "Below 50% can still be fine if winners are larger than losers.",
    ),
    "avg_hold_days": Explanation(
        "Avg Hold (days)",
        "Average length of a trade in trading days.",
        "Should be in a similar ballpark to the half-life when mean reversion works.",
    ),
    "profit_factor": Explanation(
        "Profit Factor",
        "Gross wins divided by gross losses.",
        ">1 means winners outweighed losers; inf means no losing trades.",
    ),
    "num_trades": Explanation(
        "Number of Trades",
        "How many round-trip (or position-change) trades occurred.",
        "Very few trades → noisy stats; very many → costs matter more.",
    ),
}

# Cointegration / signal diagnostics
SIGNALS: dict[str, Explanation] = {
    "hedge_beta": Explanation(
        "Hedge β",
        "How many units of B historically offset one unit of A in the spread.",
        "Near 1 means similar dollar moves; used to build a market-neutral-ish spread.",
    ),
    "adf_pvalue": Explanation(
        "ADF p-value",
        "Statistical test that the hedge residual mean-reverts (Engle–Granger).",
        "Prefer < 0.05 (stronger evidence of cointegration / mean reversion).",
    ),
    "half_life": Explanation(
        "Half-life (days)",
        "Rough days for a shock to the spread to decay halfway back to its mean.",
        "Often prefer ~1–60 days: too short = noise, too long = capital sits idle.",
    ),
    "z_score": Explanation(
        "Z-Score",
        "How many standard deviations the spread is from its recent mean.",
        "Large |z| → entry opportunity; near 0 → exit / flat.",
    ),
    "spread": Explanation(
        "Spread",
        "Hedged residual: log(A) − β·log(B).",
        "This is the gap the strategy trades — not either stock alone.",
    ),
}

# Strategy / CLI knobs
PARAMS: dict[str, Explanation] = {
    "roll_window": Explanation(
        "Rolling Window",
        "Lookback (days) for the rolling mean/std used in the z-score.",
        "Shorter = more reactive signals; longer = smoother, fewer trades.",
    ),
    "hedge_window": Explanation(
        "Hedge Window",
        "Lookback (days) for the rolling OLS hedge ratio β.",
        "β is lagged so today’s trade does not peek at future prices.",
    ),
    "z_entry": Explanation(
        "Z-Score Entry",
        "Enter when |z| reaches this threshold.",
        "Lower → more trades; higher → only extreme dislocations.",
    ),
    "z_exit": Explanation(
        "Z-Score Exit",
        "Flatten when z reverts toward this level (often 0).",
        "Exit near the mean locks in the mean-reversion move.",
    ),
    "z_stop": Explanation(
        "Z-Score Stop",
        "Force exit if |z| blows out past this (trend / break risk).",
        "Protects against pairs that stop mean-reverting.",
    ),
    "max_hold_days": Explanation(
        "Max Hold Days",
        "Force exit after this many trading days in a trade.",
        "Caps capital stuck in a non-reverting position.",
    ),
    "trading_cost_bps": Explanation(
        "Trading Cost (bps)",
        "Assumed commission round-trip cost per leg, in basis points.",
        "Higher costs shrink edge; always stress-test this.",
    ),
    "slippage_bps": Explanation(
        "Slippage (bps)",
        "Extra adverse price move assumed on each position change.",
        "Models real-world fills being worse than mid prices.",
    ),
    "dollar_neutral": Explanation(
        "Dollar Neutral",
        "Equal dollar long and short so market direction matters less.",
        "On by default: returns are mostly from the relative gap closing.",
    ),
}

SCREEN_FOOTER = (
    "Ranking: lower ADF p-value first, then shorter half-life. "
    "Pairs must pass p-value and half-life filters. "
    "corr is simple price correlation (supporting context, not the screen filter)."
)

POSITION_CONVENTION = (
    "+1 = long A / short B (expect spread to rise); "
    "−1 = short A / long B (expect spread to fall); 0 = flat."
)


def adf_cue(pvalue: float, threshold: float = 0.05) -> str:
    if pvalue < threshold:
        return f"likely mean-reverting; prefer < {threshold}"
    return f"weak evidence of mean reversion; prefer < {threshold}"


def half_life_cue(half_life: float, min_hl: float = 1.0, max_hl: float = 60.0) -> str:
    if half_life == float("inf"):
        return "does not look mean-reverting"
    if half_life < min_hl:
        return f"very fast (< {min_hl:g}d) — may be noise"
    if half_life > max_hl:
        return f"slow (> {max_hl:g}d) — capital may sit idle"
    return f"in a typical research band (~{min_hl:g}–{max_hl:g} days)"


def how_to_read_summary() -> list[str]:
    """Short console / report bullets (3–6 lines)."""
    return [
        STRATEGY_SUMMARY,
        "Z-score: enter when the gap is extreme (|z| ≥ entry); exit as it returns toward 0.",
        "Equity curve is the strategy account — not the same as either stock going up.",
        "ADF p-value < 0.05 and a moderate half-life support the mean-reversion bet.",
        "Sharpe / drawdown describe risk-adjusted quality of that bet historically.",
        DISCLAIMER,
    ]
