"""Rolling OLS hedge-ratio estimation (no look-ahead)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def rolling_ols_beta(
    y: pd.Series,
    x: pd.Series,
    window: int,
) -> pd.Series:
    """
    Estimate beta in y = alpha + beta * x via rolling OLS.

    At each time t the regression uses observations [t-window+1, t] inclusive,
    so beta[t] is known at the close of day t. Downstream callers should lag
    beta by one day when forming tradeable spreads to avoid look-ahead.
    """
    if window < 2:
        raise ValueError("hedge window must be >= 2")

    y_arr = y.to_numpy(dtype=float)
    x_arr = x.to_numpy(dtype=float)
    n = len(y_arr)
    betas = np.full(n, np.nan)

    for i in range(window - 1, n):
        ys = y_arr[i - window + 1 : i + 1]
        xs = x_arr[i - window + 1 : i + 1]
        if np.any(~np.isfinite(ys)) or np.any(~np.isfinite(xs)):
            continue
        x_mean = xs.mean()
        y_mean = ys.mean()
        var_x = ((xs - x_mean) ** 2).sum()
        if var_x <= 0:
            continue
        cov = ((xs - x_mean) * (ys - y_mean)).sum()
        betas[i] = cov / var_x

    return pd.Series(betas, index=y.index, name="beta")


def lag_series(s: pd.Series, periods: int = 1) -> pd.Series:
    """Lag a series; first `periods` values become NaN."""
    return s.shift(periods)
