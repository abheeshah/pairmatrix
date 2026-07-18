"""Engle–Granger cointegration and mean-reversion half-life."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller


@dataclass
class CointegrationResult:
    beta: float
    adf_stat: float
    adf_pvalue: float
    half_life: float
    n_obs: int
    residual_std: float


def ols_hedge_ratio(y: pd.Series, x: pd.Series) -> tuple[float, pd.Series]:
    """Full-sample OLS: y = a + b*x. Returns (beta, residual)."""
    ys = y.to_numpy(dtype=float)
    xs = x.to_numpy(dtype=float)
    mask = np.isfinite(ys) & np.isfinite(xs)
    ys, xs = ys[mask], xs[mask]
    if len(ys) < 10:
        raise ValueError("Need at least 10 observations for OLS hedge ratio")
    x_mean, y_mean = xs.mean(), ys.mean()
    var_x = ((xs - x_mean) ** 2).sum()
    if var_x <= 0:
        raise ValueError("Degenerate X variance in OLS hedge ratio")
    beta = float(((xs - x_mean) * (ys - y_mean)).sum() / var_x)
    alpha = float(y_mean - beta * x_mean)
    resid = y - (alpha + beta * x)
    return beta, resid


def half_life_ou(spread: pd.Series) -> float:
    """
    Ornstein–Uhlenbeck half-life via AR(1) on lagged levels:
        Δs_t = θ * s_{t-1} + ε
    half_life = -ln(2) / θ  (requires θ < 0).
    """
    s = spread.dropna()
    if len(s) < 20:
        return float("nan")
    lag = s.shift(1)
    delta = s.diff()
    df = pd.DataFrame({"delta": delta, "lag": lag}).dropna()
    if len(df) < 20:
        return float("nan")
    x = df["lag"].to_numpy()
    y = df["delta"].to_numpy()
    x_mean, y_mean = x.mean(), y.mean()
    var_x = ((x - x_mean) ** 2).sum()
    if var_x <= 0:
        return float("nan")
    theta = float(((x - x_mean) * (y - y_mean)).sum() / var_x)
    if theta >= 0:
        return float("inf")
    return float(-np.log(2.0) / theta)


def engle_granger(y: pd.Series, x: pd.Series) -> CointegrationResult:
    """Engle–Granger: OLS hedge then ADF on residual."""
    beta, resid = ols_hedge_ratio(y, x)
    clean = resid.dropna()
    adf_stat, adf_pvalue, *_ = adfuller(clean, maxlag=1, autolag=None)
    hl = half_life_ou(clean)
    return CointegrationResult(
        beta=beta,
        adf_stat=float(adf_stat),
        adf_pvalue=float(adf_pvalue),
        half_life=hl,
        n_obs=len(clean),
        residual_std=float(clean.std(ddof=1)),
    )
