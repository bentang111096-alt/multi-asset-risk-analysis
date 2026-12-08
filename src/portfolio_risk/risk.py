"""Historical tail-risk and volatility-risk attribution metrics."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


def _validate_confidence(confidence: float) -> None:
    if not 0.5 < confidence < 1.0:
        raise ValueError("信心水準必須介於 50% 與 100% 之間。")


def historical_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """Return positive historical loss threshold at the chosen confidence level."""
    _validate_confidence(confidence)
    cleaned = pd.Series(returns, dtype=float).dropna()
    if cleaned.empty:
        raise ValueError("報酬率資料不可為空。")
    losses = -cleaned
    return float(losses.quantile(confidence))


def historical_cvar(returns: pd.Series, confidence: float = 0.95) -> float:
    """Return mean historical loss conditional on meeting or exceeding VaR."""
    cleaned = pd.Series(returns, dtype=float).dropna()
    threshold = historical_var(cleaned, confidence)
    tail_losses = -cleaned[(-cleaned) >= threshold]
    return float(tail_losses.mean()) if not tail_losses.empty else threshold


def rolling_volatility(
    returns: pd.Series,
    window: int = 60,
    periods_per_year: int = 252,
) -> pd.Series:
    """Return rolling annualized sample volatility."""
    if window < 2:
        raise ValueError("滾動視窗至少需要兩期。")
    result = pd.Series(returns, dtype=float).rolling(window).std(ddof=1) * np.sqrt(periods_per_year)
    result = result.dropna()
    result.name = "Rolling volatility"
    return result


def risk_contributions(
    weights: Iterable[float],
    covariance: pd.DataFrame,
) -> pd.DataFrame:
    """Decompose portfolio volatility into Euler component contributions."""
    vector = np.asarray(list(weights), dtype=float)
    matrix = covariance.to_numpy(dtype=float)
    if matrix.shape[0] != matrix.shape[1] or matrix.shape[0] != vector.size:
        raise ValueError("權重與共變異數矩陣維度不一致。")
    if not np.isfinite(matrix).all() or not np.isfinite(vector).all():
        raise ValueError("權重或共變異數矩陣包含非有限值。")

    variance = float(vector @ matrix @ vector)
    if variance <= 0:
        raise ValueError("投資組合變異數必須大於零。")
    volatility = float(np.sqrt(variance))
    marginal = matrix @ vector / volatility
    component = vector * marginal
    percentage = component / volatility
    return pd.DataFrame(
        {
            "weight": vector,
            "marginal_contribution": marginal,
            "component_contribution": component,
            "percentage_contribution": percentage,
        },
        index=covariance.index,
    )

