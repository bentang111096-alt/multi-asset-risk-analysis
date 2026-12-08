"""Phase 1 portfolio input validation and preview calculations."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


def validate_weights(weights: Iterable[float], tolerance: float = 1e-6) -> np.ndarray:
    """Validate long-only fully-invested portfolio weights."""
    vector = np.asarray(list(weights), dtype=float)
    if vector.ndim != 1 or vector.size < 2:
        raise ValueError("投資組合至少需要兩項資產。")
    if not np.isfinite(vector).all():
        raise ValueError("權重必須是有限數值。")
    if (vector < 0).any():
        raise ValueError("Phase 1 不允許負權重或放空。")
    if not np.isclose(vector.sum(), 1.0, atol=tolerance):
        raise ValueError("權重總和必須等於 100%。")
    return vector


def portfolio_returns(asset_returns: pd.DataFrame, weights: Iterable[float]) -> pd.Series:
    """Return daily fixed-weight portfolio returns without rebalancing costs."""
    vector = validate_weights(weights)
    if asset_returns.shape[1] != vector.size:
        raise ValueError("資產數量與權重數量不一致。")
    result = asset_returns.mul(vector, axis="columns").sum(axis="columns")
    result.name = "Portfolio"
    return result


def growth_index(returns: pd.Series | pd.DataFrame, initial_value: float = 100.0):
    """Convert simple returns into a cumulative wealth index."""
    if initial_value <= 0:
        raise ValueError("初始值必須大於零。")
    return (1.0 + returns).cumprod() * initial_value

