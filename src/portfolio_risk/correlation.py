"""Correlation and covariance analytics."""

from __future__ import annotations

import pandas as pd


def correlation_matrix(asset_returns: pd.DataFrame) -> pd.DataFrame:
    """Return the Pearson correlation matrix for common valid observations."""
    cleaned = asset_returns.dropna(how="any")
    if cleaned.shape[0] < 2 or cleaned.shape[1] < 2:
        raise ValueError("相關性分析至少需要兩筆觀測與兩項資產。")
    return cleaned.corr()


def annualized_covariance(asset_returns: pd.DataFrame, periods_per_year: int = 252) -> pd.DataFrame:
    """Return sample covariance annualized from periodic returns."""
    cleaned = asset_returns.dropna(how="any")
    if cleaned.shape[0] < 2 or cleaned.shape[1] < 2:
        raise ValueError("共變異數分析至少需要兩筆觀測與兩項資產。")
    return cleaned.cov(ddof=1) * periods_per_year


def rolling_correlation(
    asset_returns: pd.DataFrame,
    first_asset: str,
    second_asset: str,
    window: int = 60,
) -> pd.Series:
    """Return rolling Pearson correlation between two named assets."""
    if first_asset == second_asset:
        raise ValueError("滾動相關性必須選擇兩項不同資產。")
    if window < 2:
        raise ValueError("滾動視窗至少需要兩期。")
    missing = [name for name in (first_asset, second_asset) if name not in asset_returns.columns]
    if missing:
        raise ValueError(f"找不到資產：{', '.join(missing)}")
    result = asset_returns[first_asset].rolling(window).corr(asset_returns[second_asset]).dropna()
    result.name = f"{first_asset} / {second_asset}"
    return result

