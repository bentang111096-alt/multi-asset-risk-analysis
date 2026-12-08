"""Reproducible correlated Monte Carlo portfolio simulations."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


def estimate_log_return_parameters(asset_returns: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Estimate daily mean and covariance of asset log returns."""
    cleaned = asset_returns.dropna(how="any")
    if cleaned.shape[0] < 2 or cleaned.shape[1] < 2:
        raise ValueError("模擬至少需要兩筆共同觀測與兩項資產。")
    if (cleaned <= -1).any().any():
        raise ValueError("資產報酬不可小於或等於 -100%。")
    log_returns = np.log1p(cleaned)
    return log_returns.mean().to_numpy(), log_returns.cov(ddof=1).to_numpy()


def simulate_correlated_log_returns(
    mean: np.ndarray,
    covariance: np.ndarray,
    periods: int,
    simulations: int,
    random_seed: int = 42,
) -> np.ndarray:
    """Draw correlated log returns with shape (periods, simulations, assets)."""
    if periods < 1 or simulations < 1:
        raise ValueError("模擬期數與路徑數必須大於零。")
    mean = np.asarray(mean, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    if covariance.shape != (len(mean), len(mean)):
        raise ValueError("平均向量與共變異數矩陣維度不一致。")
    rng = np.random.default_rng(random_seed)
    draws = rng.multivariate_normal(mean, covariance, size=(periods, simulations))
    return draws


def simulate_portfolio_paths(
    asset_returns: pd.DataFrame,
    weights: Iterable[float],
    years: int = 1,
    simulations: int = 1000,
    initial_value: float = 100_000.0,
    random_seed: int = 42,
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """Simulate constant-weight portfolio values from correlated log returns."""
    if years < 1 or years > 30:
        raise ValueError("模擬年限必須介於 1 與 30 年。")
    if initial_value <= 0:
        raise ValueError("初始資產價值必須大於零。")
    vector = np.asarray(list(weights), dtype=float)
    if len(vector) != asset_returns.shape[1] or (vector < 0).any() or not np.isclose(vector.sum(), 1.0):
        raise ValueError("模擬權重必須與資產一致、禁止放空且加總為 100%。")

    mean, covariance = estimate_log_return_parameters(asset_returns)
    periods = years * periods_per_year
    log_draws = simulate_correlated_log_returns(mean, covariance, periods, simulations, random_seed)
    simple_draws = np.expm1(log_draws)
    portfolio_returns = np.einsum("tsa,a->ts", simple_draws, vector)
    growth = np.cumprod(1.0 + portfolio_returns, axis=0)
    values = np.vstack([np.full(simulations, initial_value), initial_value * growth])
    return pd.DataFrame(values, index=pd.RangeIndex(periods + 1, name="trading_day"))


def simulation_summary(paths: pd.DataFrame, initial_value: float) -> dict[str, float]:
    """Summarize terminal simulated portfolio values."""
    terminal = paths.iloc[-1]
    return {
        "percentile_05": float(terminal.quantile(0.05)),
        "median": float(terminal.quantile(0.50)),
        "percentile_95": float(terminal.quantile(0.95)),
        "mean": float(terminal.mean()),
        "loss_probability": float((terminal < initial_value).mean()),
    }

