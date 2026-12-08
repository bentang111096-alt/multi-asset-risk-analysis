"""Long-only portfolio optimization and efficient-frontier construction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize


class OptimizationError(RuntimeError):
    """Raised when an optimization problem is invalid or fails to converge."""


@dataclass(frozen=True)
class PortfolioSolution:
    """Validated optimizer output and its annualized statistics."""

    name: str
    weights: pd.Series
    expected_return: float
    volatility: float
    sharpe_ratio: float
    success: bool
    message: str


def estimate_annual_parameters(
    asset_returns: pd.DataFrame,
    periods_per_year: int = 252,
) -> tuple[pd.Series, pd.DataFrame]:
    """Estimate arithmetic annual returns and annual sample covariance."""
    cleaned = asset_returns.dropna(how="any")
    if cleaned.shape[0] < 2 or cleaned.shape[1] < 2:
        raise ValueError("最佳化至少需要兩筆共同觀測與兩項資產。")
    expected_returns = cleaned.mean() * periods_per_year
    covariance = cleaned.cov(ddof=1) * periods_per_year
    return expected_returns, covariance


def _validate_inputs(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    max_weight: float,
) -> tuple[np.ndarray, np.ndarray]:
    if not expected_returns.index.equals(covariance.index) or not covariance.index.equals(covariance.columns):
        raise ValueError("預期報酬與共變異數矩陣的資產順序必須一致。")
    returns = expected_returns.to_numpy(dtype=float)
    matrix = covariance.to_numpy(dtype=float)
    if len(returns) < 2 or matrix.shape != (len(returns), len(returns)):
        raise ValueError("最佳化至少需要兩項資產與方形共變異數矩陣。")
    if not np.isfinite(returns).all() or not np.isfinite(matrix).all():
        raise ValueError("最佳化輸入包含非有限值。")
    if not 0 < max_weight <= 1:
        raise ValueError("單一資產權重上限必須介於 0 與 1。")
    if max_weight * len(returns) < 1 - 1e-10:
        raise ValueError("目前權重上限無法使所有資產權重加總為 100%。")
    return returns, matrix


def portfolio_statistics(
    weights: np.ndarray,
    expected_returns: np.ndarray,
    covariance: np.ndarray,
    risk_free_rate: float = 0.0,
) -> tuple[float, float, float]:
    """Return annual expected return, volatility, and Sharpe ratio."""
    portfolio_return = float(weights @ expected_returns)
    variance = float(weights @ covariance @ weights)
    volatility = float(np.sqrt(max(variance, 0.0)))
    sharpe = (portfolio_return - risk_free_rate) / volatility if volatility > 0 else float("nan")
    return portfolio_return, volatility, float(sharpe)


def _feasible_start(n_assets: int, max_weight: float) -> np.ndarray:
    equal = np.full(n_assets, 1.0 / n_assets)
    if np.all(equal <= max_weight + 1e-12):
        return equal
    raise ValueError("找不到符合權重上限的初始配置。")


def _bounded_random_weights(
    rng: np.random.Generator,
    n_assets: int,
    max_weight: float,
) -> np.ndarray:
    """Sample along a feasible direction from equal weight without rejection."""
    equal = _feasible_start(n_assets, max_weight)
    candidate = rng.dirichlet(np.ones(n_assets))
    direction = candidate - equal
    positive = direction > 0
    if not positive.any():
        return equal
    maximum_scale = float(np.min((max_weight - equal[positive]) / direction[positive]))
    scale = min(1.0, max(0.0, maximum_scale)) * rng.random()
    weights = equal + scale * direction
    return weights / weights.sum()


def _build_solution(
    name: str,
    weights: np.ndarray,
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    risk_free_rate: float,
    success: bool = True,
    message: str = "",
) -> PortfolioSolution:
    cleaned_weights = np.where(np.abs(weights) < 1e-10, 0.0, weights)
    cleaned_weights = cleaned_weights / cleaned_weights.sum()
    portfolio_return, volatility, sharpe = portfolio_statistics(
        cleaned_weights,
        expected_returns.to_numpy(dtype=float),
        covariance.to_numpy(dtype=float),
        risk_free_rate,
    )
    return PortfolioSolution(
        name=name,
        weights=pd.Series(cleaned_weights, index=expected_returns.index, name=name),
        expected_return=portfolio_return,
        volatility=volatility,
        sharpe_ratio=sharpe,
        success=success,
        message=message,
    )


def equal_weight_solution(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    risk_free_rate: float = 0.0,
) -> PortfolioSolution:
    """Return an equal-weight benchmark portfolio."""
    _validate_inputs(expected_returns, covariance, max_weight=1.0)
    weights = np.full(len(expected_returns), 1.0 / len(expected_returns))
    return _build_solution("Equal Weight", weights, expected_returns, covariance, risk_free_rate)


def current_allocation_solution(
    current_weights: pd.Series,
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    risk_free_rate: float = 0.0,
) -> PortfolioSolution:
    """Evaluate the user's current allocation with the same sample estimates."""
    _validate_inputs(expected_returns, covariance, max_weight=1.0)
    weights = pd.to_numeric(current_weights, errors="coerce").reindex(expected_returns.index)
    if weights.isna().any() or not np.isfinite(weights.to_numpy(dtype=float)).all():
        raise ValueError("目前配置必須包含所有資產的有限權重。")
    if (weights < 0).any():
        raise ValueError("目前配置不可包含負權重。")
    if not np.isclose(float(weights.sum()), 1.0, atol=1e-8):
        raise ValueError("目前配置權重總和必須為 100%。")
    return _build_solution(
        "目前配置",
        weights.to_numpy(dtype=float),
        expected_returns,
        covariance,
        risk_free_rate,
    )


def _solve(
    name: str,
    objective: Callable[[np.ndarray], float],
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    risk_free_rate: float,
    max_weight: float,
    extra_constraints: tuple[dict, ...] = (),
    starts: list[np.ndarray] | None = None,
) -> PortfolioSolution:
    returns, _ = _validate_inputs(expected_returns, covariance, max_weight)
    n_assets = len(returns)
    base_start = _feasible_start(n_assets, max_weight)
    candidate_starts = starts or [base_start]
    constraints = ({"type": "eq", "fun": lambda weights: np.sum(weights) - 1.0},) + extra_constraints
    bounds = tuple((0.0, max_weight) for _ in range(n_assets))

    best = None
    for start in candidate_starts:
        result = minimize(
            objective,
            start,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 1500, "ftol": 1e-12},
        )
        feasible = (
            result.success
            and np.isclose(result.x.sum(), 1.0, atol=1e-7)
            and np.all(result.x >= -1e-8)
            and np.all(result.x <= max_weight + 1e-8)
        )
        if feasible and (best is None or result.fun < best.fun):
            best = result

    if best is None:
        raise OptimizationError(f"{name} 最佳化未收斂或沒有可行解。")
    return _build_solution(
        name,
        best.x,
        expected_returns,
        covariance,
        risk_free_rate,
        success=True,
        message=str(best.message),
    )


def minimum_variance(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    risk_free_rate: float = 0.0,
    max_weight: float = 1.0,
) -> PortfolioSolution:
    """Find the long-only fully-invested global minimum-variance portfolio."""
    _, matrix = _validate_inputs(expected_returns, covariance, max_weight)
    return _solve(
        "Minimum Variance",
        lambda weights: float(weights @ matrix @ weights),
        expected_returns,
        covariance,
        risk_free_rate,
        max_weight,
    )


def maximum_sharpe(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    risk_free_rate: float = 0.0,
    max_weight: float = 1.0,
    random_seed: int = 42,
) -> PortfolioSolution:
    """Find the highest-Sharpe solution across multiple feasible starts."""
    returns, matrix = _validate_inputs(expected_returns, covariance, max_weight)
    rng = np.random.default_rng(random_seed)
    starts = [_feasible_start(len(returns), max_weight)]
    while len(starts) < 12:
        starts.append(_bounded_random_weights(rng, len(returns), max_weight))

    def negative_sharpe(weights: np.ndarray) -> float:
        portfolio_return, volatility, _ = portfolio_statistics(weights, returns, matrix, risk_free_rate)
        return -((portfolio_return - risk_free_rate) / volatility) if volatility > 0 else 1e12

    return _solve(
        "Maximum Sharpe",
        negative_sharpe,
        expected_returns,
        covariance,
        risk_free_rate,
        max_weight,
        starts=starts,
    )


def risk_parity(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    risk_free_rate: float = 0.0,
    max_weight: float = 1.0,
) -> PortfolioSolution:
    """Find weights whose volatility contributions are as equal as possible."""
    _, matrix = _validate_inputs(expected_returns, covariance, max_weight)
    target = np.full(len(expected_returns), 1.0 / len(expected_returns))

    def contribution_error(weights: np.ndarray) -> float:
        variance = float(weights @ matrix @ weights)
        if variance <= 0:
            return 1e12
        component = weights * (matrix @ weights) / variance
        return float(np.square(component - target).sum())

    return _solve(
        "Risk Parity",
        contribution_error,
        expected_returns,
        covariance,
        risk_free_rate,
        max_weight,
    )


def efficient_frontier(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    risk_free_rate: float = 0.0,
    max_weight: float = 1.0,
    points: int = 30,
) -> pd.DataFrame:
    """Solve minimum variance at a grid of feasible target returns."""
    returns, matrix = _validate_inputs(expected_returns, covariance, max_weight)
    if points < 2:
        raise ValueError("效率前緣至少需要兩個目標點。")
    min_solution = minimum_variance(expected_returns, covariance, risk_free_rate, max_weight)

    bounds = tuple((0.0, max_weight) for _ in range(len(returns)))
    max_return_result = minimize(
        lambda weights: -float(weights @ returns),
        _feasible_start(len(returns), max_weight),
        method="SLSQP",
        bounds=bounds,
        constraints=({"type": "eq", "fun": lambda weights: np.sum(weights) - 1.0},),
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    if not max_return_result.success:
        raise OptimizationError("無法求得可行集合的最高預期報酬。")

    targets = np.linspace(min_solution.expected_return, float(max_return_result.x @ returns), points)
    rows: list[dict[str, float]] = []
    previous = min_solution.weights.to_numpy()
    for target in targets:
        constraints = (
            {"type": "eq", "fun": lambda weights: np.sum(weights) - 1.0},
            {"type": "eq", "fun": lambda weights, target=target: float(weights @ returns) - target},
        )
        result = minimize(
            lambda weights: float(weights @ matrix @ weights),
            previous,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 1500, "ftol": 1e-12},
        )
        feasible = result.success and np.isclose(result.x @ returns, target, atol=1e-6)
        if not feasible:
            continue
        previous = result.x
        portfolio_return, volatility, sharpe = portfolio_statistics(result.x, returns, matrix, risk_free_rate)
        row = {"expected_return": portfolio_return, "volatility": volatility, "sharpe_ratio": sharpe}
        row.update({f"weight_{name}": weight for name, weight in zip(expected_returns.index, result.x)})
        rows.append(row)

    if len(rows) < 2:
        raise OptimizationError("效率前緣可行點不足。")
    return pd.DataFrame(rows)


def random_portfolios(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    risk_free_rate: float = 0.0,
    max_weight: float = 1.0,
    samples: int = 2000,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Generate reproducible feasible portfolios for visual context only."""
    returns, matrix = _validate_inputs(expected_returns, covariance, max_weight)
    if samples < 1:
        raise ValueError("隨機投資組合數量必須大於零。")
    rng = np.random.default_rng(random_seed)
    rows: list[dict[str, float]] = []
    while len(rows) < samples:
        weights = _bounded_random_weights(rng, len(returns), max_weight)
        portfolio_return, volatility, sharpe = portfolio_statistics(weights, returns, matrix, risk_free_rate)
        row = {"expected_return": portfolio_return, "volatility": volatility, "sharpe_ratio": sharpe}
        row.update({f"weight_{name}": weight for name, weight in zip(expected_returns.index, weights)})
        rows.append(row)
    return pd.DataFrame(rows)

