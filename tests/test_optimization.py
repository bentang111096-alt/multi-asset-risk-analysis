from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio_risk.optimization import (
    current_allocation_solution,
    efficient_frontier,
    equal_weight_solution,
    maximum_sharpe,
    minimum_variance,
    random_portfolios,
    risk_parity,
)


def test_current_allocation_solution_preserves_user_weights(parameters) -> None:
    expected, covariance = parameters
    current = pd.Series([0.5, 0.3, 0.2], index=expected.index)

    solution = current_allocation_solution(current, expected, covariance, risk_free_rate=0.02)

    assert solution.name == "目前配置"
    pd.testing.assert_series_equal(solution.weights, current.rename("目前配置"))


@pytest.fixture
def parameters() -> tuple[pd.Series, pd.DataFrame]:
    names = ["A", "B", "C"]
    expected = pd.Series([0.06, 0.10, 0.14], index=names)
    covariance = pd.DataFrame(
        [[0.04, 0.006, 0.004], [0.006, 0.09, 0.012], [0.004, 0.012, 0.16]],
        index=names,
        columns=names,
    )
    return expected, covariance


def assert_valid_weights(weights: pd.Series, max_weight: float = 1.0) -> None:
    assert weights.sum() == pytest.approx(1.0, abs=1e-7)
    assert (weights >= -1e-8).all()
    assert (weights <= max_weight + 1e-8).all()


def test_equal_weight_solution(parameters) -> None:
    expected, covariance = parameters
    solution = equal_weight_solution(expected, covariance, risk_free_rate=0.02)
    assert_valid_weights(solution.weights)
    assert list(solution.weights) == pytest.approx([1 / 3, 1 / 3, 1 / 3])


def test_minimum_variance_is_no_riskier_than_equal_weight(parameters) -> None:
    expected, covariance = parameters
    equal = equal_weight_solution(expected, covariance)
    minimum = minimum_variance(expected, covariance, max_weight=0.8)
    assert_valid_weights(minimum.weights, 0.8)
    assert minimum.volatility <= equal.volatility + 1e-9


def test_maximum_sharpe_improves_on_equal_weight(parameters) -> None:
    expected, covariance = parameters
    equal = equal_weight_solution(expected, covariance, risk_free_rate=0.02)
    maximum = maximum_sharpe(expected, covariance, risk_free_rate=0.02, max_weight=0.8)
    assert_valid_weights(maximum.weights, 0.8)
    assert maximum.sharpe_ratio >= equal.sharpe_ratio - 1e-8


def test_risk_parity_equalizes_contributions_for_diagonal_covariance() -> None:
    names = ["A", "B", "C"]
    expected = pd.Series([0.05, 0.06, 0.07], index=names)
    covariance = pd.DataFrame(np.diag([0.04, 0.09, 0.16]), index=names, columns=names)
    solution = risk_parity(expected, covariance)
    assert_valid_weights(solution.weights)
    weights = solution.weights.to_numpy()
    contributions = weights * (covariance.to_numpy() @ weights)
    contribution_shares = contributions / contributions.sum()
    assert contribution_shares == pytest.approx([1 / 3] * 3, abs=1e-5)


def test_efficient_frontier_points_meet_limits_and_are_ordered(parameters) -> None:
    expected, covariance = parameters
    frontier = efficient_frontier(expected, covariance, risk_free_rate=0.02, max_weight=0.8, points=12)
    weight_columns = [column for column in frontier if column.startswith("weight_")]
    assert len(frontier) >= 10
    assert frontier["expected_return"].is_monotonic_increasing
    assert np.allclose(frontier[weight_columns].sum(axis=1), 1.0, atol=1e-6)
    assert (frontier[weight_columns] <= 0.8 + 1e-8).all().all()


def test_random_portfolios_are_reproducible_and_feasible(parameters) -> None:
    expected, covariance = parameters
    first = random_portfolios(expected, covariance, max_weight=0.8, samples=20, random_seed=7)
    second = random_portfolios(expected, covariance, max_weight=0.8, samples=20, random_seed=7)
    pd.testing.assert_frame_equal(first, second)
    weight_columns = [column for column in first if column.startswith("weight_")]
    assert np.allclose(first[weight_columns].sum(axis=1), 1.0)


def test_random_portfolios_support_tight_weight_caps(parameters) -> None:
    expected, covariance = parameters
    result = random_portfolios(expected, covariance, max_weight=0.34, samples=25, random_seed=11)
    weight_columns = [column for column in result if column.startswith("weight_")]
    assert len(result) == 25
    assert (result[weight_columns] <= 0.34 + 1e-10).all().all()
