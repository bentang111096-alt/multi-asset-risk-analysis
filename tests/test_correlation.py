from __future__ import annotations

import pandas as pd
import pytest

from portfolio_risk.correlation import annualized_covariance, correlation_matrix, rolling_correlation


def sample_returns() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "A": [0.01, 0.02, -0.01, 0.00],
            "B": [0.02, 0.04, -0.02, 0.00],
            "C": [-0.01, 0.01, 0.00, 0.02],
        }
    )


def test_correlation_matrix_is_symmetric_with_unit_diagonal() -> None:
    result = correlation_matrix(sample_returns())
    assert result.equals(result.T)
    assert list(result.values.diagonal()) == pytest.approx([1.0, 1.0, 1.0])


def test_annualized_covariance_scales_periodic_sample_covariance() -> None:
    returns = sample_returns()
    assert annualized_covariance(returns, periods_per_year=12).equals(returns.cov() * 12)


def test_rolling_correlation_returns_expected_perfect_relationship() -> None:
    result = rolling_correlation(sample_returns(), "A", "B", window=3)
    assert len(result) == 2
    assert list(result) == pytest.approx([1.0, 1.0])

