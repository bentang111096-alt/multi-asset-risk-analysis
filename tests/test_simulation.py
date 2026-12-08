from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio_risk.simulation import (
    simulate_correlated_log_returns,
    simulate_portfolio_paths,
    simulation_summary,
)


def historical_returns() -> pd.DataFrame:
    rng = np.random.default_rng(10)
    covariance = np.array([[0.0001, 0.00006], [0.00006, 0.000144]])
    values = rng.multivariate_normal([0.0003, 0.0002], covariance, size=300)
    return pd.DataFrame(values, columns=["A", "B"], index=pd.bdate_range("2023-01-01", periods=300))


def test_simulation_is_reproducible_and_positive() -> None:
    returns = historical_returns()
    first = simulate_portfolio_paths(returns, [0.6, 0.4], years=1, simulations=50, random_seed=12)
    second = simulate_portfolio_paths(returns, [0.6, 0.4], years=1, simulations=50, random_seed=12)
    pd.testing.assert_frame_equal(first, second)
    assert first.shape == (253, 50)
    assert (first > 0).all().all()


def test_correlated_draws_approximately_preserve_input_correlation() -> None:
    correlation = 0.70
    covariance = np.array([[1.0, correlation], [correlation, 1.0]])
    draws = simulate_correlated_log_returns(np.zeros(2), covariance, periods=500, simulations=100, random_seed=5)
    empirical = np.corrcoef(draws.reshape(-1, 2), rowvar=False)[0, 1]
    assert empirical == pytest.approx(correlation, abs=0.02)


def test_simulation_summary_reports_ordered_percentiles() -> None:
    paths = simulate_portfolio_paths(historical_returns(), [0.5, 0.5], simulations=100, random_seed=3)
    summary = simulation_summary(paths, initial_value=100_000)
    assert summary["percentile_05"] <= summary["median"] <= summary["percentile_95"]
    assert 0 <= summary["loss_probability"] <= 1
