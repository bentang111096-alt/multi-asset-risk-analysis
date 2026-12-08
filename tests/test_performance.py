from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio_risk.performance import (
    annualized_return,
    annualized_volatility,
    beta,
    drawdown_series,
    maximum_drawdown,
    sharpe_ratio,
    total_return,
)


def test_total_and_annualized_return_compound() -> None:
    returns = pd.Series([0.10, -0.10])
    assert total_return(returns) == pytest.approx(-0.01)
    assert annualized_return(returns, periods_per_year=2) == pytest.approx(-0.01)


def test_annualized_volatility_uses_sample_standard_deviation() -> None:
    returns = pd.Series([0.01, -0.01])
    expected = returns.std(ddof=1) * np.sqrt(2)
    assert annualized_volatility(returns, periods_per_year=2) == pytest.approx(expected)


def test_sharpe_ratio_matches_manual_frequency_conversion() -> None:
    returns = pd.Series([0.01, 0.02, -0.01, 0.00])
    expected = returns.mean() / returns.std(ddof=1) * np.sqrt(4)
    assert sharpe_ratio(returns, periods_per_year=4) == pytest.approx(expected)


def test_drawdown_and_maximum_drawdown_use_running_peak() -> None:
    returns = pd.Series([0.10, -0.20, 0.10])
    drawdowns = drawdown_series(returns)
    assert list(drawdowns) == pytest.approx([0.0, -0.20, -0.12])
    assert maximum_drawdown(returns) == pytest.approx(-0.20)


def test_beta_matches_known_linear_relationship() -> None:
    benchmark = pd.Series([-0.02, -0.01, 0.01, 0.02])
    portfolio = 1.5 * benchmark + 0.001
    assert beta(portfolio, benchmark) == pytest.approx(1.5)

