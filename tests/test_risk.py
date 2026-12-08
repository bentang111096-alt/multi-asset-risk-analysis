from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio_risk.risk import historical_cvar, historical_var, risk_contributions, rolling_volatility


def test_historical_cvar_is_not_less_than_var() -> None:
    returns = pd.Series([-0.10, -0.05, -0.02, 0.01, 0.02, 0.03])
    var = historical_var(returns, confidence=0.80)
    cvar = historical_cvar(returns, confidence=0.80)
    assert var == pytest.approx(0.05)
    assert cvar == pytest.approx(0.075)
    assert cvar >= var


def test_risk_contributions_sum_to_portfolio_volatility() -> None:
    covariance = pd.DataFrame([[0.04, 0.01], [0.01, 0.09]], index=["A", "B"], columns=["A", "B"])
    weights = np.array([0.6, 0.4])
    result = risk_contributions(weights, covariance)
    expected_volatility = np.sqrt(weights @ covariance.to_numpy() @ weights)
    assert result["component_contribution"].sum() == pytest.approx(expected_volatility)
    assert result["percentage_contribution"].sum() == pytest.approx(1.0)


def test_risk_contribution_can_be_negative_for_a_hedging_asset() -> None:
    covariance = pd.DataFrame([[0.04, -0.03], [-0.03, 0.09]], index=["A", "B"], columns=["A", "B"])
    result = risk_contributions([0.8, 0.2], covariance)
    assert result.loc["B", "component_contribution"] < 0


def test_rolling_volatility_annualizes_window_standard_deviation() -> None:
    returns = pd.Series([0.01, -0.01, 0.02, -0.02])
    result = rolling_volatility(returns, window=2, periods_per_year=2)
    assert result.iloc[0] == pytest.approx(returns.iloc[:2].std(ddof=1) * np.sqrt(2))
