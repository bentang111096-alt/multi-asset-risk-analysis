from __future__ import annotations

import pandas as pd
import pytest

from portfolio_risk.portfolio import growth_index, portfolio_returns, validate_weights


def test_validate_weights_accepts_fully_invested_long_only() -> None:
    result = validate_weights([0.6, 0.4])
    assert result.sum() == pytest.approx(1.0)


@pytest.mark.parametrize("weights", [[0.5, 0.3], [1.1, -0.1]])
def test_validate_weights_rejects_invalid_portfolios(weights: list[float]) -> None:
    with pytest.raises(ValueError):
        validate_weights(weights)


def test_portfolio_returns_respects_column_order() -> None:
    returns = pd.DataFrame(
        {"SPY": [0.10, 0.00], "TLT": [0.00, 0.10]},
        index=pd.date_range("2024-01-01", periods=2),
    )
    result = portfolio_returns(returns, [0.75, 0.25])
    assert list(result) == pytest.approx([0.075, 0.025])


def test_growth_index_compounds_returns() -> None:
    returns = pd.Series([0.10, -0.10])
    result = growth_index(returns)
    assert result.iloc[-1] == pytest.approx(99.0)

