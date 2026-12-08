from __future__ import annotations

import pandas as pd
import pytest

from portfolio_risk.stress import stress_window, worst_rolling_window


def strategy_returns() -> pd.DataFrame:
    return pd.DataFrame(
        {"A": [0.01, -0.10, -0.05, 0.03, 0.02], "B": [0.00, -0.04, -0.02, 0.01, 0.01]},
        index=pd.bdate_range("2024-01-01", periods=5),
    )


def test_stress_window_reports_compounded_return_and_drawdown() -> None:
    result = stress_window(strategy_returns(), "2024-01-02", "2024-01-05")
    expected = (1 - 0.10) * (1 - 0.05) * (1 + 0.03) * (1 + 0.02) - 1
    assert result.loc["A", "total_return"] == pytest.approx(expected)
    assert result.loc["A", "maximum_drawdown"] <= 0


def test_stress_window_rejects_missing_overlap() -> None:
    with pytest.raises(ValueError, match="沒有足夠"):
        stress_window(strategy_returns(), "2020-01-01", "2020-02-01")


def test_worst_rolling_window_finds_largest_compounded_loss() -> None:
    result = worst_rolling_window(strategy_returns(), window=2)
    assert result.loc["A", "return"] == pytest.approx((1 - 0.10) * (1 - 0.05) - 1)

