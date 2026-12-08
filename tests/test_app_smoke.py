from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from portfolio_risk.ui_helpers import (
    average_pairwise_correlation,
    correlation_regime,
    equal_weight_percentages,
    portfolio_diagnostic_message,
    select_metric_leaders,
)


def test_default_offline_workflow_loads_dashboard_without_exception() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=20)

    assert not app.exception
    assert app.button[0].label == "套用設定並載入"

    app.button[0].click().run(timeout=20)

    assert not app.exception
    assert app.success
    assert "754 個交易日" in app.success[0].value
    assert any(tab.label == "樣本外回測與壓力" for tab in app.tabs)
    assert any(tab.label == "Monte Carlo" for tab in app.tabs)
    assert any(tab.label == "策略實驗室" for tab in app.tabs)


def test_equal_weight_display_defaults_sum_to_exactly_one_hundred_percent() -> None:
    displayed = equal_weight_percentages(["SPY", "QQQ", "TLT", "GLD", "VNQ", "VEA"])

    assert sum(displayed.values()) == 100.0
    assert displayed["VEA"] == 16.65


def test_average_pairwise_correlation_excludes_diagonal() -> None:
    import pandas as pd

    matrix = pd.DataFrame(
        [[1.0, 0.2, 0.4], [0.2, 1.0, 0.6], [0.4, 0.6, 1.0]],
        columns=["A", "B", "C"],
        index=["A", "B", "C"],
    )

    assert average_pairwise_correlation(matrix) == pytest.approx(0.4)


def test_correlation_regime_boundaries_are_explicit() -> None:
    assert correlation_regime(0.29) == "偏低"
    assert correlation_regime(0.30) == "中等"
    assert correlation_regime(0.60) == "偏高"
    assert correlation_regime(float("nan")) == "資料不足"


def test_metric_leaders_preserve_ties_and_ignore_missing_values() -> None:
    import pandas as pd

    table = pd.DataFrame(
        {"Sharpe Ratio": [0.5, 0.5, float("nan"), -0.2]},
        index=["A", "B", "C", "D"],
    )

    assert select_metric_leaders(table, "Sharpe Ratio", higher_is_better=True) == ["A", "B"]
    assert select_metric_leaders(table, "Sharpe Ratio", higher_is_better=False) == ["D"]
    assert select_metric_leaders(table.iloc[[2]], "Sharpe Ratio", higher_is_better=True) == []


def test_metric_leaders_reject_missing_column() -> None:
    import pandas as pd

    with pytest.raises(ValueError, match="缺少比較欄位"):
        select_metric_leaders(pd.DataFrame({"return": [0.1]}), "volatility", higher_is_better=False)


def test_portfolio_diagnostic_message_reports_concentration_without_advice() -> None:
    message = portfolio_diagnostic_message(0.7, "QQQ", 0.55)

    assert "相關性偏高" in message
    assert "風險來源高度集中" in message
    assert "買" not in message
    assert "賣" not in message
