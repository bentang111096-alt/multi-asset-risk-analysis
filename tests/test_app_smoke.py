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
    weight_adjustment_table,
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
    assert any(tab.label == "投資組合最佳化" for tab in app.tabs)
    assert any(tab.label == "Monte Carlo" for tab in app.tabs)
    assert any(tab.label == "策略實驗室" for tab in app.tabs)
    assert "Equal Weight" not in app_path.read_text(encoding="utf-8")

    weight_inputs = {widget.label: widget for widget in app.number_input if widget.label in {"SPY", "QQQ"}}
    weight_inputs["SPY"].set_value(17.67)
    weight_inputs["QQQ"].set_value(15.67)
    app.run(timeout=20)

    assert not app.exception
    assert next(widget for widget in app.number_input if widget.label == "SPY").value == 17.67
    assert next(widget for widget in app.number_input if widget.label == "QQQ").value == 15.67
    assert "100.00%" in [metric.value for metric in app.metric]
    assert any("目前配置直接採用" in caption.value for caption in app.caption)

    backtest_button = next(button for button in app.button if button.label == "執行樣本外回測")
    backtest_button.click().run(timeout=30)

    assert not app.exception
    assert "測試使用的目標權重" in [subheader.value for subheader in app.subheader]
    assert any("目前配置" in dataframe.value.columns for dataframe in app.dataframe)
    metric_labels = [metric.label for metric in app.metric]
    assert "Max Sharpe · 累積報酬" in metric_labels
    assert "Max Sharpe · 夏普值" in metric_labels
    assert any("綠色列標示 Maximum Sharpe 策略" in caption.value for caption in app.caption)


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


def test_weight_adjustment_table_gives_percentage_point_actions() -> None:
    import pandas as pd

    current = pd.Series({"SPY": 0.60, "TLT": 0.40})
    target = pd.Series({"SPY": 0.45, "TLT": 0.55})

    result = weight_adjustment_table(current, target)

    assert result.loc["SPY", "調整幅度"] == pytest.approx(-0.15)
    assert result.loc["SPY", "操作提示"] == "減少 15.00 個百分點"
    assert result.loc["TLT", "操作提示"] == "增加 15.00 個百分點"
