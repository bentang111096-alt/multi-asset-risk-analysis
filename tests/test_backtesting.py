from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio_risk.backtesting import backtest_target_weights, out_of_sample_backtest, split_train_test


def synthetic_returns(rows: int = 160) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        rng.normal([0.0004, 0.0002, 0.0003], [0.01, 0.006, 0.008], size=(rows, 3)),
        index=pd.bdate_range("2020-01-01", periods=rows),
        columns=["A", "B", "C"],
    )


def test_split_train_test_is_chronological_and_non_overlapping() -> None:
    train, test = split_train_test(synthetic_returns(), training_ratio=0.60)
    assert len(train) == 96
    assert len(test) == 64
    assert train.index.max() < test.index.min()


def test_buy_and_hold_weights_drift_after_returns() -> None:
    returns = pd.DataFrame(
        {"A": [0.10, 0.00], "B": [0.00, 0.10]},
        index=pd.bdate_range("2024-01-01", periods=2),
    )
    result = backtest_target_weights(returns, pd.Series([0.5, 0.5], index=returns.columns), "none")
    assert result.iloc[0] == pytest.approx(0.05)
    assert result.iloc[1] == pytest.approx((0.5 / 1.05) * 0.10)


def test_daily_rebalancing_keeps_target_weights() -> None:
    returns = pd.DataFrame(
        {"A": [0.10, 0.00], "B": [0.00, 0.10]},
        index=pd.bdate_range("2024-01-01", periods=2),
    )
    result = backtest_target_weights(returns, pd.Series([0.5, 0.5], index=returns.columns), "daily")
    assert list(result) == pytest.approx([0.05, 0.05])


def test_future_data_does_not_change_training_weights() -> None:
    original = synthetic_returns()
    first = out_of_sample_backtest(original, training_ratio=0.60, max_weight=0.8)
    changed = original.copy()
    changed.loc[first.test_start:, "A"] = 0.25
    second = out_of_sample_backtest(changed, training_ratio=0.60, max_weight=0.8)
    pd.testing.assert_frame_equal(first.weights, second.weights)


def test_backtest_outputs_valid_strategy_series() -> None:
    result = out_of_sample_backtest(synthetic_returns(), training_ratio=0.60, max_weight=0.8)
    assert list(result.strategy_returns.columns) == ["Equal Weight", "Minimum Variance", "Maximum Sharpe", "Risk Parity"]
    assert np.allclose(result.weights.sum(axis=0), 1.0)
    assert not result.strategy_returns.isna().any().any()

