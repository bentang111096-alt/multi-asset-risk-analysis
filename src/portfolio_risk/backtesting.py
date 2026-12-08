"""Out-of-sample backtesting with explicit rebalancing and no look-ahead."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from .optimization import (
    estimate_annual_parameters,
    maximum_sharpe,
    minimum_variance,
    risk_parity,
)


RebalanceFrequency = Literal["none", "monthly", "quarterly", "daily"]


@dataclass(frozen=True)
class BacktestResult:
    """Current and training-derived allocations with test-period returns."""

    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    weights: pd.DataFrame
    strategy_returns: pd.DataFrame


def split_train_test(
    asset_returns: pd.DataFrame,
    training_ratio: float = 0.60,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronologically split common returns into non-overlapping samples."""
    cleaned = asset_returns.dropna(how="any").sort_index()
    if not 0.3 <= training_ratio <= 0.9:
        raise ValueError("訓練資料比例必須介於 30% 與 90% 之間。")
    if len(cleaned) < 60:
        raise ValueError("樣本外回測至少需要 60 個共同交易日。")
    split_index = int(np.floor(len(cleaned) * training_ratio))
    split_index = min(max(split_index, 30), len(cleaned) - 20)
    train = cleaned.iloc[:split_index].copy()
    test = cleaned.iloc[split_index:].copy()
    if train.index.max() >= test.index.min():
        raise ValueError("訓練期與測試期不得重疊。")
    return train, test


def _period_key(timestamp: pd.Timestamp, frequency: RebalanceFrequency):
    if frequency == "monthly":
        return (timestamp.year, timestamp.month)
    if frequency == "quarterly":
        return (timestamp.year, (timestamp.month - 1) // 3 + 1)
    return None


def backtest_target_weights(
    asset_returns: pd.DataFrame,
    target_weights: pd.Series,
    rebalance_frequency: RebalanceFrequency = "monthly",
    transaction_cost_bps: float = 0.0,
) -> pd.Series:
    """Backtest target weights with drift between rebalancing dates."""
    if rebalance_frequency not in {"none", "monthly", "quarterly", "daily"}:
        raise ValueError("不支援的再平衡頻率。")
    if transaction_cost_bps < 0:
        raise ValueError("交易成本不可為負。")

    returns = asset_returns.dropna(how="any").copy()
    if returns.empty:
        raise ValueError("回測報酬率資料不可為空。")
    missing = [asset for asset in target_weights.index if asset not in returns.columns]
    if missing or len(target_weights) != returns.shape[1]:
        raise ValueError("目標權重與回測資產不一致。")
    target = target_weights.loc[returns.columns].to_numpy(dtype=float)
    if (target < -1e-10).any() or not np.isclose(target.sum(), 1.0, atol=1e-7):
        raise ValueError("目標權重必須禁止放空且加總為 100%。")

    current = target.copy()
    previous_period = None
    portfolio_returns: list[float] = []
    cost_rate = transaction_cost_bps / 10_000

    for position, (timestamp, row) in enumerate(returns.iterrows()):
        should_rebalance = False
        if position > 0:
            if rebalance_frequency == "daily":
                should_rebalance = True
            elif rebalance_frequency in {"monthly", "quarterly"}:
                current_period = _period_key(timestamp, rebalance_frequency)
                should_rebalance = current_period != previous_period
        if should_rebalance:
            turnover = 0.5 * float(np.abs(target - current).sum())
            rebalance_cost = turnover * cost_rate
            current = target.copy()
        else:
            rebalance_cost = 0.0

        asset_return = row.to_numpy(dtype=float)
        gross_return = float(current @ asset_return)
        net_return = gross_return - rebalance_cost
        portfolio_returns.append(net_return)

        gross_growth = 1.0 + gross_return
        if gross_growth <= 0:
            raise ValueError("投資組合單日損失達 100%，無法繼續追蹤權重。")
        current = current * (1.0 + asset_return) / gross_growth
        previous_period = _period_key(timestamp, rebalance_frequency)

    return pd.Series(portfolio_returns, index=returns.index, name=target_weights.name)


def out_of_sample_backtest(
    asset_returns: pd.DataFrame,
    current_weights: pd.Series,
    training_ratio: float = 0.60,
    risk_free_rate: float = 0.0,
    max_weight: float = 1.0,
    rebalance_frequency: RebalanceFrequency = "monthly",
    transaction_cost_bps: float = 0.0,
) -> BacktestResult:
    """Compare the current allocation with three train-fitted strategies out of sample."""
    train, test = split_train_test(asset_returns, training_ratio)
    expected_returns, covariance = estimate_annual_parameters(train)
    current_allocation = current_weights.copy().rename("目前配置")
    optimized_solutions = [
        minimum_variance(expected_returns, covariance, risk_free_rate, max_weight),
        maximum_sharpe(expected_returns, covariance, risk_free_rate, max_weight),
        risk_parity(expected_returns, covariance, risk_free_rate, max_weight),
    ]
    strategy_weights = [current_allocation] + [solution.weights for solution in optimized_solutions]
    strategy_names = ["目前配置"] + [solution.name for solution in optimized_solutions]
    weights = pd.concat(strategy_weights, axis=1)
    weights.columns = strategy_names
    strategy_returns = pd.concat(
        [
            backtest_target_weights(
                test,
                target_weights,
                rebalance_frequency=rebalance_frequency,
                transaction_cost_bps=transaction_cost_bps,
            ).rename(strategy_name)
            for strategy_name, target_weights in zip(strategy_names, strategy_weights, strict=True)
        ],
        axis=1,
    )
    return BacktestResult(
        train_start=train.index.min(),
        train_end=train.index.max(),
        test_start=test.index.min(),
        test_end=test.index.max(),
        weights=weights,
        strategy_returns=strategy_returns,
    )

