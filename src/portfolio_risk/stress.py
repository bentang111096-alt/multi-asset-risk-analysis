"""Historical stress-window analysis for strategy return series."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .performance import annualized_volatility, maximum_drawdown, total_return


@dataclass(frozen=True)
class StressScenario:
    name: str
    start: pd.Timestamp
    end: pd.Timestamp
    description: str


PREDEFINED_SCENARIOS = (
    StressScenario(
        "2020 疫情股災",
        pd.Timestamp("2020-02-19"),
        pd.Timestamp("2020-03-23"),
        "全球風險性資產快速下跌的短期極端情境。",
    ),
    StressScenario(
        "2022 股票與債券壓力",
        pd.Timestamp("2022-01-03"),
        pd.Timestamp("2022-10-12"),
        "高通膨與升息環境下，股票與長天期債券同步承壓。",
    ),
)


def stress_window(
    strategy_returns: pd.DataFrame,
    start: object,
    end: object,
    minimum_observations: int = 2,
) -> pd.DataFrame:
    """Calculate strategy performance within an inclusive historical window."""
    start_timestamp = pd.Timestamp(start)
    end_timestamp = pd.Timestamp(end)
    if start_timestamp > end_timestamp:
        raise ValueError("壓力測試開始日期不可晚於結束日期。")
    window = strategy_returns.sort_index().loc[start_timestamp:end_timestamp].dropna(how="any")
    if len(window) < minimum_observations:
        raise ValueError("指定情境與目前測試資料沒有足夠的重疊交易日。")
    rows = []
    for strategy in window.columns:
        series = window[strategy]
        rows.append(
            {
                "strategy": strategy,
                "observations": len(series),
                "total_return": total_return(series),
                "annualized_volatility": annualized_volatility(series),
                "maximum_drawdown": maximum_drawdown(series),
                "worst_day": float(series.min()),
            }
        )
    return pd.DataFrame(rows).set_index("strategy")


def worst_rolling_window(
    strategy_returns: pd.DataFrame,
    window: int = 21,
) -> pd.DataFrame:
    """Locate each strategy's worst compounded rolling return window."""
    if window < 2 or len(strategy_returns) < window:
        raise ValueError("滾動壓力視窗長度無效或資料不足。")
    rows = []
    for strategy in strategy_returns.columns:
        compounded = (1.0 + strategy_returns[strategy]).rolling(window).apply(lambda values: values.prod() - 1.0, raw=True)
        end = compounded.idxmin()
        end_position = strategy_returns.index.get_loc(end)
        start = strategy_returns.index[end_position - window + 1]
        rows.append(
            {
                "strategy": strategy,
                "start": start,
                "end": end,
                "return": float(compounded.loc[end]),
            }
        )
    return pd.DataFrame(rows).set_index("strategy")

