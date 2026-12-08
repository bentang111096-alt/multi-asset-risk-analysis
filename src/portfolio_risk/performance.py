"""Portfolio performance metrics with explicit daily-frequency conventions."""

from __future__ import annotations

import numpy as np
import pandas as pd


TRADING_DAYS = 252


def _valid_returns(returns: pd.Series) -> pd.Series:
    cleaned = pd.Series(returns, dtype=float).dropna()
    if cleaned.empty:
        raise ValueError("報酬率資料不可為空。")
    if not np.isfinite(cleaned).all():
        raise ValueError("報酬率包含無限值。")
    return cleaned


def cumulative_returns(returns: pd.Series) -> pd.Series:
    """Return cumulative simple returns, starting after the first observation."""
    cleaned = _valid_returns(returns)
    result = (1.0 + cleaned).cumprod() - 1.0
    result.name = "Cumulative return"
    return result


def total_return(returns: pd.Series) -> float:
    """Return compounded holding-period return."""
    return float((1.0 + _valid_returns(returns)).prod() - 1.0)


def annualized_return(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Geometrically annualize a simple-return series."""
    cleaned = _valid_returns(returns)
    terminal_wealth = float((1.0 + cleaned).prod())
    if terminal_wealth <= 0:
        raise ValueError("累積資產價值必須大於零才能計算年化報酬。")
    return terminal_wealth ** (periods_per_year / len(cleaned)) - 1.0


def annualized_volatility(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Annualize sample standard deviation of periodic returns."""
    cleaned = _valid_returns(returns)
    if len(cleaned) < 2:
        raise ValueError("至少需要兩筆報酬率才能計算波動率。")
    return float(cleaned.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    """Annualized Sharpe ratio using a geometrically converted risk-free rate."""
    cleaned = _valid_returns(returns)
    daily_risk_free = (1.0 + risk_free_rate) ** (1.0 / periods_per_year) - 1.0
    excess = cleaned - daily_risk_free
    denominator = excess.std(ddof=1)
    if np.isclose(denominator, 0.0):
        return float("nan")
    return float(excess.mean() / denominator * np.sqrt(periods_per_year))


def downside_deviation(
    returns: pd.Series,
    minimum_acceptable_return: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    """Annualized lower partial deviation around an annual target return."""
    cleaned = _valid_returns(returns)
    periodic_target = (1.0 + minimum_acceptable_return) ** (1.0 / periods_per_year) - 1.0
    downside = np.minimum(cleaned - periodic_target, 0.0)
    return float(np.sqrt(np.mean(np.square(downside))) * np.sqrt(periods_per_year))


def sortino_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    """Geometric annual excess return divided by annual downside deviation."""
    denominator = downside_deviation(returns, risk_free_rate, periods_per_year)
    if np.isclose(denominator, 0.0):
        return float("nan")
    return float((annualized_return(returns, periods_per_year) - risk_free_rate) / denominator)


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Return percentage decline from the running wealth peak."""
    wealth = (1.0 + _valid_returns(returns)).cumprod()
    drawdown = wealth / wealth.cummax() - 1.0
    drawdown.name = "Drawdown"
    return drawdown


def maximum_drawdown(returns: pd.Series) -> float:
    """Return the most negative peak-to-trough drawdown."""
    return float(drawdown_series(returns).min())


def beta(portfolio: pd.Series, benchmark: pd.Series) -> float:
    """Return OLS slope of portfolio returns on benchmark returns."""
    aligned = pd.concat(
        [pd.Series(portfolio, name="portfolio"), pd.Series(benchmark, name="benchmark")],
        axis=1,
        join="inner",
    ).dropna()
    if len(aligned) < 2:
        raise ValueError("Beta 至少需要兩筆共同報酬率。")
    benchmark_variance = aligned["benchmark"].var(ddof=1)
    if np.isclose(benchmark_variance, 0.0):
        return float("nan")
    covariance = aligned.cov(ddof=1).loc["portfolio", "benchmark"]
    return float(covariance / benchmark_variance)


def performance_summary(
    returns: pd.Series,
    benchmark: pd.Series | None = None,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
) -> dict[str, float]:
    """Calculate the Phase 2 performance metric set."""
    metrics = {
        "total_return": total_return(returns),
        "annualized_return": annualized_return(returns, periods_per_year),
        "annualized_volatility": annualized_volatility(returns, periods_per_year),
        "sharpe_ratio": sharpe_ratio(returns, risk_free_rate, periods_per_year),
        "sortino_ratio": sortino_ratio(returns, risk_free_rate, periods_per_year),
        "maximum_drawdown": maximum_drawdown(returns),
    }
    metrics["beta"] = beta(returns, benchmark) if benchmark is not None else float("nan")
    return metrics

