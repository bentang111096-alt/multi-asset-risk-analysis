"""Reusable presentation helpers for the Streamlit workspace."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
import plotly.graph_objects as go


CHART_COLORS = ["#22C55E", "#38BDF8", "#F97316", "#E879F9", "#FACC15", "#94A3B8"]


def format_percent(value: float) -> str:
    """Format a decimal value as a two-decimal percentage."""
    return f"{value:.2%}"


def equal_weight_percentages(tickers: list[str]) -> dict[str, float]:
    """Return display-ready equal weights that add to exactly 100.00%."""
    if not tickers:
        raise ValueError("資產清單不可為空。")
    rounded = round(100.0 / len(tickers), 2)
    percentages = [rounded] * (len(tickers) - 1)
    percentages.append(round(100.0 - sum(percentages), 2))
    return dict(zip(tickers, percentages))


def allocation_chart(weights: pd.Series, asset_labels: Mapping[str, str]) -> go.Figure:
    """Build the portfolio allocation donut chart."""
    labels = [f"{ticker} · {asset_labels.get(ticker, '自訂資產')}" for ticker in weights.index]
    figure = go.Figure(
        go.Pie(
            labels=labels,
            values=weights.values,
            hole=0.67,
            textinfo="percent",
            marker=dict(colors=CHART_COLORS[: len(weights)]),
            hovertemplate="%{label}<br>權重 %{percent}<extra></extra>",
        )
    )
    figure.update_layout(
        height=340,
        margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(orientation="h", y=-0.1),
        annotations=[dict(text="配置", x=0.5, y=0.5, showarrow=False, font_size=17)],
    )
    return polish_figure(figure)


def polish_figure(figure: go.Figure) -> go.Figure:
    """Apply consistent typography, grid and hover styling to a Plotly figure."""
    figure.update_layout(
        font=dict(family="Inter, Noto Sans TC, sans-serif", color="#E7EEF8"),
        hoverlabel=dict(bgcolor="#101C2D", bordercolor="#334155", font_color="#F8FAFC"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=CHART_COLORS,
    )
    figure.update_xaxes(gridcolor="rgba(148,163,184,.12)", zerolinecolor="rgba(148,163,184,.2)")
    figure.update_yaxes(gridcolor="rgba(148,163,184,.12)", zerolinecolor="rgba(148,163,184,.2)")
    return figure


def average_pairwise_correlation(correlations: pd.DataFrame) -> float:
    """Return the mean off-diagonal correlation."""
    if correlations.shape[0] < 2:
        return float("nan")
    mask = ~pd.DataFrame(False, index=correlations.index, columns=correlations.columns)
    for label in correlations.index.intersection(correlations.columns):
        mask.loc[label, label] = False
    values = correlations.where(mask).stack(future_stack=True)
    return float(values.mean())


def correlation_regime(value: float) -> str:
    """Translate an average correlation into a neutral diversification label."""
    if not np.isfinite(value):
        return "資料不足"
    if value < 0.3:
        return "偏低"
    if value < 0.6:
        return "中等"
    return "偏高"


def portfolio_diagnostic_message(
    average_correlation: float,
    top_risk_asset: str,
    top_risk_share: float,
) -> str:
    """Generate a descriptive, non-prescriptive portfolio risk summary."""
    regime = correlation_regime(average_correlation)
    if regime == "偏低":
        diversification = "資產間平均相關性偏低，歷史樣本呈現較明顯的分散效果。"
    elif regime == "中等":
        diversification = "資產間平均相關性中等，分散效果存在，但市場壓力下仍可能同步波動。"
    elif regime == "偏高":
        diversification = "資產間平均相關性偏高，名目上的多資產配置未必能帶來充分分散。"
    else:
        diversification = "目前資料不足，無法判斷資產間的平均相關程度。"

    if not np.isfinite(top_risk_share):
        concentration = "目前資料不足，無法判斷主要風險來源。"
    elif top_risk_share >= 0.5:
        concentration = f"{top_risk_asset} 貢獻 {top_risk_share:.1%} 的估計波動風險，風險來源高度集中。"
    elif top_risk_share >= 0.35:
        concentration = f"{top_risk_asset} 貢獻 {top_risk_share:.1%} 的估計波動風險，是需要留意的主要來源。"
    else:
        concentration = f"最大風險來源為 {top_risk_asset}（{top_risk_share:.1%}），未形成單一資產過半的風險集中。"
    return f"{diversification} {concentration}"


def select_metric_leaders(
    table: pd.DataFrame,
    column: str,
    *,
    higher_is_better: bool,
) -> list[str]:
    """Return every tied strategy at the best finite value for a metric."""
    if column not in table.columns:
        raise ValueError(f"缺少比較欄位：{column}")
    values = pd.to_numeric(table[column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        return []
    best = values.max() if higher_is_better else values.min()
    return [str(index) for index, value in values.items() if np.isclose(value, best, rtol=1e-9, atol=1e-12)]


def join_leaders(leaders: list[str]) -> str:
    """Format one or more tied strategy names for display."""
    return "、".join(leaders) if leaders else "無法判定"


def weight_adjustment_table(
    current_weights: pd.Series,
    target_weights: pd.Series,
    *,
    unchanged_tolerance: float = 0.0005,
) -> pd.DataFrame:
    """Compare current and reference weights with explicit percentage-point actions."""
    current = pd.to_numeric(current_weights, errors="coerce").astype(float)
    target = pd.to_numeric(target_weights, errors="coerce").reindex(current.index).astype(float)
    if current.empty or target.isna().any():
        raise ValueError("目前權重與參考權重必須包含相同資產。")
    if not np.isfinite(current).all() or not np.isfinite(target).all():
        raise ValueError("權重比較不可包含非有限值。")

    differences = target - current

    def describe_change(difference: float) -> str:
        percentage_points = abs(difference) * 100
        if abs(difference) <= unchanged_tolerance:
            return "維持不變"
        direction = "增加" if difference > 0 else "減少"
        return f"{direction} {percentage_points:.2f} 個百分點"

    return pd.DataFrame(
        {
            "目前權重": current,
            "樣本外參考權重": target,
            "調整幅度": differences,
            "操作提示": differences.map(describe_change),
        },
        index=current.index,
    )
