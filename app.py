"""Streamlit entry point for the multi-asset portfolio analytics workspace."""

from __future__ import annotations

import importlib
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from portfolio_risk.config import ASSET_LABELS, DEFAULT_TICKERS, SAMPLE_DATA_PATH, YFINANCE_CACHE_PATH
from portfolio_risk.data_loader import (
    DataLoadError,
    calculate_returns,
    download_prices,
    load_offline_prices,
    normalize_tickers,
)
from portfolio_risk.portfolio import growth_index, portfolio_returns
from portfolio_risk.performance import drawdown_series, performance_summary
from portfolio_risk.correlation import annualized_covariance, correlation_matrix, rolling_correlation
from portfolio_risk.risk import historical_cvar, historical_var, risk_contributions, rolling_volatility
from portfolio_risk import optimization as _optimization

# Streamlit reruns app.py in a long-lived process during local and cloud hot
# deploys. Reload modules that may have gained new public helpers.
importlib.reload(_optimization)
from portfolio_risk.optimization import (
    OptimizationError,
    current_allocation_solution,
    efficient_frontier,
    estimate_annual_parameters,
    maximum_sharpe,
    minimum_variance,
    random_portfolios,
    risk_parity,
)
from portfolio_risk.backtesting import out_of_sample_backtest
from portfolio_risk.stress import PREDEFINED_SCENARIOS, stress_window, worst_rolling_window
from portfolio_risk.simulation import simulate_portfolio_paths, simulation_summary
from portfolio_risk import ui_helpers as _ui_helpers

# Streamlit Cloud can rerun app.py in a long-lived process immediately after a
# deployment. Reload this presentation-only module so a hot deploy cannot keep
# stale helper definitions from the previous commit.
importlib.reload(_ui_helpers)
from portfolio_risk.ui_helpers import (
    allocation_chart,
    average_pairwise_correlation,
    correlation_regime,
    equal_weight_percentages,
    format_percent,
    join_leaders,
    polish_figure,
    portfolio_diagnostic_message,
    select_metric_leaders,
    weight_adjustment_table,
)


st.set_page_config(
    page_title="多資產風險分析",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _load_prices(
    mode: str,
    tickers: tuple[str, ...],
    start: date,
    end: date,
) -> tuple[pd.DataFrame, str]:
    """Load validated prices only after an explicit user request."""
    if mode == "離線示範":
        loaded = load_offline_prices(SAMPLE_DATA_PATH, list(tickers), start, end)
        return loaded, "合成離線示範資料（固定種子，不代表真實市場）"
    loaded = download_prices(list(tickers), start, end, cache_path=YFINANCE_CACHE_PATH)
    return loaded, "Yahoo Finance 調整後日收盤價"


@st.cache_data(show_spinner=False)
def _cached_optimization(
    asset_returns: pd.DataFrame,
    current_weights: pd.Series,
    risk_free_rate: float,
    max_weight: float,
):
    """Cache the expensive constrained optimization bundle."""
    expected_returns, covariance = estimate_annual_parameters(asset_returns)
    solutions = [
        current_allocation_solution(current_weights, expected_returns, covariance, risk_free_rate),
        minimum_variance(expected_returns, covariance, risk_free_rate, max_weight),
        maximum_sharpe(expected_returns, covariance, risk_free_rate, max_weight),
        risk_parity(expected_returns, covariance, risk_free_rate, max_weight),
    ]
    frontier = efficient_frontier(expected_returns, covariance, risk_free_rate, max_weight, points=28)
    random_set = random_portfolios(
        expected_returns, covariance, risk_free_rate, max_weight, samples=1500, random_seed=42
    )
    return solutions, frontier, random_set


@st.cache_data(show_spinner=False)
def _cached_backtest(
    asset_returns: pd.DataFrame,
    current_weights: pd.Series,
    training_ratio: float,
    risk_free_rate: float,
    max_weight: float,
    rebalance_frequency: str,
    transaction_cost_bps: float,
):
    """Cache a complete out-of-sample backtest for its exact assumptions."""
    return out_of_sample_backtest(
        asset_returns,
        current_weights,
        training_ratio=training_ratio,
        risk_free_rate=risk_free_rate,
        max_weight=max_weight,
        rebalance_frequency=rebalance_frequency,
        transaction_cost_bps=transaction_cost_bps,
    )


@st.cache_data(show_spinner=False)
def _cached_simulation(
    asset_returns: pd.DataFrame,
    current_weights: pd.Series,
    strategy: str,
    risk_free_rate: float,
    max_weight: float,
    years: int,
    simulations: int,
    initial_value: float,
    random_seed: int,
):
    """Resolve a strategy and cache its Monte Carlo paths and summary."""
    if strategy == "目前配置":
        selected_weights = current_weights.copy()
    else:
        expected_returns, covariance = estimate_annual_parameters(asset_returns)
        solutions = {
            "Minimum Variance": minimum_variance(expected_returns, covariance, risk_free_rate, max_weight),
            "Maximum Sharpe": maximum_sharpe(expected_returns, covariance, risk_free_rate, max_weight),
            "Risk Parity": risk_parity(expected_returns, covariance, risk_free_rate, max_weight),
        }
        selected_weights = solutions[strategy].weights
    paths = simulate_portfolio_paths(
        asset_returns,
        selected_weights.values,
        years=years,
        simulations=simulations,
        initial_value=initial_value,
        random_seed=random_seed,
    )
    return paths, simulation_summary(paths, initial_value), selected_weights

st.markdown(
    """
    <style>
    .block-container {max-width: 1400px; padding-top: 1.5rem; padding-bottom: 3rem;}
    [data-testid="stMetric"] {background:linear-gradient(145deg,#101c2d,#0c1727); border:1px solid #24344c; padding:16px; border-radius:14px; box-shadow:0 12px 30px rgba(0,0,0,.12);}
    [data-testid="stMetricValue"] {font-size:1.75rem; letter-spacing:-.03em;}
    .eyebrow {color:#22c55e; font-weight:700; letter-spacing:.12em; font-size:.78rem;}
    .subtitle {color:#9fb0c6; max-width:760px; margin-bottom:1.25rem;}
    .status-card {background:#0c1828; border:1px solid #22334a; border-radius:14px; padding:16px 18px;}
    .hero {background:radial-gradient(circle at 90% 10%,rgba(34,197,94,.15),transparent 38%),linear-gradient(135deg,#0d1b2d,#091421); border:1px solid #20334b; border-radius:22px; padding:26px 28px 22px; margin-bottom:1rem; box-shadow:0 18px 45px rgba(0,0,0,.16);}
    .hero h1 {font-size:2.35rem; letter-spacing:-.045em; margin:.35rem 0 .5rem;}
    .hero p {color:#a8b8cc; max-width:820px; margin:0; font-size:1.03rem;}
    .insight-grid {display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; margin:.85rem 0 1.35rem;}
    .insight {background:#0c1828; border:1px solid #22334a; border-radius:14px; padding:14px 16px;}
    .insight-label {color:#8fa2ba; font-size:.78rem; margin-bottom:4px;}
    .insight-value {color:#f5f8fc; font-size:1.05rem; font-weight:650;}
    .strategy-focus {display:inline-flex; align-items:center; gap:.45rem; color:#86efac; background:rgba(34,197,94,.12); border:1px solid rgba(34,197,94,.45); border-radius:999px; padding:.35rem .75rem; margin:.15rem 0 .65rem; font-size:.82rem; font-weight:750; letter-spacing:.02em;}
    [data-baseweb="tab-list"] {gap:.25rem; overflow-x:auto; scrollbar-width:thin;}
    [data-baseweb="tab"] {white-space:nowrap; padding-left:.8rem; padding-right:.8rem;}
    @media (max-width: 900px) {
        .block-container {padding-left:1rem; padding-right:1rem; padding-top:1rem;}
        .hero {padding:20px; border-radius:16px;}
        .hero h1 {font-size:1.85rem;}
        .insight-grid {grid-template-columns:1fr;}
        [data-testid="stHorizontalBlock"] {flex-wrap:wrap;}
        [data-testid="column"] {min-width:240px; flex:1 1 240px;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)


st.markdown(
    """
    <section class="hero">
        <div class="eyebrow">PORTFOLIO LAB · PHASE 4</div>
        <h1>多資產投資組合工作台</h1>
        <p>從風險衡量與最佳化，進一步檢驗策略的樣本外表現、壓力情境與未來模型分布。</p>
    </section>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("建立分析")
    data_mode = st.segmented_control(
        "資料來源",
        options=["離線示範", "Yahoo Finance"],
        default="離線示範",
        help="離線示範使用固定種子的合成資料，不代表真實市場表現。",
    )
    ticker_text = st.text_input(
        "資產代號",
        value=", ".join(DEFAULT_TICKERS),
        help="使用半形逗號分隔，例如 SPY, TLT, GLD。",
    )
    try:
        selected_tickers = normalize_tickers(ticker_text)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    if len(selected_tickers) > 8:
        st.warning("為了保持圖表易讀，目前最多顯示八項資產。")
        selected_tickers = selected_tickers[:8]

    offline_start = date(2024, 1, 2)
    offline_end = date(2026, 11, 20)
    start_date = st.date_input("開始日期", value=offline_start, max_value=date.today())
    end_date = st.date_input("結束日期", value=offline_end, max_value=date.today())
    if start_date >= end_date:
        st.error("開始日期必須早於結束日期。")
        st.stop()

    with st.expander("分析假設", expanded=False):
        risk_free_rate = st.number_input(
            "年化無風險利率（%）",
            min_value=0.0,
            max_value=20.0,
            value=3.0,
            step=0.25,
            format="%.2f",
            help="用於 Sharpe 與 Sortino Ratio；程式會轉換成日頻率。",
        ) / 100
        confidence = st.select_slider(
            "VaR / CVaR 信心水準",
            options=[0.90, 0.95, 0.975, 0.99],
            value=0.95,
            format_func=lambda value: f"{value:.1%}",
        )
        rolling_window = st.select_slider(
            "滾動視窗（交易日）",
            options=[20, 60, 126, 252],
            value=60,
        )
        minimum_weight_cap = int(np.ceil(100 / len(selected_tickers)))
        max_weight = st.number_input(
            "單一資產權重上限（%）",
            min_value=minimum_weight_cap,
            max_value=100,
            value=max(60, minimum_weight_cap),
            step=5 if minimum_weight_cap % 5 == 0 else 1,
            help="上限過低時可能不存在權重總和為 100% 的可行解。",
        ) / 100
        training_ratio_percent = st.slider(
            "回測訓練資料比例",
            min_value=50,
            max_value=80,
            value=60,
            step=5,
            format="%d%%",
        )
        training_ratio = training_ratio_percent / 100
        rebalance_label = st.selectbox("測試期再平衡", ["每月", "每季", "不再平衡", "每日"])
        rebalance_frequency = {"每月": "monthly", "每季": "quarterly", "不再平衡": "none", "每日": "daily"}[
            rebalance_label
        ]
        transaction_cost_bps = st.number_input(
            "單次換手交易成本（bps）",
            min_value=0.0,
            max_value=100.0,
            value=10.0,
            step=1.0,
            help="1 bps = 0.01%；成本乘以單向換手率。",
        )

    st.divider()
    st.subheader("資產權重")
    allocation_defaults = equal_weight_percentages(selected_tickers)
    entered_weights: dict[str, float] = {}
    for ticker in selected_tickers:
        entered_weights[ticker] = st.number_input(
            ticker,
            min_value=0.0,
            max_value=100.0,
            value=allocation_defaults[ticker],
            step=1.0,
            format="%.2f",
            key=f"weight_{ticker}",
        ) / 100

    weight_total = sum(entered_weights.values())
    delta = weight_total - 1.0
    st.metric("權重總和", format_percent(weight_total), delta=f"{delta:+.2%}" if abs(delta) > 0.0001 else None)
    if not np.isclose(weight_total, 1.0, atol=0.0001):
        st.error("請將權重總和調整為 100% 才能開始分析。")
        st.stop()

    st.caption("首次載入後，修改權重會立即更新工作台中的分析結果。")
    run_analysis = st.button("套用設定並載入", type="primary", width="stretch")

if "analysis_ready" not in st.session_state:
    st.session_state.analysis_ready = False
request_signature = (
    data_mode,
    tuple(selected_tickers),
    start_date.isoformat(),
    end_date.isoformat(),
)
if run_analysis:
    try:
        with st.spinner("正在載入並檢查資料…"):
            loaded_prices, loaded_source_note = _load_prices(
                data_mode, tuple(selected_tickers), start_date, end_date
            )
    except (DataLoadError, ValueError) as exc:
        st.error(f"無法完成資料載入：{exc}")
        st.caption("你可以切換到離線示範模式，或縮短／調整日期區間後再試一次。")
        st.stop()
    else:
        st.session_state.loaded_prices = loaded_prices
        st.session_state.loaded_source_note = loaded_source_note
        st.session_state.loaded_request_signature = request_signature
        st.session_state.analysis_ready = True
        st.session_state.optimization_ready = False
        st.session_state.backtest_ready = False
        st.session_state.simulation_ready = False

if not st.session_state.analysis_ready:
    st.info("左側已填入可直接使用的範例。按下「套用設定並載入」查看工作台。")
    feature_columns = st.columns(3)
    cards = [
        ("01", "績效衡量", "比較複利報酬、波動率、Sharpe、Sortino、Beta 與最大回撤。"),
        ("02", "分散效果", "用相關係數、共變異數與滾動相關性觀察資產是否真正分散。"),
        ("03", "風險來源", "以 Historical VaR、CVaR 與 Euler 分解找出主要風險貢獻者。"),
    ]
    for column, (number, title, description) in zip(feature_columns, cards):
        with column:
            st.markdown(
                f'<div class="status-card"><div class="eyebrow">{number}</div><h3>{title}</h3><p>{description}</p></div>',
                unsafe_allow_html=True,
            )
    st.stop()

if st.session_state.get("loaded_request_signature") != request_signature:
    st.warning("資料來源、資產或日期已變更。請按下「套用設定並載入」後再分析；系統不會在背景自動下載。")
    st.stop()

try:
    prices = st.session_state.loaded_prices.copy()
    source_note = st.session_state.loaded_source_note
    returns = calculate_returns(prices)
    weights = pd.Series(entered_weights).loc[prices.columns]
    portfolio_daily_returns = portfolio_returns(returns, weights.values)
    wealth = growth_index(portfolio_daily_returns)
except (DataLoadError, ValueError) as exc:
    st.error(f"無法完成分析：{exc}")
    st.stop()

st.success(f"已載入 {len(prices):,} 個交易日、{len(prices.columns)} 項資產。")
st.caption(f"資料來源：{source_note}｜資料期間：{prices.index.min():%Y-%m-%d} 至 {prices.index.max():%Y-%m-%d}")

benchmark_returns = returns["SPY"] if "SPY" in returns.columns else None
summary = performance_summary(
    portfolio_daily_returns,
    benchmark=benchmark_returns,
    risk_free_rate=risk_free_rate,
)
drawdowns = drawdown_series(portfolio_daily_returns)
correlations = correlation_matrix(returns)
annual_covariance = annualized_covariance(returns)
risk_breakdown = risk_contributions(weights.values, annual_covariance)
var_value = historical_var(portfolio_daily_returns, confidence)
cvar_value = historical_cvar(portfolio_daily_returns, confidence)
rolling_portfolio_volatility = rolling_volatility(portfolio_daily_returns, rolling_window)
average_correlation = average_pairwise_correlation(correlations)
top_risk_asset = risk_breakdown["percentage_contribution"].idxmax()
top_risk_share = risk_breakdown.loc[top_risk_asset, "percentage_contribution"]
correlation_label = correlation_regime(average_correlation)

metric_columns = st.columns(4)
metric_columns[0].metric("年化報酬率", format_percent(summary["annualized_return"]), help="以每日複利終值按 252 個交易日年化")
metric_columns[1].metric("年化波動率", format_percent(summary["annualized_volatility"]), help="日報酬樣本標準差乘以 √252")
metric_columns[2].metric("Sharpe Ratio", f"{summary['sharpe_ratio']:.2f}", help=f"使用年化無風險利率 {risk_free_rate:.2%}")
metric_columns[3].metric("最大回撤", format_percent(summary["maximum_drawdown"]), help="歷史高點至其後谷底的最大跌幅")

st.markdown(
    f"""
    <div class="insight-grid">
        <div class="insight"><div class="insight-label">主要風險來源</div><div class="insight-value">{top_risk_asset} · {top_risk_share:.1%}</div></div>
        <div class="insight"><div class="insight-label">平均資產相關性</div><div class="insight-value">{average_correlation:.2f} · {correlation_label}</div></div>
        <div class="insight"><div class="insight-label">分析範圍</div><div class="insight-value">{len(prices):,} 日 · {len(prices.columns)} 項資產</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.info(portfolio_diagnostic_message(average_correlation, top_risk_asset, top_risk_share))

overview_tab, analytics_group, strategy_group, reference_group = st.tabs(
    ["投資組合總覽", "風險與績效", "策略實驗室", "資料與方法"]
)
with analytics_group:
    performance_tab, diversification_tab, risk_tab = st.tabs(
        ["績效分析", "分散效果", "風險分析"]
    )
with strategy_group:
    optimization_tab, backtest_tab, simulation_tab = st.tabs(
        ["樣本內最佳化", "投資組合最佳化", "Monte Carlo"]
    )
with reference_group:
    data_tab, methodology_tab = st.tabs(["資料品質", "方法說明"])

with overview_tab:
    left, right = st.columns([1.65, 1], gap="large")
    with left:
        st.subheader("投資組合累積價值")
        figure = px.line(
            wealth.rename("投資組合價值").to_frame(),
            labels={"Date": "日期", "value": "指數（起始值 100）", "variable": ""},
        )
        figure.update_traces(line=dict(width=2.6, color="#22C55E"), hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2f}<extra></extra>")
        figure.update_layout(height=390, showlegend=False, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(polish_figure(figure), width="stretch")
    with right:
        st.subheader("資產配置")
        st.plotly_chart(allocation_chart(weights, ASSET_LABELS), width="stretch")

    st.subheader("目前配置")
    allocation_table = pd.DataFrame(
        {
            "資產類別": [ASSET_LABELS.get(ticker, "自訂資產") for ticker in weights.index],
            "權重": weights.values,
            "起始價格": prices.iloc[0].values,
            "最新價格": prices.iloc[-1].values,
        },
        index=weights.index,
    )
    st.dataframe(
        allocation_table.style.format({"權重": "{:.2%}", "起始價格": "{:.2f}", "最新價格": "{:.2f}"}),
        width="stretch",
    )

with performance_tab:
    st.subheader("風險調整後績效")
    performance_columns = st.columns(4)
    performance_columns[0].metric("期間累積報酬", format_percent(summary["total_return"]))
    performance_columns[1].metric("Sortino Ratio", f"{summary['sortino_ratio']:.2f}", help="年化超額報酬除以年化下行偏差")
    beta_display = f"{summary['beta']:.2f}" if np.isfinite(summary["beta"]) else "N/A"
    performance_columns[2].metric("Beta vs SPY", beta_display, help="若投資組合資料含 SPY，使用共同日報酬估計")
    performance_columns[3].metric("有效交易日", f"{len(portfolio_daily_returns):,}")

    cumulative_frame = pd.DataFrame({"Portfolio": wealth / 100 - 1})
    for ticker in returns.columns:
        cumulative_frame[ticker] = (1 + returns[ticker]).cumprod() - 1
    cumulative_figure = px.line(
        cumulative_frame,
        labels={"Date": "日期", "value": "累積報酬率", "variable": "系列"},
    )
    cumulative_figure.update_yaxes(tickformat=".0%")
    cumulative_figure.update_layout(height=430, margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h"))
    st.plotly_chart(polish_figure(cumulative_figure), width="stretch")

    st.subheader("歷史回撤")
    drawdown_figure = px.area(
        drawdowns.to_frame(),
        labels={"Date": "日期", "value": "回撤", "variable": ""},
    )
    drawdown_figure.update_traces(line_color="#F97316", fillcolor="rgba(249,115,22,.28)")
    drawdown_figure.update_yaxes(tickformat=".0%")
    drawdown_figure.update_layout(height=320, showlegend=False, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(polish_figure(drawdown_figure), width="stretch")

with diversification_tab:
    st.subheader("資產相關係數")
    heatmap = go.Figure(
        go.Heatmap(
            z=correlations.values,
            x=correlations.columns,
            y=correlations.index,
            zmin=-1,
            zmax=1,
            colorscale="RdBu_r",
            text=np.round(correlations.values, 2),
            texttemplate="%{text:.2f}",
            hovertemplate="%{y} / %{x}<br>相關係數 %{z:.3f}<extra></extra>",
        )
    )
    heatmap.update_layout(height=470, margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(polish_figure(heatmap), width="stretch")

    rolling_left, rolling_right = st.columns([1.5, 1], gap="large")
    with rolling_left:
        st.subheader("滾動相關性")
        pair_columns = st.columns(2)
        first_asset = pair_columns[0].selectbox("第一項資產", options=list(returns.columns), index=0)
        second_default = 1 if len(returns.columns) > 1 else 0
        second_asset = pair_columns[1].selectbox("第二項資產", options=list(returns.columns), index=second_default)
        if first_asset == second_asset:
            st.info("請選擇兩項不同資產。")
        else:
            rolling_pair = rolling_correlation(returns, first_asset, second_asset, rolling_window)
            pair_figure = px.line(
                rolling_pair.to_frame(),
                labels={"Date": "日期", "value": "相關係數", "variable": ""},
            )
            pair_figure.add_hline(y=0, line_dash="dot", line_color="#64748B")
            pair_figure.update_yaxes(range=[-1, 1])
            pair_figure.update_layout(height=350, showlegend=False, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(polish_figure(pair_figure), width="stretch")
    with rolling_right:
        st.subheader("年化共變異數")
        st.dataframe(annual_covariance.style.format("{:.4f}"), width="stretch")
        st.caption("共變異數矩陣使用共同有效日報酬的樣本共變異數，再乘以 252 年化。")

with risk_tab:
    st.subheader("歷史尾端損失")
    risk_metric_columns = st.columns(3)
    risk_metric_columns[0].metric(f"單日 Historical VaR ({confidence:.1%})", format_percent(var_value))
    risk_metric_columns[1].metric(f"單日 Historical CVaR ({confidence:.1%})", format_percent(cvar_value))
    risk_metric_columns[2].metric("CVaR / VaR", f"{cvar_value / var_value:.2f}×" if var_value > 0 else "N/A")
    st.caption("VaR 是歷史損失門檻；CVaR 是達到或超過該門檻時的平均損失。兩者皆以正數呈現損失幅度。")

    rolling_risk_left, contribution_right = st.columns([1.55, 1], gap="large")
    with rolling_risk_left:
        st.subheader(f"{rolling_window} 日滾動年化波動率")
        rolling_figure = px.line(
            rolling_portfolio_volatility.to_frame(),
            labels={"Date": "日期", "value": "年化波動率", "variable": ""},
        )
        rolling_figure.update_traces(line_color="#38BDF8", line_width=2.4)
        rolling_figure.update_yaxes(tickformat=".0%")
        rolling_figure.update_layout(height=360, showlegend=False, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(polish_figure(rolling_figure), width="stretch")
    with contribution_right:
        st.subheader("資金權重 vs 風險貢獻")
        contribution_plot = risk_breakdown[["weight", "percentage_contribution"]].rename(
            columns={"weight": "資金權重", "percentage_contribution": "風險貢獻"}
        )
        contribution_figure = px.bar(
            contribution_plot,
            barmode="group",
            labels={"index": "資產", "value": "比例", "variable": ""},
        )
        contribution_figure.update_yaxes(tickformat=".0%")
        contribution_figure.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h"))
        st.plotly_chart(polish_figure(contribution_figure), width="stretch")

    contribution_display = risk_breakdown.rename(
        columns={
            "weight": "資金權重",
            "marginal_contribution": "邊際風險貢獻",
            "component_contribution": "波動率貢獻",
            "percentage_contribution": "風險貢獻比例",
        }
    )
    st.dataframe(
        contribution_display.style.format(
            {
                "資金權重": "{:.2%}",
                "邊際風險貢獻": "{:.2%}",
                "波動率貢獻": "{:.2%}",
                "風險貢獻比例": "{:.2%}",
            }
        ),
        width="stretch",
    )
    st.caption("Euler 分解驗證：各資產波動率貢獻加總等於投資組合年化波動率；避險資產可能出現負貢獻。")

with optimization_tab:
    st.subheader("長期配置策略最佳化")
    st.caption(
        "使用目前完整樣本的算術年化平均報酬與年化共變異數估計；禁止放空、權重總和為 100%，"
        f"單一資產上限為 {max_weight:.0%}。這是樣本內分析，不代表未來績效。"
    )
    if "optimization_ready" not in st.session_state:
        st.session_state.optimization_ready = False
    if st.button("執行最佳化與效率前緣", type="primary", width="stretch"):
        st.session_state.optimization_ready = True

    if not st.session_state.optimization_ready:
        st.info("按下按鈕後，系統會比較目前配置與三種最佳化策略、1,500 組隨機可行組合及 28 個效率前緣目標點。")
    else:
        try:
            with st.spinner("正在求解限制條件與效率前緣…"):
                solutions, frontier, random_set = _cached_optimization(
                    returns, weights, risk_free_rate, max_weight
                )
        except (OptimizationError, ValueError) as exc:
            st.error(f"最佳化無法完成：{exc}")
        else:
            solution_table = pd.DataFrame(
                {
                    "預期年化報酬": [solution.expected_return for solution in solutions],
                    "年化波動率": [solution.volatility for solution in solutions],
                    "Sharpe Ratio": [solution.sharpe_ratio for solution in solutions],
                    "求解狀態": ["成功" if solution.success else "失敗" for solution in solutions],
                },
                index=[solution.name for solution in solutions],
            )
            st.dataframe(
                solution_table.style.format(
                    {"預期年化報酬": "{:.2%}", "年化波動率": "{:.2%}", "Sharpe Ratio": "{:.2f}"}
                ),
                width="stretch",
            )

            return_leaders = select_metric_leaders(
                solution_table, "預期年化報酬", higher_is_better=True
            )
            volatility_leaders = select_metric_leaders(
                solution_table, "年化波動率", higher_is_better=False
            )
            sharpe_leaders = select_metric_leaders(
                solution_table, "Sharpe Ratio", higher_is_better=True
            )
            comparison_columns = st.columns(3)
            comparison_columns[0].metric("樣本內最高預期報酬", join_leaders(return_leaders))
            comparison_columns[1].metric("樣本內最低估計波動", join_leaders(volatility_leaders))
            comparison_columns[2].metric("樣本內最高 Sharpe", join_leaders(sharpe_leaders))
            st.caption(
                "以上排名全部來自同一段歷史樣本的參數估計，只用來說明模型取捨；"
                "是否能延續到未來，必須改看下一頁的樣本外回測。"
            )
            with st.expander("四種策略如何解讀", expanded=False):
                strategy_guide = pd.DataFrame(
                    [
                        ("目前配置", "直接採用左側輸入的使用者權重", "用來比較最佳化前後差異，不受模型權重上限約束"),
                        ("Minimum Variance", "最小化樣本共變異數下的波動率", "偏重低波動與避險資產，仍受共變異數估計影響"),
                        ("Maximum Sharpe", "最大化樣本內超額報酬／波動率", "對平均報酬估計非常敏感，最容易出現權重集中"),
                        ("Risk Parity", "讓各資產的波動率貢獻更接近", "重視風險配置，不直接追求最高預期報酬"),
                    ],
                    columns=["策略", "模型目標", "研究時應注意"],
                )
                st.dataframe(strategy_guide, hide_index=True, width="stretch")

            frontier_figure = go.Figure()
            frontier_figure.add_trace(
                go.Scatter(
                    x=random_set["volatility"],
                    y=random_set["expected_return"],
                    mode="markers",
                    name="隨機可行組合",
                    marker=dict(
                        size=5,
                        color=random_set["sharpe_ratio"],
                        colorscale="Viridis",
                        opacity=0.42,
                        colorbar=dict(title="Sharpe"),
                    ),
                    hovertemplate="波動率 %{x:.2%}<br>預期報酬 %{y:.2%}<extra></extra>",
                )
            )
            frontier_figure.add_trace(
                go.Scatter(
                    x=frontier["volatility"],
                    y=frontier["expected_return"],
                    mode="lines+markers",
                    name="效率前緣",
                    line=dict(color="#22C55E", width=3),
                    marker=dict(size=5),
                    hovertemplate="波動率 %{x:.2%}<br>目標報酬 %{y:.2%}<extra></extra>",
                )
            )
            strategy_colors = ["#94A3B8", "#38BDF8", "#F97316", "#E879F9"]
            for solution, color in zip(solutions, strategy_colors):
                frontier_figure.add_trace(
                    go.Scatter(
                        x=[solution.volatility],
                        y=[solution.expected_return],
                        mode="markers+text",
                        name=solution.name,
                        text=[solution.name],
                        textposition="top center",
                        marker=dict(size=13, color=color, line=dict(color="#07111F", width=1.5)),
                        hovertemplate=(
                            f"{solution.name}<br>波動率 %{{x:.2%}}<br>預期報酬 %{{y:.2%}}"
                            f"<br>Sharpe {solution.sharpe_ratio:.2f}<extra></extra>"
                        ),
                    )
                )
            frontier_figure.update_xaxes(title="年化波動率", tickformat=".0%")
            frontier_figure.update_yaxes(title="預期年化報酬", tickformat=".0%")
            frontier_figure.update_layout(
                height=560,
                margin=dict(l=10, r=10, t=25, b=10),
                legend=dict(orientation="h", y=-0.18),
            )
            st.plotly_chart(polish_figure(frontier_figure), width="stretch")
            st.caption("灰色散點只表示隨機可行組合；綠線才是針對不同目標報酬逐點求解的效率前緣。")

            st.subheader("策略權重比較")
            weight_comparison = pd.concat([solution.weights for solution in solutions], axis=1)
            weight_comparison.columns = [solution.name for solution in solutions]
            weight_long = weight_comparison.reset_index(names="資產").melt(
                id_vars="資產", var_name="策略", value_name="權重"
            )
            weight_figure = px.bar(
                weight_long,
                x="資產",
                y="權重",
                color="策略",
                barmode="group",
            )
            weight_figure.update_yaxes(tickformat=".0%")
            weight_figure.update_layout(height=400, margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h"))
            st.plotly_chart(polish_figure(weight_figure), width="stretch")
            st.dataframe(weight_comparison.style.format("{:.2%}"), width="stretch")

with backtest_tab:
    st.subheader("投資組合最佳化")
    st.caption(
        "系統依時間先後切分資料：目前配置直接採用你輸入的權重；其餘三種策略只用訓練期估計，"
        "再將各自的固定目標權重帶入未參與求解的測試期。"
        f"測試期採「{rebalance_label}」並以單向換手率計入 {transaction_cost_bps:.0f} bps 交易成本。"
    )
    if "backtest_ready" not in st.session_state:
        st.session_state.backtest_ready = False
    if st.button("執行樣本外回測", type="primary", width="stretch"):
        st.session_state.backtest_ready = True

    if not st.session_state.backtest_ready:
        st.info("按下按鈕後，系統會依時間切分訓練期與測試期，並顯示績效、權重及壓力情境。")
    else:
        try:
            with st.spinner("正在訓練配置並執行樣本外測試…"):
                backtest = _cached_backtest(
                    returns,
                    weights,
                    training_ratio,
                    risk_free_rate,
                    max_weight,
                    rebalance_frequency,
                    transaction_cost_bps,
                )
        except (OptimizationError, ValueError) as exc:
            st.error(f"樣本外回測無法完成：{exc}")
        else:
            period_columns = st.columns(2)
            period_columns[0].metric(
                "訓練期（只在此估計權重）",
                f"{backtest.train_start:%Y-%m-%d} — {backtest.train_end:%Y-%m-%d}",
            )
            period_columns[1].metric(
                "測試期（完全樣本外）",
                f"{backtest.test_start:%Y-%m-%d} — {backtest.test_end:%Y-%m-%d}",
            )
            st.success("無前視偏誤：測試期報酬未用於目前配置，也未參與三種最佳化策略的權重估計。")

            backtest_rows = []
            for strategy in backtest.strategy_returns.columns:
                strategy_summary = performance_summary(
                    backtest.strategy_returns[strategy], risk_free_rate=risk_free_rate
                )
                backtest_rows.append(
                    {
                        "策略": strategy,
                        "累積報酬": strategy_summary["total_return"],
                        "年化報酬": strategy_summary["annualized_return"],
                        "年化波動率": strategy_summary["annualized_volatility"],
                        "Sharpe Ratio": strategy_summary["sharpe_ratio"],
                        "最大回撤": strategy_summary["maximum_drawdown"],
                    }
                )
            backtest_summary = pd.DataFrame(backtest_rows).set_index("策略")
            return_leaders = select_metric_leaders(
                backtest_summary, "累積報酬", higher_is_better=True
            )
            drawdown_leaders = select_metric_leaders(
                backtest_summary, "最大回撤", higher_is_better=True
            )
            sharpe_leaders = select_metric_leaders(
                backtest_summary, "Sharpe Ratio", higher_is_better=True
            )
            best_sharpe_value = backtest_summary["Sharpe Ratio"].max()
            reference_strategy = sharpe_leaders[0] if sharpe_leaders else None

            st.markdown("### 樣本外調整參考")
            with st.container(border=True):
                if reference_strategy is None:
                    st.warning("測試期沒有足夠的有限數值，暫時無法產生權重調整參考。")
                else:
                    if best_sharpe_value > 0:
                        st.success(
                            f"若以測試期 Sharpe Ratio 為判準，**{join_leaders(sharpe_leaders)}** 的風險調整後績效相對領先。"
                        )
                    else:
                        st.warning(
                            f"測試期相對領先的是 **{join_leaders(sharpe_leaders)}**，但最佳 Sharpe Ratio 仍為 "
                            f"{best_sharpe_value:.2f}；不宜直接套用這組配置。"
                        )

                    if len(sharpe_leaders) > 1:
                        st.caption(f"領先策略並列；下表先以 {reference_strategy} 作為配置比較基準。")

                    if reference_strategy == "目前配置":
                        st.info(
                            "目前配置在這段樣本外期間的 Sharpe Ratio 已相對領先，"
                            "此項比較沒有顯示改採其他模型權重的必要。"
                        )
                    else:
                        adjustment = weight_adjustment_table(
                            weights,
                            backtest.weights[reference_strategy],
                        )
                        st.markdown(f"**目前輸入權重 → {reference_strategy} 參考權重**")
                        st.dataframe(
                            adjustment.style.format(
                                {
                                    "目前權重": "{:.2%}",
                                    "樣本外參考權重": "{:.2%}",
                                    "調整幅度": "{:+.2%}",
                                }
                            ),
                            width="stretch",
                        )
                        st.caption(
                            "操作提示顯示相對於目前輸入權重需要增減的百分點。這是特定資料期間、再平衡與交易成本假設下的研究參考，不是投資建議。"
                        )

            with st.container(border=True):
                st.markdown("### 完整測試期績效")
                st.markdown(
                    '<div class="strategy-focus">◆ MAXIMUM SHARPE 策略焦點</div>',
                    unsafe_allow_html=True,
                )
                maximum_sharpe_result = backtest_summary.loc["Maximum Sharpe"]
                maximum_sharpe_metrics = st.columns(4)
                maximum_sharpe_metrics[0].metric(
                    "Max Sharpe · 累積報酬", f"{maximum_sharpe_result['累積報酬']:.2%}"
                )
                maximum_sharpe_metrics[1].metric(
                    "Max Sharpe · 年化報酬", f"{maximum_sharpe_result['年化報酬']:.2%}"
                )
                maximum_sharpe_metrics[2].metric(
                    "Max Sharpe · 夏普值", f"{maximum_sharpe_result['Sharpe Ratio']:.2f}"
                )
                maximum_sharpe_metrics[3].metric(
                    "Max Sharpe · 最大回撤", f"{maximum_sharpe_result['最大回撤']:.2%}"
                )
                st.caption(
                    "綠色列標示 Maximum Sharpe 策略；它是在訓練期最大化 Sharpe 的配置，"
                    "不代表測試期的 Sharpe Ratio 必然最高，仍應依下表實際結果比較。"
                )
                maximum_sharpe_row_style = (
                    "background-color: rgba(34, 197, 94, 0.18); color: #f0fdf4; "
                    "font-weight: 750; border-top: 1px solid #22c55e; "
                    "border-bottom: 1px solid #22c55e;"
                )
                styled_backtest_summary = (
                    backtest_summary.style.format(
                        {
                            "累積報酬": "{:.2%}",
                            "年化報酬": "{:.2%}",
                            "年化波動率": "{:.2%}",
                            "Sharpe Ratio": "{:.2f}",
                            "最大回撤": "{:.2%}",
                        }
                    )
                    .apply(
                        lambda row: [maximum_sharpe_row_style] * len(row)
                        if row.name == "Maximum Sharpe"
                        else [""] * len(row),
                        axis=1,
                    )
                    .apply_index(
                        lambda index: [
                            maximum_sharpe_row_style if value == "Maximum Sharpe" else ""
                            for value in index
                        ],
                        axis=0,
                    )
                )
                st.dataframe(styled_backtest_summary, width="stretch")

            backtest_comparison = st.columns(3)
            backtest_comparison[0].metric("測試期最高累積報酬", join_leaders(return_leaders))
            backtest_comparison[1].metric("測試期最小最大回撤", join_leaders(drawdown_leaders))
            backtest_comparison[2].metric("測試期最高 Sharpe", join_leaders(sharpe_leaders))
            if best_sharpe_value <= 0:
                st.warning(
                    "所有策略的測試期 Sharpe Ratio 都不為正；畫面標示的是相對最佳，不能解讀為絕對表現良好。"
                )
            else:
                st.info("此處排名使用完全樣本外的測試期結果，但仍只代表目前日期區間與成本假設。")

            backtest_growth = (1 + backtest.strategy_returns).cumprod() * 100
            backtest_figure = px.line(
                backtest_growth,
                labels={"Date": "日期", "value": "測試期價值（起始值 100）", "variable": "策略"},
            )
            backtest_figure.update_layout(
                height=430,
                margin=dict(l=10, r=10, t=20, b=10),
                legend=dict(orientation="h"),
            )
            st.plotly_chart(polish_figure(backtest_figure), width="stretch")

            st.subheader("測試使用的目標權重")
            st.caption("目前配置來自你的輸入；其餘三欄才是由訓練期資料估計的模型權重。")
            st.dataframe(backtest.weights.style.format("{:.2%}"), width="stretch")

            st.subheader("歷史壓力檢查")
            try:
                worst_windows = worst_rolling_window(backtest.strategy_returns, window=21).rename(
                    columns={"start": "開始日", "end": "結束日", "return": "21 日報酬"}
                )
                st.markdown("**測試期最差 21 個交易日區間**")
                st.dataframe(
                    worst_windows.style.format(
                        {"開始日": "{:%Y-%m-%d}", "結束日": "{:%Y-%m-%d}", "21 日報酬": "{:.2%}"}
                    ),
                    width="stretch",
                )
            except ValueError as exc:
                st.info(str(exc))

            scenario_frames = []
            unavailable_scenarios = []
            for scenario in PREDEFINED_SCENARIOS:
                try:
                    scenario_result = stress_window(
                        backtest.strategy_returns, scenario.start, scenario.end
                    ).reset_index()
                    scenario_result.insert(0, "情境", scenario.name)
                    scenario_frames.append(scenario_result)
                except ValueError:
                    unavailable_scenarios.append(scenario.name)
            if scenario_frames:
                scenario_table = pd.concat(scenario_frames, ignore_index=True).rename(
                    columns={
                        "strategy": "策略",
                        "observations": "交易日",
                        "total_return": "累積報酬",
                        "annualized_volatility": "年化波動率",
                        "maximum_drawdown": "最大回撤",
                        "worst_day": "最差單日",
                    }
                )
                st.markdown("**預設歷史情境**")
                st.dataframe(
                    scenario_table.style.format(
                        {
                            "累積報酬": "{:.2%}",
                            "年化波動率": "{:.2%}",
                            "最大回撤": "{:.2%}",
                            "最差單日": "{:.2%}",
                        }
                    ),
                    hide_index=True,
                    width="stretch",
                )
            if unavailable_scenarios:
                st.caption(
                    "目前測試期未涵蓋："
                    + "、".join(unavailable_scenarios)
                    + "。請擴大 Yahoo Finance 日期範圍後重試。"
                )

            custom_columns = st.columns(2)
            custom_start = custom_columns[0].date_input(
                "自訂壓力開始日",
                value=backtest.test_start.date(),
                min_value=backtest.test_start.date(),
                max_value=backtest.test_end.date(),
                key="stress_start",
            )
            custom_end = custom_columns[1].date_input(
                "自訂壓力結束日",
                value=backtest.test_end.date(),
                min_value=backtest.test_start.date(),
                max_value=backtest.test_end.date(),
                key="stress_end",
            )
            try:
                custom_stress = stress_window(
                    backtest.strategy_returns, custom_start, custom_end
                ).rename(
                    columns={
                        "observations": "交易日",
                        "total_return": "累積報酬",
                        "annualized_volatility": "年化波動率",
                        "maximum_drawdown": "最大回撤",
                        "worst_day": "最差單日",
                    }
                )
                st.dataframe(
                    custom_stress.style.format(
                        {
                            "累積報酬": "{:.2%}",
                            "年化波動率": "{:.2%}",
                            "最大回撤": "{:.2%}",
                            "最差單日": "{:.2%}",
                        }
                    ),
                    width="stretch",
                )
            except ValueError as exc:
                st.info(f"自訂情境尚無法計算：{exc}")

with simulation_tab:
    st.subheader("Monte Carlo 未來價值分布")
    st.caption("依歷史日對數報酬的平均、共變異數與相關結構抽樣；結果是模型情境分布，不是價格預測。")
    simulation_primary_controls = st.columns(3)
    simulation_strategy = simulation_primary_controls[0].selectbox(
        "配置策略",
        ["目前配置", "Minimum Variance", "Maximum Sharpe", "Risk Parity"],
    )
    simulation_years = simulation_primary_controls[1].selectbox("模擬年限", [1, 3, 5], index=0)
    simulation_count = simulation_primary_controls[2].selectbox("模擬路徑", [500, 1000], index=1)
    simulation_value_controls = st.columns(3)
    simulation_initial = simulation_value_controls[0].number_input(
        "初始價值", min_value=1_000.0, value=100_000.0, step=10_000.0, format="%.0f"
    )
    simulation_target = simulation_value_controls[1].number_input(
        "期末目標價值", min_value=1_000.0, value=120_000.0, step=10_000.0, format="%.0f"
    )
    simulation_seed = simulation_value_controls[2].number_input(
        "Random seed", min_value=0, value=42, step=1
    )

    if "simulation_ready" not in st.session_state:
        st.session_state.simulation_ready = False
    if st.button("執行 Monte Carlo 模擬", type="primary", width="stretch"):
        st.session_state.simulation_ready = True

    if not st.session_state.simulation_ready:
        st.info("按下按鈕後，系統會產生相關資產報酬路徑，並彙整期末價值區間與虧損機率。")
    else:
        try:
            with st.spinner("正在產生相關報酬路徑…"):
                paths, simulated, simulation_weights = _cached_simulation(
                    returns,
                    weights,
                    simulation_strategy,
                    risk_free_rate,
                    max_weight,
                    int(simulation_years),
                    int(simulation_count),
                    float(simulation_initial),
                    int(simulation_seed),
                )
        except (OptimizationError, ValueError) as exc:
            st.error(f"Monte Carlo 模擬無法完成：{exc}")
        else:
            target_probability = float((paths.iloc[-1] >= simulation_target).mean())
            median_change = simulated["median"] / float(simulation_initial) - 1
            simulation_metrics = st.columns(4)
            simulation_metrics[0].metric("第 5 百分位", f"${simulated['percentile_05']:,.0f}")
            simulation_metrics[1].metric("中位數", f"${simulated['median']:,.0f}")
            simulation_metrics[2].metric("第 95 百分位", f"${simulated['percentile_95']:,.0f}")
            simulation_metrics[3].metric("期末虧損機率", f"{simulated['loss_probability']:.1%}")
            probability_columns = st.columns(2)
            probability_columns[0].metric(
                f"達到 ${simulation_target:,.0f} 的機率", f"{target_probability:.1%}"
            )
            probability_columns[1].metric("中位數相對本金", f"{median_change:+.1%}")
            if simulated["loss_probability"] >= 0.5:
                st.warning("在目前模型與設定下，超過一半的模擬路徑期末低於本金。這是風險訊號，不是確定預測。")
            else:
                st.info(
                    f"在目前模型與設定下，{simulated['loss_probability']:.1%} 的路徑期末低於本金；"
                    "此機率高度依賴歷史期間與分布假設。"
                )

            path_sample = paths.iloc[:, : min(80, paths.shape[1])].copy()
            path_sample.index = path_sample.index / 252
            path_figure = px.line(
                path_sample,
                labels={"trading_day": "年", "value": "投資組合價值", "variable": "路徑"},
            )
            path_figure.update_traces(line=dict(width=1), opacity=0.20, hoverinfo="skip")
            path_figure.update_layout(
                height=430, showlegend=False, margin=dict(l=10, r=10, t=20, b=10)
            )
            st.plotly_chart(polish_figure(path_figure), width="stretch")

            terminal_values = paths.iloc[-1].rename("期末價值").to_frame()
            histogram = px.histogram(terminal_values, x="期末價值", nbins=45, marginal="box")
            histogram.add_vline(x=simulation_initial, line_dash="dot", line_color="#F97316")
            histogram.add_vline(x=simulation_target, line_dash="dash", line_color="#22C55E")
            histogram.update_layout(
                height=390, margin=dict(l=10, r=10, t=20, b=10), showlegend=False
            )
            st.plotly_chart(polish_figure(histogram), width="stretch")
            st.markdown("**本次模擬權重**")
            st.dataframe(
                simulation_weights.rename("權重").to_frame().style.format("{:.2%}"),
                width="stretch",
            )
            st.warning("模型假設歷史平均、波動率與相關結構在未來維持不變，且未另外模擬制度轉折、流動性或肥尾風險。")

with data_tab:
    st.subheader("清理後價格資料")
    st.dataframe(prices.tail(20).style.format("{:.2f}"), width="stretch")
    quality_columns = st.columns(4)
    quality_columns[0].metric("缺失值", f"{int(prices.isna().sum().sum())}")
    quality_columns[1].metric("重複日期", f"{int(prices.index.duplicated().sum())}")
    quality_columns[2].metric("共同有效日", f"{len(prices):,}")
    quality_columns[3].metric("資產數量", f"{prices.shape[1]}")
    st.download_button(
        "下載目前價格資料 CSV",
        data=prices.to_csv(index_label="Date").encode("utf-8-sig"),
        file_name="portfolio_prices.csv",
        mime="text/csv",
    )

with methodology_tab:
    st.subheader("模型與指標定義")
    methodology = pd.DataFrame(
        [
            ("年化報酬率", "每日複利終值按 252 個交易日幾何年化", "衡量長期成長"),
            ("年化波動率", "日報酬樣本標準差 × √252", "衡量總風險"),
            ("Sharpe Ratio", "年化日頻超額報酬 ÷ 年化波動率", "總風險調整後報酬"),
            ("Sortino Ratio", "年化超額報酬 ÷ 年化下行偏差", "下行風險調整後報酬"),
            ("最大回撤", "資產價值相對歷史高點的最大跌幅", "衡量最嚴重歷史虧損"),
            ("Historical VaR", "歷史損失分布的指定分位數", "損失門檻"),
            ("Historical CVaR", "達到或超過 VaR 門檻的平均損失", "尾端損失嚴重程度"),
            ("風險貢獻", "wᵢ(Σw)ᵢ / σₚ", "辨識投資組合風險來源"),
            ("Minimum Variance", "在限制條件下最小化 wᵀΣw", "尋找最低估計波動率配置"),
            ("Maximum Sharpe", "在多個初始點中最大化 (E[Rₚ]−Rf)/σₚ", "尋找最高估計風險調整後報酬"),
            ("Risk Parity", "最小化各資產波動率貢獻與 1/N 的差距", "平衡風險來源"),
            ("效率前緣", "對不同目標報酬逐點求解最小變異數", "呈現有效風險報酬組合"),
            ("樣本外回測", "依時間切分，訓練期估計權重、測試期評估績效", "降低前視偏誤"),
            ("壓力測試", "檢查指定期間與最差 21 日複利報酬", "觀察極端時期損失"),
            ("Monte Carlo", "依歷史對數報酬平均與共變異數模擬相關路徑", "呈現模型下的未來價值分布"),
        ],
        columns=["指標", "本系統定義", "用途"],
    )
    st.dataframe(methodology, hide_index=True, width="stretch")
    st.info(
        f"目前假設：日頻資料、每年 252 個交易日、年化無風險利率 {risk_free_rate:.2%}、"
        f"Historical VaR/CVaR 信心水準 {confidence:.1%}、滾動視窗 {rolling_window} 日。"
        f"樣本外回測訓練比例 {training_ratio:.0%}、測試期採{rebalance_label}、交易成本 {transaction_cost_bps:.0f} bps。"
    )
    st.warning("歷史估計依賴樣本期間與資產選擇，不代表未來一定會出現相同報酬或風險。")

    roadmap = pd.DataFrame(
        [
            ("Phase 1", "資料、輸入流程、介面骨架", "已完成"),
            ("Phase 2", "績效、相關性、VaR、CVaR、風險貢獻", "已完成"),
            ("Phase 3", "最小變異數、最大 Sharpe、Risk Parity、效率前緣", "已完成"),
            ("Phase 4", "樣本外回測、壓力測試、Monte Carlo", "已完成"),
            ("Phase 5", "驗收、簡報、公開文件", "進行中（核心驗收通過）"),
        ],
        columns=["階段", "內容", "狀態"],
    )
    st.subheader("開發路線圖")
    st.dataframe(roadmap, hide_index=True, width="stretch")

