"""Market-data loading and cleaning utilities."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd


class DataLoadError(RuntimeError):
    """Raised when price data cannot be loaded or validated."""


def normalize_tickers(tickers: str | Iterable[str]) -> list[str]:
    """Return unique, uppercase ticker symbols while preserving input order."""
    if isinstance(tickers, str):
        raw = tickers.replace("，", ",").split(",")
    else:
        raw = list(tickers)

    normalized: list[str] = []
    for value in raw:
        ticker = str(value).strip().upper()
        if ticker and ticker not in normalized:
            normalized.append(ticker)
    if len(normalized) < 2:
        raise ValueError("請至少輸入兩個不同的資產代號。")
    return normalized


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Validate and align a wide price table indexed by date."""
    if prices.empty:
        raise DataLoadError("價格資料為空。")

    cleaned = prices.copy()
    cleaned.index = pd.to_datetime(cleaned.index, errors="coerce")
    cleaned = cleaned.loc[~cleaned.index.isna()]
    cleaned = cleaned.loc[~cleaned.index.duplicated(keep="last")].sort_index()
    cleaned.columns = [str(column).strip().upper() for column in cleaned.columns]
    cleaned = cleaned.apply(pd.to_numeric, errors="coerce")
    cleaned = cleaned.dropna(axis=1, how="all").ffill().dropna(axis=0, how="any")
    cleaned = cleaned.loc[:, ~cleaned.columns.duplicated()]

    if cleaned.shape[0] < 2 or cleaned.shape[1] < 2:
        raise DataLoadError("清理後資料不足，至少需要兩個日期與兩項資產。")
    if (cleaned <= 0).any().any():
        raise DataLoadError("價格資料必須全部大於零。")
    return cleaned


def load_offline_prices(
    path: str | Path,
    tickers: Iterable[str],
    start: object | None = None,
    end: object | None = None,
) -> pd.DataFrame:
    """Load aligned adjusted prices from a local CSV file."""
    source = Path(path)
    if not source.exists():
        raise DataLoadError(f"找不到離線資料：{source}")

    requested = normalize_tickers(tickers)
    raw = pd.read_csv(source, index_col="Date", parse_dates=["Date"])
    missing = [ticker for ticker in requested if ticker not in raw.columns]
    if missing:
        raise DataLoadError(f"離線資料缺少：{', '.join(missing)}")

    prices = raw.loc[:, requested]
    if start is not None:
        prices = prices.loc[prices.index >= pd.Timestamp(start)]
    if end is not None:
        prices = prices.loc[prices.index <= pd.Timestamp(end)]
    return clean_prices(prices)


def download_prices(
    tickers: Iterable[str],
    start: object,
    end: object,
    cache_path: str | Path | None = None,
) -> pd.DataFrame:
    """Download auto-adjusted daily close prices from Yahoo Finance."""
    requested = normalize_tickers(tickers)
    try:
        import yfinance as yf
    except ImportError as exc:
        raise DataLoadError("尚未安裝 yfinance，請改用離線資料模式。") from exc

    if cache_path is not None:
        project_cache = Path(cache_path)
        project_cache.mkdir(parents=True, exist_ok=True)
        yf.set_tz_cache_location(str(project_cache))

    try:
        raw = yf.download(
            requested,
            start=pd.Timestamp(start).date(),
            end=(pd.Timestamp(end) + pd.Timedelta(days=1)).date(),
            auto_adjust=True,
            progress=False,
            group_by="column",
            threads=True,
        )
    except Exception as exc:
        raise DataLoadError(f"Yahoo Finance 下載失敗：{exc}") from exc

    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" not in raw.columns.get_level_values(0):
            raise DataLoadError("下載結果沒有調整後收盤價欄位。")
        prices = raw["Close"]
    elif "Close" in raw.columns:
        prices = raw[["Close"]].rename(columns={"Close": requested[0]})
    else:
        raise DataLoadError("下載結果沒有收盤價欄位。")

    missing = [ticker for ticker in requested if ticker not in prices.columns]
    if missing:
        raise DataLoadError(f"無法取得：{', '.join(missing)}")
    return clean_prices(prices.loc[:, requested])


def calculate_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Calculate simple daily asset returns."""
    returns = clean_prices(prices).pct_change(fill_method=None).dropna(how="any")
    if returns.empty:
        raise DataLoadError("有效報酬率觀測值不足。")
    return returns

