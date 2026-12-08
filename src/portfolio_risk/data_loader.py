"""Market-data loading and cleaning utilities."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from datetime import timedelta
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
    *,
    total_timeout: float = 45.0,
    request_timeout: float = 10.0,
) -> pd.DataFrame:
    """Download Yahoo prices in a killable subprocess with a persistent cache."""
    requested = normalize_tickers(tickers)
    start_date = pd.Timestamp(start).date()
    end_date = (pd.Timestamp(end) + timedelta(days=1)).date()
    project_cache = Path(cache_path) if cache_path is not None else None
    cache_file: Path | None = None
    if project_cache is not None:
        cache_key = hashlib.sha256(
            json.dumps(
                {"tickers": requested, "start": str(start_date), "end": str(end_date)},
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:20]
        cache_file = project_cache / "prices" / f"{cache_key}.csv"
        if cache_file.exists():
            try:
                cached = pd.read_csv(cache_file, index_col="Date", parse_dates=["Date"])
                missing = [ticker for ticker in requested if ticker not in cached.columns]
                if not missing:
                    return clean_prices(cached.loc[:, requested])
            except (OSError, ValueError, pd.errors.ParserError):
                pass

    worker_path = Path(__file__).with_name("yahoo_worker.py")
    runtime_cache = (
        project_cache / "runtime" / f"process-{os.getpid()}"
        if project_cache is not None
        else Path(tempfile.gettempdir()) / "portfolio-risk-yfinance"
    )
    try:
        with tempfile.TemporaryDirectory(prefix="portfolio-yahoo-") as temporary_directory:
            output_path = Path(temporary_directory) / "prices.csv"
            completed = subprocess.run(
                [
                    sys.executable,
                    str(worker_path),
                    "--tickers",
                    json.dumps(requested),
                    "--start",
                    str(start_date),
                    "--end",
                    str(end_date),
                    "--output",
                    str(output_path),
                    "--runtime-cache",
                    str(runtime_cache),
                    "--request-timeout",
                    str(request_timeout),
                ],
                capture_output=True,
                text=True,
                timeout=total_timeout,
                check=False,
            )
            if completed.returncode != 0:
                detail = completed.stderr.strip().splitlines()
                message = detail[-1] if detail else "未知錯誤"
                raise DataLoadError(f"Yahoo Finance 下載失敗：{message}")
            if not output_path.exists():
                raise DataLoadError("Yahoo Finance 下載程序沒有產生價格資料。")
            prices = pd.read_csv(output_path, index_col="Date", parse_dates=["Date"])
    except subprocess.TimeoutExpired as exc:
        raise DataLoadError(
            f"Yahoo Finance 超過 {total_timeout:.0f} 秒仍未完成，已停止下載；請稍後重試或使用離線示範。"
        ) from exc
    except Exception as exc:
        if isinstance(exc, DataLoadError):
            raise
        raise DataLoadError(f"Yahoo Finance 下載失敗：{exc}") from exc

    missing = [ticker for ticker in requested if ticker not in prices.columns]
    if missing:
        raise DataLoadError(f"無法取得：{', '.join(missing)}")
    cleaned = clean_prices(prices.loc[:, requested])
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(cache_file, index_label="Date")
    return cleaned


def calculate_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Calculate simple daily asset returns."""
    returns = clean_prices(prices).pct_change(fill_method=None).dropna(how="any")
    if returns.empty:
        raise DataLoadError("有效報酬率觀測值不足。")
    return returns

