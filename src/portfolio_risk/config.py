"""Shared application configuration."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DATA_PATH = PROJECT_ROOT / "data" / "sample_prices.csv"
YFINANCE_CACHE_PATH = PROJECT_ROOT / ".cache" / "yfinance"

DEFAULT_TICKERS = ["SPY", "QQQ", "TLT", "GLD", "VNQ", "VEA"]

ASSET_LABELS = {
    "SPY": "美國大型股",
    "QQQ": "美國科技股",
    "TLT": "美國長期公債",
    "GLD": "黃金",
    "VNQ": "美國不動產",
    "VEA": "已開發市場股票",
}

