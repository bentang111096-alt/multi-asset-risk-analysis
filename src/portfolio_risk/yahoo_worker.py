"""Isolated Yahoo Finance downloader used by the parent process watchdog."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yfinance as yf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--runtime-cache", required=True)
    parser.add_argument("--request-timeout", type=float, default=10.0)
    args = parser.parse_args()

    tickers = json.loads(args.tickers)
    runtime_cache = Path(args.runtime_cache)
    runtime_cache.mkdir(parents=True, exist_ok=True)
    yf.set_tz_cache_location(str(runtime_cache))

    raw = yf.download(
        tickers,
        start=args.start,
        end=args.end,
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=min(4, len(tickers)),
        timeout=args.request_timeout,
    )

    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" not in raw.columns.get_level_values(0):
            raise RuntimeError("下載結果沒有調整後收盤價欄位。")
        prices = raw["Close"]
    elif "Close" in raw.columns:
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})
    else:
        raise RuntimeError("下載結果沒有收盤價欄位。")

    prices.to_csv(args.output, index_label="Date")


if __name__ == "__main__":
    main()
