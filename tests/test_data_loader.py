from __future__ import annotations

import subprocess

import pandas as pd
import pytest

from portfolio_risk.data_loader import (
    DataLoadError,
    calculate_returns,
    clean_prices,
    download_prices,
    normalize_tickers,
)


def test_normalize_tickers_preserves_order_and_removes_duplicates() -> None:
    assert normalize_tickers(" spy, QQQ，spy, tlt ") == ["SPY", "QQQ", "TLT"]


def test_normalize_tickers_requires_two_assets() -> None:
    with pytest.raises(ValueError, match="至少輸入兩個"):
        normalize_tickers("SPY")


def test_clean_prices_sorts_deduplicates_and_aligns() -> None:
    raw = pd.DataFrame(
        {"spy": [101, 100, 102], "tlt": [91, 90, None]},
        index=["2024-01-03", "2024-01-02", "2024-01-03"],
    )
    cleaned = clean_prices(raw)
    assert list(cleaned.columns) == ["SPY", "TLT"]
    assert cleaned.index.is_monotonic_increasing
    assert not cleaned.index.duplicated().any()
    assert not cleaned.isna().any().any()


def test_clean_prices_rejects_non_positive_values() -> None:
    raw = pd.DataFrame({"SPY": [100, 0], "TLT": [90, 91]}, index=pd.date_range("2024-01-01", periods=2))
    with pytest.raises(DataLoadError, match="大於零"):
        clean_prices(raw)


def test_calculate_returns_uses_simple_returns() -> None:
    prices = pd.DataFrame(
        {"SPY": [100.0, 110.0, 99.0], "TLT": [100.0, 100.0, 105.0]},
        index=pd.date_range("2024-01-01", periods=3),
    )
    returns = calculate_returns(prices)
    assert returns.iloc[0]["SPY"] == pytest.approx(0.10)
    assert returns.iloc[1]["SPY"] == pytest.approx(-0.10)
    assert returns.iloc[1]["TLT"] == pytest.approx(0.05)


def test_download_prices_stops_after_total_timeout(monkeypatch, tmp_path) -> None:
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", timeout)

    with pytest.raises(DataLoadError, match="超過 12 秒"):
        download_prices(
            ["SPY", "TLT"],
            "2024-01-01",
            "2024-02-01",
            cache_path=tmp_path,
            total_timeout=12,
        )


def test_download_prices_reuses_persistent_price_cache(monkeypatch, tmp_path) -> None:
    calls = 0

    def successful_download(command, **kwargs):
        nonlocal calls
        calls += 1
        output_path = command[command.index("--output") + 1]
        pd.DataFrame(
            {"SPY": [100.0, 101.0], "TLT": [90.0, 91.0]},
            index=pd.date_range("2024-01-02", periods=2, name="Date"),
        ).to_csv(output_path)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", successful_download)

    first = download_prices(
        ["SPY", "TLT"], "2024-01-01", "2024-02-01", cache_path=tmp_path
    )
    second = download_prices(
        ["SPY", "TLT"], "2024-01-01", "2024-02-01", cache_path=tmp_path
    )

    pd.testing.assert_frame_equal(first, second, check_freq=False)
    assert calls == 1

