"""Generate deterministic synthetic prices for offline demos and tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_prices.csv"
TICKERS = ["SPY", "QQQ", "TLT", "GLD", "VNQ", "VEA"]


def main() -> None:
    rng = np.random.default_rng(20261124)
    dates = pd.bdate_range("2024-01-02", "2026-11-20")
    annual_returns = np.array([0.11, 0.14, 0.035, 0.065, 0.075, 0.08])
    annual_volatility = np.array([0.18, 0.24, 0.13, 0.16, 0.21, 0.19])
    correlation = np.array(
        [
            [1.00, 0.88, -0.18, 0.05, 0.68, 0.76],
            [0.88, 1.00, -0.22, 0.02, 0.62, 0.69],
            [-0.18, -0.22, 1.00, 0.18, -0.10, -0.14],
            [0.05, 0.02, 0.18, 1.00, 0.04, 0.08],
            [0.68, 0.62, -0.10, 0.04, 1.00, 0.57],
            [0.76, 0.69, -0.14, 0.08, 0.57, 1.00],
        ]
    )
    covariance = np.outer(annual_volatility, annual_volatility) * correlation / 252
    daily_mean = annual_returns / 252
    simulated_returns = rng.multivariate_normal(daily_mean, covariance, len(dates))
    prices = 100 * np.cumprod(1 + simulated_returns, axis=0)
    frame = pd.DataFrame(prices, index=dates, columns=TICKERS)
    frame.index.name = "Date"
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.round(4).to_csv(OUTPUT_PATH)
    print(f"Wrote {len(frame)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

