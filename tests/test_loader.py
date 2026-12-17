"""Tests for US stock data loading, split adjustment, and AlphaPilot format."""

from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

from us_quant.data.loader import (
    apply_split_adjustments,
    load_alphapilot_us_data,
    to_instrument_id,
)


def test_to_instrument_id() -> None:
    assert to_instrument_id("aapl") == "AAPL-USD-STOCK"
    assert to_instrument_id("MSFT-USD-STOCK") == "MSFT-USD-STOCK"


def test_apply_split_adjustments() -> None:
    df = pl.DataFrame(
        {
            "datetime": [datetime(2024, 6, 6), datetime(2024, 6, 7), datetime(2024, 6, 10)],
            "instrument_id": ["NVDA-USD-STOCK"] * 3,
            "open": [1200.0, 1200.0, 120.0],
            "high": [1220.0, 1210.0, 122.0],
            "low": [1190.0, 1180.0, 119.0],
            "close": [1200.0, 1200.0, 120.0],
            "volume": [100.0, 100.0, 1000.0],
        }
    )
    splits = pl.DataFrame(
        {
            "datetime": [datetime(2024, 6, 10)],
            "coin": ["NVDA"],
            "ratio": [10.0],
        }
    )
    adjusted = apply_split_adjustments(df, splits).sort("datetime")
    assert adjusted["close"].to_list() == [120.0, 120.0, 120.0]
    assert adjusted["volume"].to_list() == [1000.0, 1000.0, 1000.0]


def test_load_alphapilot_us_data_delisting_and_fundamentals(tmp_path: Path) -> None:
    bars_dir = tmp_path / "bars"
    bars_dir.mkdir()
    base = datetime(2024, 1, 1)
    rows = []
    for i in range(40):
        dt = base + timedelta(days=i)
        rows.append(
            {
                "datetime": dt,
                "coin": "AAPL",
                "open": 100.0 + i,
                "high": 101.0 + i,
                "low": 99.0 + i,
                "close": 100.0 + i,
                "volume": 1000.0,
            }
        )
        if i < 15:
            rows.append(
                {
                    "datetime": dt,
                    "coin": "DELISTED",
                    "open": 50.0,
                    "high": 51.0,
                    "low": 49.0,
                    "close": 50.0,
                    "volume": 500.0,
                }
            )
    pl.DataFrame(rows).write_parquet(bars_dir / "us.parquet")

    fund_path = tmp_path / "fundamentals.parquet"
    pl.DataFrame(
        {
            "datetime": [datetime(2024, 1, 1), datetime(2024, 1, 15)],
            "coin": ["AAPL", "AAPL"],
            "pe_ratio": [25.0, 28.0],
            "pb_ratio": [10.0, 11.0],
            "roe": [0.35, 0.36],
        }
    ).write_parquet(fund_path)

    bars = load_alphapilot_us_data(bars_dir=bars_dir, fundamentals_path=fund_path)
    assert "DELISTED-USD-STOCK" in bars.delisted_at
    assert "AAPL-USD-STOCK" not in bars.delisted_at
    assert "pe_ratio" in bars.df.columns
    # Before Jan 15, pe_ratio must be 25.0 (no look-ahead)
    jan10 = bars.df.filter(
        (pl.col("instrument_id") == "AAPL-USD-STOCK")
        & (pl.col("datetime") == datetime(2024, 1, 10))
    )
    assert jan10["pe_ratio"].item() == 25.0
