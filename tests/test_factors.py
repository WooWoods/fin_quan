"""Tests for factor expression building and apilot IC evaluation."""

from datetime import datetime, timedelta

import numpy as np
import polars as pl
from apilot.datafeed.bars import Bars
from apilot.factor.dsl import calculate_expressions

from us_quant.factors.library import (
    build_factor_expressions,
    evaluate_factor_library,
    format_factor_eval_markdown,
)


def _synthetic_bars(n_stocks: int = 12, n_days: int = 180) -> Bars:
    rng = np.random.default_rng(42)
    start = datetime(2024, 1, 1)
    rows = []
    for s in range(n_stocks):
        iid = f"STK{s:02d}-USD-STOCK"
        price = 50.0 + s * 2.0
        for d in range(n_days):
            dt = start + timedelta(days=d)
            ret = 0.0005 * (s - n_stocks / 2) + rng.normal(0.0, 0.01)
            price = max(1.0, price * (1.0 + ret))
            rows.append(
                {
                    "datetime": dt,
                    "instrument_id": iid,
                    "open": price * 0.995,
                    "high": price * 1.01,
                    "low": price * 0.99,
                    "close": price,
                    "volume": float(100_000 + d * 100 + s * 1000),
                    "funding_rate": None,
                    "binance_funding_rate": None,
                }
            )
    df = pl.DataFrame(rows)
    iids = df["instrument_id"].unique().to_list()
    return Bars(df, delisted_at={}, leverage={iid: 1 for iid in iids})


def test_build_and_evaluate_factors() -> None:
    bars = _synthetic_bars()
    factors = build_factor_expressions(
        weights={"mom_20": 0.5, "rev_5": 0.3, "low_vol_20": 0.2},
        available_columns=set(bars.df.columns),
        fundamental_weights={"val_ep": 0.2},  # absent in bars -> ignored cleanly
    )
    assert "composite" in factors
    assert "val_ep" not in factors

    calculated = calculate_expressions(bars.df, factors)
    assert "composite" in calculated.columns

    results = evaluate_factor_library(
        bars=bars,
        factors=factors,
        start=datetime(2024, 2, 15),
        end=datetime(2024, 6, 15),
        periods=(5, 10),
    )
    assert len(results) == len(factors)
    md = format_factor_eval_markdown(results)
    assert "composite" in md
