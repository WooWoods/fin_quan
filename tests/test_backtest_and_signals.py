"""End-to-end tests for backtest runner and daily signal generator."""

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from apilot.datafeed.bars import Bars

from us_quant.backtest.runner import run_backtest
from us_quant.config import AppConfig, BacktestConfig, DataConfig, FactorConfig, SignalConfig, StrategyConfig
from us_quant.signals.generator import generate_daily_signal


def _synthetic_bars(n_stocks: int = 12, n_days: int = 220) -> Bars:
    rng = np.random.default_rng(7)
    start = datetime(2024, 1, 1)
    rows = []
    for s in range(n_stocks):
        iid = f"SYM{s:02d}-USD-STOCK"
        price = 100.0
        for d in range(n_days):
            dt = start + timedelta(days=d)
            ret = 0.0004 * (s + 1) + rng.normal(0.0, 0.012)
            price = max(1.0, price * (1.0 + ret))
            rows.append(
                {
                    "datetime": dt,
                    "instrument_id": iid,
                    "open": price * 0.998,
                    "high": price * 1.008,
                    "low": price * 0.992,
                    "close": price,
                    "volume": float(500_000 + rng.integers(0, 50_000)),
                    "funding_rate": None,
                    "binance_funding_rate": None,
                }
            )
    df = pl.DataFrame(rows)
    iids = df["instrument_id"].unique().to_list()
    return Bars(df, delisted_at={}, leverage={iid: 1 for iid in iids})


def test_backtest_and_signal_generation(tmp_path: Path) -> None:
    bars = _synthetic_bars()
    holdings_path = tmp_path / "holdings.yaml"
    holdings_path.write_text("SYM00-USD-STOCK: 0.20\n", encoding="utf-8")

    cfg = AppConfig(
        universe=[f"SYM{i:02d}" for i in range(12)],
        data=DataConfig(source="yfinance", cache_path=tmp_path / "cache.parquet"),
        factors=FactorConfig(
            weights={"mom_20": 0.6, "low_vol_20": 0.4},
            fundamental_weights={},
        ),
        strategy=StrategyConfig(
            top_n=4,
            rebalance_freq="monthly",
            long_only=True,
            cash_buffer=0.04,
            max_single_weight=0.30,
        ),
        backtest=BacktestConfig(
            start_date="2024-03-01",
            friction_rate=0.0005,
            output_dir=tmp_path / "backtests",
        ),
        signals=SignalConfig(
            holdings_path=holdings_path,
            min_trade_weight_diff=0.01,
            output_dir=tmp_path / "signals",
        ),
    )

    bt = run_backtest(bars, cfg)
    assert bt.trades_count > 0
    assert bt.report_path.exists()
    assert bt.equity_csv_path.exists()
    assert "sharpe_ratio" in bt.stats

    sig = generate_daily_signal(bars, cfg)
    assert len(sig.target_weights) == 4
    assert sig.markdown_path.exists()
    assert sig.json_path.exists()
    actions_by_iid = {a["instrument_id"]: a["action"] for a in sig.actions}
    assert "SYM00-USD-STOCK" in actions_by_iid
