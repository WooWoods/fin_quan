"""Backtest runner using apilot MarketGrid and BacktestEngine."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl
from apilot.constant import Interval
from apilot.datafeed.bars import Bars
from apilot.strategies.backtest import BacktestEngine
from apilot.strategies.engine import MarketGrid

from us_quant.config import AppConfig
from us_quant.factors.library import build_factor_expressions
from us_quant.strategies.multifactor import (
    build_multifactor_strategy,
    compute_rebalance_dates,
)


@dataclass
class BacktestResult:
    """Summary outputs from a completed backtest."""

    stats: dict[str, Any]
    trades_count: int
    daily_df: pl.DataFrame
    report_path: Path
    equity_csv_path: Path
    factors_used: dict[str, str]


def run_backtest(bars: Bars, config: AppConfig) -> BacktestResult:
    """Run a US stock multi-factor backtest and write report artifacts.

    Args:
        bars: Loaded ``apilot.Bars`` dataset.
        config: Validated ``AppConfig``.

    Returns:
        ``BacktestResult`` with performance metrics and output file paths.
    """
    use_fundamentals = config.data.source == "alphapilot"
    factors = build_factor_expressions(
        weights=config.factors.weights,
        available_columns=set(bars.df.columns),
        fundamental_weights=(
            config.factors.fundamental_weights if use_fundamentals else None
        ),
    )

    all_dts = bars.df.select(pl.col("datetime").unique().sort()).to_series().to_list()
    rebalance_dates = compute_rebalance_dates(
        all_dts, freq=config.strategy.rebalance_freq
    )

    strategy_cls = build_multifactor_strategy(
        factors=factors,
        rebalance_dates=rebalance_dates,
        top_n=config.strategy.top_n,
        long_only=config.strategy.long_only,
        cash_buffer=config.strategy.cash_buffer,
        max_single_weight=config.strategy.max_single_weight,
    )

    instruments = sorted(
        bars.df.select(pl.col("instrument_id").unique()).to_series().to_list()
    )
    grid = MarketGrid(bars, instruments, Interval.DAILY, strategy_cls.factors)

    start_dt = datetime.fromisoformat(config.backtest.start_date)
    engine = BacktestEngine(
        grid,
        strategy_cls,
        start=start_dt,
        friction_rate=config.backtest.friction_rate,
    )
    engine.run()

    out_dir = config.backtest.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    equity_csv_path = out_dir / "latest_equity.csv"
    report_path = out_dir / "latest_report.md"

    engine.daily_df.write_csv(equity_csv_path)

    stats = dict(engine.stats)
    trades_count = len(engine.trades)
    tail_rows = engine.daily_df.tail(5).to_dicts()

    report_lines = [
        "# US Stock Multi-Factor Backtest Report",
        "",
        f"- **Data Source**: `{config.data.source}` ({len(instruments)} instruments)",
        f"- **Backtest Start**: `{config.backtest.start_date}`",
        f"- **Rebalance**: `{config.strategy.rebalance_freq}`, Top `{config.strategy.top_n}`, "
        f"{'Long-Only' if config.strategy.long_only else 'Long-Short'}",
        f"- **Friction Rate**: `{config.backtest.friction_rate}`",
        f"- **Active Factors**: `{', '.join(k for k in factors if k != 'composite')}`",
        "",
        "## Performance Summary",
        "",
        "| Metric | Value |",
        "| --- | --- |",
    ]
    for key in (
        "total_return",
        "annual_return",
        "max_drawdown",
        "sharpe_ratio",
    ):
        val = stats.get(key)
        fmt_val = f"{val:.4f}" if isinstance(val, (int, float)) else str(val)
        report_lines.append(f"| `{key}` | {fmt_val} |")
    report_lines.append(f"| `trades` | {trades_count} |")
    report_lines.extend(["", "## Recent Daily Equity (Tail 5)", ""])

    if tail_rows:
        cols = list(tail_rows[0].keys())
        report_lines.append("| " + " | ".join(cols) + " |")
        report_lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
        for row in tail_rows:
            vals = [
                f"{row[c]:.4f}" if isinstance(row[c], float) else str(row[c])
                for c in cols
            ]
            report_lines.append("| " + " | ".join(vals) + " |")

    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    return BacktestResult(
        stats=stats,
        trades_count=trades_count,
        daily_df=engine.daily_df,
        report_path=report_path,
        equity_csv_path=equity_csv_path,
        factors_used=factors,
    )
