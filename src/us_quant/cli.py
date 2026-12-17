"""Command-line interface for us_quant."""

from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import polars as pl

from us_quant.backtest.runner import run_backtest
from us_quant.config import load_config
from us_quant.data.loader import (
    fetch_yfinance_us_data,
    load_bars_from_config,
)
from us_quant.factors.library import (
    build_factor_expressions,
    evaluate_factor_library,
    format_factor_eval_markdown,
)
from us_quant.signals.generator import generate_daily_signal


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="us-quant",
        description="US stock multi-factor quant CLI backed by apilot",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to YAML config (default: config/default.yaml)",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch", help="Download and cache US stock daily data via yfinance")
    sub.add_parser("factor-eval", help="Evaluate factor Rank IC and ICIR via apilot")
    sub.add_parser("backtest", help="Run backtest and save report")
    sub.add_parser("signal", help="Generate daily rebalance signal files")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = _build_parser().parse_args(argv)
    config = load_config(args.config)

    if args.command == "fetch":
        bars = fetch_yfinance_us_data(
            symbols=config.universe,
            start=config.data.start_date,
            end=config.data.end_date,
            cache_path=config.data.cache_path,
            include_fundamentals=True,
        )
        n_syms = bars.df.select(pl.col("instrument_id").n_unique()).item()
        print(
            f"Fetched {bars.df.height} rows across {n_syms} US stocks -> "
            f"{config.data.cache_path}"
        )
        return 0

    bars = load_bars_from_config(config)

    if args.command == "factor-eval":
        use_fund = config.data.source == "alphapilot"
        factors = build_factor_expressions(
            weights=config.factors.weights,
            available_columns=set(bars.df.columns),
            fundamental_weights=(
                config.factors.fundamental_weights if use_fund else None
            ),
        )
        start_dt = datetime.fromisoformat(config.backtest.start_date)
        end_dt = bars.df.select(pl.col("datetime").max()).item()
        results = evaluate_factor_library(bars, factors, start=start_dt, end=end_dt)
        print(format_factor_eval_markdown(results))
        return 0

    if args.command == "backtest":
        res = run_backtest(bars, config)
        for key in ("total_return", "annual_return", "max_drawdown", "sharpe_ratio"):
            print(f"{key:>14}: {res.stats.get(key)}")
        print(f"{'trades':>14}: {res.trades_count}")
        print(f"Report written to {res.report_path} and {res.equity_csv_path}")
        return 0

    if args.command == "signal":
        report = generate_daily_signal(bars, config)
        print(
            f"Signal as of {report.as_of_date.strftime('%Y-%m-%d')} "
            f"({len(report.target_weights)} target positions):"
        )
        for item in report.actions:
            print(
                f"  {item['instrument_id']:<16} {item['action']:<8} "
                f"cur={item['current_weight']:.2%} -> tgt={item['target_weight']:.2%}"
            )
        print(f"Saved: {report.markdown_path}, {report.json_path}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
