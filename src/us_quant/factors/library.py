"""US stock multi-factor library and IC evaluation backed by apilot."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any, Optional

from apilot.constant import Interval
from apilot.datafeed.bars import Bars
from apilot.factor.analysis import FactorTestFailure, evaluate_factors

# All lookbacks <= 180 bars (well within apilot's 366-bar live/backtest limit)
PRICE_VOLUME_FACTORS: dict[str, str] = {
    "mom_20": "close / delay(close, 20) - 1",
    "mom_60": "close / delay(close, 60) - 1",
    "mom_120_20": "delay(close, 20) / delay(close, 120) - 1",
    "mom_180_20": "delay(close, 20) / delay(close, 180) - 1",
    "rev_5": "-(close / delay(close, 5) - 1)",
    "low_vol_20": "-std(close / delay(close, 1) - 1, 20)",
    "vol_trend_20": "mean(volume, 5) / mean(volume, 20) - 1",
}

FUNDAMENTAL_FACTORS: dict[str, str] = {
    "val_ep": "1 / pe_ratio",
    "val_bp": "1 / pb_ratio",
    "qual_roe": "roe",
    "roe_quality": "net_income_ttm / stockholders_equity",
    "eps_surp": "eps_surprise",
}

_FUNDAMENTAL_REQUIRED_COLS: dict[str, str] = {
    "val_ep": "pe_ratio",
    "val_bp": "pb_ratio",
    "qual_roe": "roe",
    "roe_quality": "stockholders_equity",
    "eps_surp": "eps_surprise",
}


def build_factor_expressions(
    weights: dict[str, float],
    available_columns: set[str],
    fundamental_weights: Optional[dict[str, float]] = None,
) -> dict[str, str]:
    """Build active factor expressions and a weighted ``composite`` rank expression.

    Args:
        weights: Price/volume factor weights keyed by factor name.
        available_columns: Columns present in the market DataFrame.
        fundamental_weights: Optional fundamental factor weights (included only
            when their required columns exist in ``available_columns``).

    Returns:
        Mapping from factor name to apilot DSL expression, including ``composite``.
    """
    selected: dict[str, str] = {}
    active_weights: dict[str, float] = {}

    for name, weight in weights.items():
        if weight == 0 or name not in PRICE_VOLUME_FACTORS:
            continue
        selected[name] = PRICE_VOLUME_FACTORS[name]
        active_weights[name] = float(weight)

    if fundamental_weights:
        for name, weight in fundamental_weights.items():
            if weight == 0 or name not in FUNDAMENTAL_FACTORS:
                continue
            req_col = _FUNDAMENTAL_REQUIRED_COLS[name]
            if req_col in available_columns:
                selected[name] = FUNDAMENTAL_FACTORS[name]
                active_weights[name] = float(weight)

    if not selected:
        raise ValueError("No active factors could be constructed from config and data.")

    total_w = sum(abs(w) for w in active_weights.values())
    terms = [
        f"({w / total_w:.6f}) * rank_cs({selected[name]})"
        for name, w in active_weights.items()
    ]
    selected["composite"] = " + ".join(terms)
    return selected


def evaluate_factor_library(
    bars: Bars,
    factors: dict[str, str],
    start: datetime,
    end: datetime,
    periods: Sequence[int] = (5, 10, 20),
) -> list[dict[str, Any]]:
    """Evaluate factor Rank IC, ICIR, and Pearson IC using ``apilot.evaluate_factors``.

    Args:
        bars: Loaded ``apilot.Bars`` instance.
        factors: Factor name to DSL expression mapping.
        start: Evaluation start datetime.
        end: Evaluation end datetime.
        periods: Forward return horizons in bars.

    Returns:
        List of summarized factor evaluation dictionaries.
    """
    raw_results = evaluate_factors(
        bars.df,
        factors,
        start=start,
        end=end,
        interval=Interval.DAILY,
        periods=list(periods),
    )

    summaries: list[dict[str, Any]] = []
    for item in raw_results:
        if isinstance(item, FactorTestFailure):
            summaries.append(
                {
                    "name": item.name,
                    "expression": item.expression,
                    "error": item.error,
                    "rank_ic": {},
                    "pearson_ic": {},
                }
            )
            continue

        summaries.append(
            {
                "name": item.name,
                "expression": item.expression,
                "error": None,
                "periods": item.periods,
                "rank_ic": item.rank_ic,
                "pearson_ic": item.pearson_ic,
            }
        )
    return summaries


def format_factor_eval_markdown(results: list[dict[str, Any]]) -> str:
    """Format factor evaluation summaries as a Markdown table."""
    if not results:
        return "No factor evaluation results."

    first_ok = next((r for r in results if not r.get("error")), None)
    labels = (
        [str(p["label"]) for p in first_ok.get("periods", [])]
        if first_ok and first_ok.get("periods")
        else ["5d", "10d", "20d"]
    )

    header_cols = ["Factor"]
    for lbl in labels:
        header_cols.extend([f"RankIC({lbl})", f"ICIR({lbl})"])
    header_cols.append("Status")

    lines = [
        "| " + " | ".join(header_cols) + " |",
        "| " + " | ".join(["---"] * len(header_cols)) + " |",
    ]

    for r in results:
        if r.get("error"):
            row = [r["name"]] + ["-"] * (len(labels) * 2) + [f"ERR: {r['error']}"]
        else:
            row = [r["name"]]
            for lbl in labels:
                stats = r["rank_ic"].get(lbl, {})
                ic_val = stats.get("mean")
                ir_val = stats.get("ir")
                row.append(f"{ic_val:.4f}" if ic_val is not None else "-")
                row.append(f"{ir_val:.3f}" if ir_val is not None else "-")
            row.append("OK")
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)
