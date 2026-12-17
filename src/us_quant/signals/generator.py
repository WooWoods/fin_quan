"""Daily rebalance signal generator (outputs Markdown and JSON, no auto-orders)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from apilot.datafeed.bars import Bars
from apilot.factor.dsl import calculate_expressions

from us_quant.config import AppConfig
from us_quant.data.loader import to_instrument_id
from us_quant.factors.library import build_factor_expressions
from us_quant.strategies.multifactor import rank_latest_snapshot


@dataclass
class SignalReport:
    """Generated daily rebalance signal report."""

    as_of_date: datetime
    target_weights: dict[str, float]
    actions: list[dict[str, Any]]
    markdown_path: Path
    json_path: Path


def _load_current_holdings(holdings_path: Path) -> dict[str, float]:
    """Load current portfolio weights from YAML if present."""
    if not holdings_path.exists():
        return {}
    with holdings_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Holdings file {holdings_path} must map ticker -> weight")
    return {to_instrument_id(str(k)): float(v) for k, v in raw.items()}


def generate_daily_signal(bars: Bars, config: AppConfig) -> SignalReport:
    """Compute today's cross-sectional factor scores and rebalance signal files.

    Args:
        bars: Loaded ``apilot.Bars`` dataset.
        config: Validated ``AppConfig``.

    Returns:
        ``SignalReport`` containing target weights, trade diffs, and file paths.
    """
    factors = build_factor_expressions(
        weights=config.factors.weights,
        available_columns=set(bars.df.columns),
        fundamental_weights=config.factors.fundamental_weights,
    )
    df_with_factors = calculate_expressions(bars.df, factors)

    as_of_dt, target_weights, snap = rank_latest_snapshot(
        df_with_factors=df_with_factors,
        top_n=config.strategy.top_n,
        long_only=config.strategy.long_only,
        cash_buffer=config.strategy.cash_buffer,
        max_single_weight=config.strategy.max_single_weight,
    )

    current_holdings = _load_current_holdings(config.signals.holdings_path)
    min_diff = config.signals.min_trade_weight_diff

    snap_map = {
        row["instrument_id"]: row for row in snap.to_dicts()
    }
    all_iids = sorted(set(target_weights.keys()) | set(current_holdings.keys()))

    actions: list[dict[str, Any]] = []
    for iid in all_iids:
        cur_w = current_holdings.get(iid, 0.0)
        tgt_w = target_weights.get(iid, 0.0)
        diff = tgt_w - cur_w

        if abs(diff) < min_diff:
            action = "HOLD"
        elif cur_w == 0.0 and tgt_w > 0.0:
            action = "BUY"
        elif cur_w > 0.0 and tgt_w == 0.0:
            action = "SELL"
        elif diff > 0:
            action = "INCREASE"
        else:
            action = "DECREASE"

        row_info = snap_map.get(iid, {})
        actions.append(
            {
                "instrument_id": iid,
                "action": action,
                "current_weight": round(cur_w, 6),
                "target_weight": round(tgt_w, 6),
                "weight_diff": round(diff, 6),
                "close": row_info.get("close"),
                "composite_score": row_info.get("composite"),
            }
        )

    actions.sort(key=lambda x: (-x["target_weight"], x["instrument_id"]))

    date_str = as_of_dt.strftime("%Y-%m-%d")
    out_dir = config.signals.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{date_str}.md"
    json_path = out_dir / f"{date_str}.json"

    payload = {
        "as_of_date": date_str,
        "rebalance_freq": config.strategy.rebalance_freq,
        "top_n": config.strategy.top_n,
        "long_only": config.strategy.long_only,
        "cash_buffer": config.strategy.cash_buffer,
        "factors": [k for k in factors if k != "composite"],
        "target_weights": target_weights,
        "actions": actions,
    }
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    md_lines = [
        f"# Daily Rebalance Signal ({date_str})",
        "",
        f"- **Strategy**: Top {config.strategy.top_n} "
        f"({'Long-Only' if config.strategy.long_only else 'Long-Short'}), "
        f"Rebalance `{config.strategy.rebalance_freq}`",
        f"- **Active Factors**: `{', '.join(payload['factors'])}`",
        f"- **Holdings File**: `{config.signals.holdings_path}` "
        f"({'loaded' if current_holdings else 'not found / 100% cash'})",
        "",
        "## Target Portfolio & Actions",
        "",
        "| Instrument | Action | Current Wt | Target Wt | Diff | Close | Composite |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in actions:
        close_s = f"{item['close']:.2f}" if isinstance(item["close"], (int, float)) else "-"
        comp_s = (
            f"{item['composite_score']:.2f}"
            if isinstance(item["composite_score"], (int, float))
            else "-"
        )
        md_lines.append(
            f"| {item['instrument_id']} | **{item['action']}** | "
            f"{item['current_weight']:.2%} | {item['target_weight']:.2%} | "
            f"{item['weight_diff']:+.2%} | {close_s} | {comp_s} |"
        )

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return SignalReport(
        as_of_date=as_of_dt,
        target_weights=target_weights,
        actions=actions,
        markdown_path=md_path,
        json_path=json_path,
    )
