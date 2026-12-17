"""Cross-sectional multi-factor strategy built on apilot.Strategy."""

from __future__ import annotations

import math
from datetime import datetime
from typing import ClassVar

import polars as pl
from apilot import BarData, Strategy


def compute_rebalance_dates(
    datetimes: list[datetime], freq: str = "monthly"
) -> frozenset[datetime]:
    """Select the first trading day of each rebalance period.

    Args:
        datetimes: Sorted or unsorted trading datetimes.
        freq: ``"monthly"`` or ``"weekly"``.

    Returns:
        Frozen set of rebalance datetimes.
    """
    seen: set[tuple[int, int]] = set()
    selected: list[datetime] = []

    for dt in sorted(set(datetimes)):
        if freq == "weekly":
            iso = dt.isocalendar()
            key = (iso.year, iso.week)
        elif freq == "monthly":
            key = (dt.year, dt.month)
        else:
            raise ValueError(f"Unsupported rebalance frequency: {freq!r}")

        if key not in seen:
            seen.add(key)
            selected.append(dt)

    return frozenset(selected)


def _assign_weights(
    ranked_iids: list[str],
    top_n: int,
    long_only: bool,
    cash_buffer: float,
    max_single_weight: float,
) -> dict[str, float]:
    """Assign portfolio target weights from a descending ranked list of symbols."""
    if not ranked_iids:
        return {}

    if long_only:
        picks = ranked_iids[:top_n]
        w = min((1.0 - cash_buffer) / len(picks), max_single_weight)
        return {iid: round(w, 6) for iid in picks}

    n_side = min(top_n, len(ranked_iids) // 2)
    if n_side == 0:
        return {}
    long_picks = ranked_iids[:n_side]
    short_picks = ranked_iids[-n_side:]
    w_long = min((0.5 * (1.0 - cash_buffer)) / n_side, max_single_weight)
    w_short = -min((0.5 * (1.0 - cash_buffer)) / n_side, max_single_weight)
    weights = {iid: round(w_long, 6) for iid in long_picks}
    for iid in short_picks:
        weights[iid] = round(w_short, 6)
    return weights


def rank_latest_snapshot(
    df_with_factors: pl.DataFrame,
    top_n: int = 10,
    long_only: bool = True,
    cash_buffer: float = 0.02,
    max_single_weight: float = 0.15,
) -> tuple[datetime, dict[str, float], pl.DataFrame]:
    """Rank the latest trading date cross-section by ``composite`` score.

    Args:
        df_with_factors: DataFrame containing ``datetime``, ``instrument_id``,
            ``close``, and ``composite`` columns.
        top_n: Number of top-ranked instruments to hold.
        long_only: Long-only vs. long-short portfolio.
        cash_buffer: Fraction of equity kept in cash.
        max_single_weight: Maximum absolute weight per position.

    Returns:
        Tuple of ``(latest_datetime, target_weights, ranked_snapshot_df)``.
    """
    latest_dt: datetime = df_with_factors.select(pl.col("datetime").max()).item()
    snap = (
        df_with_factors.filter(pl.col("datetime") == latest_dt)
        .filter(pl.col("composite").is_not_null() & pl.col("composite").is_finite())
        .sort("composite", descending=True)
    )
    ranked_iids = snap["instrument_id"].to_list()
    target_weights = _assign_weights(
        ranked_iids=ranked_iids,
        top_n=top_n,
        long_only=long_only,
        cash_buffer=cash_buffer,
        max_single_weight=max_single_weight,
    )
    return latest_dt, target_weights, snap


def build_multifactor_strategy(
    factors: dict[str, str],
    rebalance_dates: frozenset[datetime],
    top_n: int = 10,
    long_only: bool = True,
    cash_buffer: float = 0.02,
    max_single_weight: float = 0.15,
) -> type[Strategy]:
    """Construct a stateless ``apilot.Strategy`` subclass for backtesting.

    Note:
        ``apilot`` re-instantiates / replays strategies without persisting
        mutable instance attributes across bars, so all schedule state is kept
        in ``ClassVar`` ``rebalance_dates``.
    """

    _factors = factors
    _rebalance_dates = rebalance_dates
    _top_n = top_n
    _long_only = long_only
    _cash_buffer = cash_buffer
    _max_single_weight = max_single_weight

    class CrossSectionalMultiFactor(Strategy):
        """Monthly/weekly cross-sectional multi-factor ranking strategy."""

        factors: ClassVar[dict[str, str]] = _factors
        rebalance_dates: ClassVar[frozenset[datetime]] = _rebalance_dates
        top_n: ClassVar[int] = _top_n
        long_only: ClassVar[bool] = _long_only
        cash_buffer: ClassVar[float] = _cash_buffer
        max_single_weight: ClassVar[float] = _max_single_weight

        def on_data(self, bars: dict[str, BarData]) -> None:
            if not bars:
                return
            current_dt = next(iter(bars.values())).datetime
            has_positions = any(abs(self.get_pos(iid)) > 0 for iid in bars)

            if current_dt not in self.rebalance_dates and has_positions:
                return

            scored: list[tuple[str, float]] = []
            for iid, bar in bars.items():
                score = bar.get("composite")
                if score is not None and math.isfinite(float(score)):
                    scored.append((iid, float(score)))

            if not scored:
                return

            scored.sort(key=lambda item: item[1], reverse=True)
            ranked_iids = [iid for iid, _ in scored]
            weights = _assign_weights(
                ranked_iids=ranked_iids,
                top_n=self.top_n,
                long_only=self.long_only,
                cash_buffer=self.cash_buffer,
                max_single_weight=self.max_single_weight,
            )
            if weights:
                self.rebalance(weights)

    return CrossSectionalMultiFactor
