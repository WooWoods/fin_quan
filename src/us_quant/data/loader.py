"""US stock data ingestion for AlphaPilot datasets and yfinance."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import polars as pl
import yfinance as yf
from apilot.datafeed.bars import Bars

from us_quant.config import AppConfig

logger = logging.getLogger(__name__)

REQUIRED_BAR_COLUMNS = [
    "datetime",
    "instrument_id",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "funding_rate",
    "binance_funding_rate",
]


def to_instrument_id(symbol: str) -> str:
    """Normalize a US stock ticker or coin name to ``<SYMBOL>-USD-STOCK``.

    Args:
        symbol: Raw ticker (e.g., ``AAPL``) or instrument ID (e.g., ``AAPL-USD-STOCK``).

    Returns:
        Normalized instrument ID string.
    """
    cleaned = symbol.strip().upper()
    if cleaned.endswith("-USD-STOCK"):
        return cleaned
    return f"{cleaned}-USD-STOCK"


def _normalize_datetime_col(df: pl.DataFrame, col: str = "datetime") -> pl.DataFrame:
    """Ensure ``datetime`` column is naive UTC ``pl.Datetime("us")``."""
    dtype = df.schema[col]
    if dtype == pl.Date:
        return df.with_columns(pl.col(col).cast(pl.Datetime("us")))
    if isinstance(dtype, pl.Datetime):
        if dtype.time_zone is not None:
            return df.with_columns(
                pl.col(col)
                .dt.convert_time_zone("UTC")
                .dt.replace_time_zone(None)
                .cast(pl.Datetime("us"))
            )
        return df.with_columns(pl.col(col).cast(pl.Datetime("us")))
    return df.with_columns(pl.col(col).str.to_datetime().cast(pl.Datetime("us")))


def apply_split_adjustments(
    df: pl.DataFrame, splits_df: pl.DataFrame
) -> pl.DataFrame:
    """Apply backward split adjustments to unadjusted US stock OHLCV bars.

    ``splits_df`` is expected to contain ``datetime`` (ex-split date),
    ``instrument_id`` (or ``coin``), and ``ratio`` (or ``split_ratio``), where
    ``ratio = 4.0`` means a 4-for-1 split. Prices prior to the ex-split date are
    divided by the cumulative future split factor and volumes are multiplied.

    Args:
        df: Unadjusted bars DataFrame.
        splits_df: Split events DataFrame.

    Returns:
        Split-adjusted bars DataFrame.
    """
    if splits_df.is_empty():
        return df

    s = splits_df.clone()
    if "instrument_id" not in s.columns:
        if "coin" in s.columns:
            s = s.with_columns(
                pl.col("coin")
                .map_elements(to_instrument_id, return_dtype=pl.String)
                .alias("instrument_id")
            )
        elif "symbol" in s.columns:
            s = s.with_columns(
                pl.col("symbol")
                .map_elements(to_instrument_id, return_dtype=pl.String)
                .alias("instrument_id")
            )
    if "spin" in s.columns:
        s = s.filter(~pl.col("spin").fill_null(False))
    if "numerator" in s.columns and "denominator" in s.columns:
        s = s.with_columns(
            (pl.col("numerator").cast(pl.Float64) / pl.col("denominator").cast(pl.Float64)).alias("_split_ratio")
        )
    else:
        ratio_col = "ratio" if "ratio" in s.columns else "split_ratio"
        if ratio_col not in s.columns:
            raise ValueError("splits_df must contain 'ratio', 'split_ratio', or 'numerator'/'denominator'")
        s = s.with_columns(pl.col(ratio_col).cast(pl.Float64).alias("_split_ratio"))

    dt_col = "datetime" if "datetime" in s.columns else "date"
    s = _normalize_datetime_col(s, dt_col).select(
        pl.col(dt_col).alias("split_dt"),
        pl.col("instrument_id"),
        pl.col("_split_ratio"),
    )
    s = s.filter(pl.col("_split_ratio").is_finite() & (pl.col("_split_ratio") > 0))
    if s.is_empty():
        return df

    joined = df.join(s, on="instrument_id", how="left")
    # For each bar row, multiply split ratios where bar datetime < split_dt
    joined = joined.with_columns(
        pl.when(pl.col("split_dt").is_not_null() & (pl.col("datetime") < pl.col("split_dt")))
        .then(pl.col("_split_ratio"))
        .otherwise(1.0)
        .alias("_eff_ratio")
    )

    group_cols = ["datetime", "instrument_id"]
    other_cols = [
        c
        for c in df.columns
        if c not in group_cols and c not in {"open", "high", "low", "close", "volume"}
    ]
    agg_exprs = [
        pl.col("open").first(),
        pl.col("high").first(),
        pl.col("low").first(),
        pl.col("close").first(),
        pl.col("volume").first(),
        *(pl.col(c).first() for c in other_cols),
        pl.col("_eff_ratio").product().alias("_cum_split"),
    ]
    collapsed = joined.group_by(group_cols, maintain_order=True).agg(agg_exprs)

    return collapsed.with_columns(
        (pl.col("open") / pl.col("_cum_split")).alias("open"),
        (pl.col("high") / pl.col("_cum_split")).alias("high"),
        (pl.col("low") / pl.col("_cum_split")).alias("low"),
        (pl.col("close") / pl.col("_cum_split")).alias("close"),
        (pl.col("volume") * pl.col("_cum_split")).alias("volume"),
    ).drop("_cum_split")


def _read_table(path: Path) -> pl.DataFrame:
    """Read a Parquet or CSV file into a Polars DataFrame."""
    if path.suffix.lower() == ".csv":
        return pl.read_csv(path, try_parse_dates=True)
    return pl.read_parquet(path)


def _finalize_bars(df: pl.DataFrame, delisted_grace_days: int = 10) -> Bars:
    """Validate, sort, infer delistings, and wrap DataFrame into ``apilot.Bars``."""
    df = df.drop([c for c in ("coin", "symbol") if c in df.columns])
    df = _normalize_datetime_col(df, "datetime")
    for col in ("funding_rate", "binance_funding_rate"):
        if col not in df.columns:
            df = df.with_columns(pl.lit(None, pl.Float64).alias(col))
        else:
            df = df.with_columns(pl.col(col).cast(pl.Float64))

    for col in ("open", "high", "low", "close", "volume"):
        df = df.with_columns(pl.col(col).cast(pl.Float64))

    df = df.filter(
        pl.col("close").is_not_null()
        & pl.col("close").is_finite()
        & (pl.col("close") > 0)
    )
    df = df.unique(subset=["datetime", "instrument_id"], keep="last").sort(
        ["instrument_id", "datetime"]
    )

    if df.is_empty():
        raise ValueError("No valid bar rows remain after filtering.")

    global_max_dt: datetime = df.select(pl.col("datetime").max()).item()
    cutoff_dt = global_max_dt - timedelta(days=delisted_grace_days)

    last_dts = df.group_by("instrument_id").agg(pl.col("datetime").max().alias("last_dt"))
    delisted_at: dict[str, datetime] = {}
    for row in last_dts.iter_rows(named=True):
        if row["last_dt"] < cutoff_dt:
            delisted_at[row["instrument_id"]] = row["last_dt"]

    instruments = df.select(pl.col("instrument_id").unique()).to_series().to_list()
    leverage = {iid: 1 for iid in instruments}
    return Bars(df, delisted_at=delisted_at, leverage=leverage)


def _read_path_or_dir(path: Path) -> pl.DataFrame:
    """Read a single Parquet/CSV file or concatenate all files in a directory."""
    if path.is_dir():
        files = sorted(
            [p for p in path.rglob("*") if p.suffix.lower() in {".parquet", ".csv"}]
        )
        if not files:
            raise FileNotFoundError(f"No Parquet or CSV files found in {path}")
        return pl.concat([_read_table(p) for p in files], how="diagonal_relaxed")
    return _read_table(path)


def _join_asof_table(
    df: pl.DataFrame, table_path: Optional[Path], target_iids: Optional[set[str]]
) -> pl.DataFrame:
    """Join an auxiliary point-in-time AlphaPilot table via backward join_asof."""
    if not table_path or not table_path.exists():
        return df
    aux_df = _read_path_or_dir(table_path)
    if "instrument_id" not in aux_df.columns:
        src_col = "coin" if "coin" in aux_df.columns else "symbol"
        aux_df = aux_df.with_columns(
            pl.col(src_col)
            .map_elements(to_instrument_id, return_dtype=pl.String)
            .alias("instrument_id")
        )
    if target_iids:
        aux_df = aux_df.filter(pl.col("instrument_id").is_in(list(target_iids)))
    if aux_df.is_empty():
        return df
    aux_df = _normalize_datetime_col(aux_df, "datetime").drop(
        [c for c in ("coin", "symbol") if c in aux_df.columns]
    )
    aux_df = aux_df.unique(subset=["instrument_id", "datetime"], keep="last").sort(
        ["instrument_id", "datetime"]
    )
    return df.sort(["instrument_id", "datetime"]).join_asof(
        aux_df,
        on="datetime",
        by="instrument_id",
        strategy="backward",
    )


def load_alphapilot_us_data(
    bars_dir: Path,
    splits_path: Optional[Path] = None,
    fundamentals_path: Optional[Path] = None,
    events_path: Optional[Path] = None,
    symbols: Optional[list[str]] = None,
) -> Bars:
    """Load AlphaPilot downloaded US stock bars, splits, and point-in-time fundamentals.

    Args:
        bars_dir: Directory containing Parquet/CSV bar files from AlphaPilot.
        splits_path: Optional path to ``splits/us`` Parquet/CSV file.
        fundamentals_path: Optional path to point-in-time fundamentals Parquet/CSV file.
        symbols: Optional list of ticker symbols or instrument IDs to filter.

    Returns:
        ``apilot.datafeed.bars.Bars`` ready for factor evaluation and backtesting.
    """
    if not bars_dir.exists():
        raise FileNotFoundError(
            f"AlphaPilot bars directory not found: {bars_dir}. "
            "Sign in with the AlphaPilot plugin in a new session to download US stock data."
        )

    files = sorted(
        [p for p in bars_dir.rglob("*") if p.suffix.lower() in {".parquet", ".csv"}]
    )
    if not files:
        raise FileNotFoundError(f"No Parquet or CSV files found in {bars_dir}")

    frames = [_read_table(p) for p in files]
    df = pl.concat(frames, how="diagonal_relaxed")

    if "instrument_id" not in df.columns:
        if "coin" in df.columns:
            df = df.with_columns(
                pl.col("coin")
                .map_elements(to_instrument_id, return_dtype=pl.String)
                .alias("instrument_id")
            )
        elif "symbol" in df.columns:
            df = df.with_columns(
                pl.col("symbol")
                .map_elements(to_instrument_id, return_dtype=pl.String)
                .alias("instrument_id")
            )
        else:
            raise ValueError("Bars table must contain 'instrument_id', 'coin', or 'symbol'")
    else:
        df = df.with_columns(
            pl.col("instrument_id")
            .map_elements(to_instrument_id, return_dtype=pl.String)
            .alias("instrument_id")
        )

    target_iids: Optional[set[str]] = None
    if symbols:
        target_iids = {to_instrument_id(s) for s in symbols}
        df = df.filter(pl.col("instrument_id").is_in(list(target_iids)))

    df = _normalize_datetime_col(df, "datetime")

    if splits_path and splits_path.exists():
        splits_df = _read_table(splits_path)
        if target_iids and "symbol" in splits_df.columns:
            raw_syms = {iid.removesuffix("-USD-STOCK") for iid in target_iids}
            splits_df = splits_df.filter(pl.col("symbol").is_in(list(raw_syms)))
        df = apply_split_adjustments(df, splits_df)

    df = _join_asof_table(df, fundamentals_path, target_iids)
    df = _join_asof_table(df, events_path, target_iids)

    return _finalize_bars(df)


def fetch_yfinance_us_data(
    symbols: list[str],
    start: str,
    end: Optional[str],
    cache_path: Path,
    include_fundamentals: bool = True,
) -> Bars:
    """Download auto-adjusted US stock daily OHLCV via yfinance and cache to Parquet.

    Note:
        yfinance fundamental fields (``pe_ratio``, ``pb_ratio``, ``roe``) are
        current point-in-time snapshots attached only for live signal inspection,
        not historical point-in-time backtesting. For historical fundamental
        backtests, use AlphaPilot's point-in-time fundamental datasets.

    Args:
        symbols: List of US stock tickers (e.g., ``["AAPL", "MSFT"]``).
        start: Inclusive start date string (``YYYY-MM-DD``).
        end: Optional end date string (``YYYY-MM-DD``).
        cache_path: Output Parquet file path.
        include_fundamentals: Whether to attach current snapshot fundamentals.

    Returns:
        ``apilot.datafeed.bars.Bars`` instance.
    """
    tickers = [s.strip().upper().removesuffix("-USD-STOCK") for s in symbols]
    logger.info("Downloading %d US stocks from yfinance (%s -> %s)", len(tickers), start, end or "today")

    raw = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=True,
        group_by="ticker",
        progress=False,
        threads=True,
    )
    if raw is None or raw.empty:
        raise ValueError("yfinance returned an empty DataFrame.")

    rows: list[pl.DataFrame] = []
    is_multi = hasattr(raw.columns, "levels") and raw.columns.nlevels > 1

    for ticker in tickers:
        if is_multi:
            if ticker not in raw.columns.get_level_values(0):
                logger.warning("Ticker %s missing from yfinance download", ticker)
                continue
            sub = raw[ticker].dropna(subset=["Close"]).copy()
        else:
            if len(tickers) != 1:
                continue
            sub = raw.dropna(subset=["Close"]).copy()

        if sub.empty:
            continue

        sub = sub.reset_index()
        date_col = "Date" if "Date" in sub.columns else sub.columns[0]
        iid = to_instrument_id(ticker)

        pl_sub = pl.DataFrame(
            {
                "datetime": sub[date_col].tolist(),
                "instrument_id": [iid] * len(sub),
                "open": sub["Open"].astype(float).tolist(),
                "high": sub["High"].astype(float).tolist(),
                "low": sub["Low"].astype(float).tolist(),
                "close": sub["Close"].astype(float).tolist(),
                "volume": sub["Volume"].astype(float).tolist(),
            }
        )
        rows.append(pl_sub)

    if not rows:
        raise ValueError("No valid ticker data downloaded from yfinance.")

    df = pl.concat(rows, how="vertical")
    df = _normalize_datetime_col(df, "datetime")

    if include_fundamentals:
        fund_rows = []
        for ticker in tickers:
            try:
                info = yf.Ticker(ticker).info or {}
                pe = info.get("trailingPE")
                pb = info.get("priceToBook")
                roe = info.get("returnOnEquity")
                fund_rows.append(
                    {
                        "instrument_id": to_instrument_id(ticker),
                        "pe_ratio": float(pe) if pe is not None and pe > 0 else None,
                        "pb_ratio": float(pb) if pb is not None and pb > 0 else None,
                        "roe": float(roe) if roe is not None else None,
                    }
                )
            except Exception as exc:  # pragma: no cover - network/API variance
                logger.debug("Skipping fundamentals for %s: %s", ticker, exc)
        if fund_rows:
            fund_df = pl.DataFrame(fund_rows)
            df = df.join(fund_df, on="instrument_id", how="left")

    df = df.with_columns(
        pl.lit(None, pl.Float64).alias("funding_rate"),
        pl.lit(None, pl.Float64).alias("binance_funding_rate"),
    )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(cache_path)
    logger.info("Cached %d rows to %s", df.height, cache_path)

    return _finalize_bars(df)


def load_cached_bars(
    cache_path: Path,
    start: Optional[datetime] = None,
    end: Optional[datetime] = None,
) -> Bars:
    """Load cached US stock Parquet bars into ``apilot.Bars``.

    Args:
        cache_path: Path to cached Parquet file.
        start: Optional inclusive start datetime filter.
        end: Optional inclusive end datetime filter.

    Returns:
        ``apilot.datafeed.bars.Bars`` instance.
    """
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Cached market data not found at {cache_path}. Run `us-quant fetch` first."
        )
    df = pl.read_parquet(cache_path)
    df = _normalize_datetime_col(df, "datetime")
    if start is not None:
        df = df.filter(pl.col("datetime") >= start)
    if end is not None:
        df = df.filter(pl.col("datetime") <= end)
    return _finalize_bars(df)


def load_bars_from_config(config: AppConfig) -> Bars:
    """Load ``Bars`` according to ``config.data.source``.

    Args:
        config: Validated ``AppConfig``.

    Returns:
        ``apilot.datafeed.bars.Bars`` instance.
    """
    if config.data.source == "alphapilot":
        return load_alphapilot_us_data(
            bars_dir=config.data.alphapilot_bars_dir,
            splits_path=config.data.alphapilot_splits_path,
            fundamentals_path=config.data.alphapilot_fundamentals_path,
            events_path=config.data.alphapilot_events_path,
            symbols=config.universe,
        )
    return load_cached_bars(config.data.cache_path)
