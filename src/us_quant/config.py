"""Configuration models and YAML loader for us_quant."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field

DEFAULT_CONFIG_PATH = Path("config/default.yaml")


class DataConfig(BaseModel):
    """Data source and storage paths configuration."""

    source: Literal["yfinance", "alphapilot"] = "yfinance"
    start_date: str = "2022-01-01"
    end_date: Optional[str] = None
    cache_path: Path = Path("data/processed/us_daily.parquet")
    alphapilot_bars_dir: Path = Path("data/alphapilot/bars")
    alphapilot_splits_path: Path = Path("data/alphapilot/splits_us.parquet")
    alphapilot_fundamentals_path: Path = Path(
        "data/alphapilot/fundamentals"
    )
    alphapilot_events_path: Path = Path("data/alphapilot/events")


class FactorConfig(BaseModel):
    """Factor weights configuration."""

    weights: dict[str, float] = Field(
        default_factory=lambda: {
            "mom_60": 0.30,
            "mom_120_20": 0.25,
            "rev_5": 0.15,
            "low_vol_20": 0.20,
            "vol_trend_20": 0.10,
        }
    )
    fundamental_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "val_ep": 0.15,
            "val_bp": 0.10,
            "qual_roe": 0.15,
        }
    )


class StrategyConfig(BaseModel):
    """Portfolio construction and rebalancing configuration."""

    top_n: int = Field(default=10, ge=1)
    rebalance_freq: Literal["weekly", "monthly"] = "monthly"
    long_only: bool = True
    cash_buffer: float = Field(default=0.02, ge=0.0, lt=1.0)
    max_single_weight: float = Field(default=0.15, gt=0.0, le=1.0)


class BacktestConfig(BaseModel):
    """Backtest engine parameters."""

    start_date: str = "2023-01-01"
    friction_rate: float = Field(default=0.0005, ge=0.0)
    output_dir: Path = Path("outputs/backtests")


class SignalConfig(BaseModel):
    """Daily signal generation configuration."""

    holdings_path: Path = Path("config/holdings.yaml")
    min_trade_weight_diff: float = Field(default=0.01, ge=0.0)
    output_dir: Path = Path("outputs/signals")


class AppConfig(BaseModel):
    """Top-level application configuration."""

    universe: list[str]
    data: DataConfig = Field(default_factory=DataConfig)
    factors: FactorConfig = Field(default_factory=FactorConfig)
    strategy: StrategyConfig = Field(default_factory=StrategyConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    signals: SignalConfig = Field(default_factory=SignalConfig)


def load_config(path: Optional[Path] = None) -> AppConfig:
    """Load application configuration from a YAML file.

    Args:
        path: Path to YAML config file. Defaults to ``config/default.yaml``.

    Returns:
        Validated ``AppConfig`` instance.
    """
    cfg_path = path or DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return AppConfig.model_validate(raw)
