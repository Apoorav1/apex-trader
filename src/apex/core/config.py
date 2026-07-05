"""
APEX System Configuration — Pydantic v2 settings.

Loaded once at startup from system.yaml + .env.
Immutable after load. Bad config fails fast.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings


class PortfolioConfig(BaseSettings):
    initial_capital: float = 10_000.0
    currency: str = "USD"
    max_positions: int = 30
    min_positions: int = 10
    max_position_size: float = 0.10
    min_position_size: float = 0.005
    max_sector_exposure: float = 0.30
    max_cash: float = 0.20
    min_cash: float = 0.02
    rebalance_frequency: str = "weekly"
    rebalance_day: str = "friday"
    max_turnover_per_cycle: float = 0.30

    @field_validator("max_position_size")
    @classmethod
    def validate_max_position(cls, v: float) -> float:
        if not 0 < v <= 1.0:
            raise ValueError("max_position_size must be between 0 and 1")
        return v


class RiskConfig(BaseSettings):
    daily_loss_limit: float = -0.02
    drawdown_halt_threshold: float = -0.20
    var_limit_99: float = 0.03
    max_position_size_hard: float = 0.15
    max_sector_hard: float = 0.35
    circuit_breaker_api_errors: int = 5
    var_window_days: int = 252
    correlation_spike_threshold: float = 0.95
    max_order_size_usd: float = 2_000.0
    daily_order_limit: int = 50


class ExecutionConfig(BaseSettings):
    paper_trading_only: bool = True
    require_human_approval: bool = True
    default_order_type: str = "limit"
    limit_order_tolerance_bps: float = 5.0
    large_order_threshold_usd: float = 10_000.0
    vwap_threshold_usd: float = 50_000.0
    slippage_model: str = "sqrt_market_impact"
    commission_per_share: float = 0.0
    fill_timeout_minutes: int = 30

    @model_validator(mode="after")
    def validate_safety_gates(self) -> "ExecutionConfig":
        live_env = os.environ.get("LIVE_TRADING_ENABLED", "false").lower()
        if not self.paper_trading_only and live_env != "true":
            raise ValueError(
                "Live trading requires both paper_trading_only=false AND "
                "LIVE_TRADING_ENABLED=true environment variable."
            )
        return self


class DataConfig(BaseSettings):
    primary_provider: str = "alpaca"
    fallback_providers: list[str] = Field(default_factory=lambda: ["yfinance", "finnhub"])
    cache_dir: str = ".cache/apex"
    ohlcv_cache_ttl_hours: int = 24
    fundamentals_cache_ttl_days: int = 7
    news_cache_ttl_minutes: int = 15
    macro_cache_ttl_hours: int = 1
    stale_data_alert_hours: int = 2


class UniverseConfig(BaseSettings):
    type: str = "sp500_top100"
    min_price: float = 5.0
    min_adv_usd: float = 1_000_000.0
    max_tickers: int = 100
    update_frequency: str = "weekly"


class ScoringWeights(BaseSettings):
    valuation: float = 0.15
    growth: float = 0.15
    quality: float = 0.15
    momentum: float = 0.15
    profitability: float = 0.10
    sentiment: float = 0.10
    macro_fit: float = 0.10
    technical: float = 0.05
    capital_efficiency: float = 0.05

    @model_validator(mode="after")
    def weights_sum_to_one(self) -> "ScoringWeights":
        total = sum([
            self.valuation, self.growth, self.quality, self.momentum,
            self.profitability, self.sentiment, self.macro_fit,
            self.technical, self.capital_efficiency,
        ])
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Scoring weights must sum to 1.0, got {total:.4f}")
        return self


class ScoringConfig(BaseSettings):
    regime_aware: bool = True
    confidence_floor: float = 0.5
    min_data_quality: float = 0.7
    default_weights: ScoringWeights = Field(default_factory=ScoringWeights)


class OptimizationConfig(BaseSettings):
    method: str = "black_litterman"
    fallback_method: str = "risk_parity"
    target_volatility: float = 0.10
    covariance_window: int = 252
    covariance_shrinkage: bool = True


class AIModelsConfig(BaseSettings):
    primary: str = "claude-sonnet-4-6"
    fallback: str = "llama3"
    embedding_model: str = "voyage-large-2-instruct"
    cost_limit_daily_usd: float = 5.0
    max_tokens_per_call: int = 4000
    temperature: float = 0.1


class BacktestConfig(BaseSettings):
    default_start: str = "2019-01-01"
    default_end: str = "2024-12-31"
    initial_capital: float = 100_000.0
    benchmark: str = "SPY"
    walk_forward_periods: int = 4


class NotificationConfig(BaseSettings):
    enabled: bool = True
    channels: list[str] = Field(default_factory=lambda: ["telegram"])
    trade_notifications: bool = True
    daily_summary: bool = True
    risk_alerts: bool = True
    summary_time: str = "16:30"


class SystemConfig(BaseSettings):
    """Master config — loaded once at startup."""

    model_config = {"env_prefix": "APEX__", "env_nested_delimiter": "__"}

    name: str = "APEX"
    version: str = "1.0.0"
    environment: str = "paper"
    log_level: str = "INFO"
    git_sha: str = ""

    portfolio: PortfolioConfig = Field(default_factory=PortfolioConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    universe: UniverseConfig = Field(default_factory=UniverseConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    optimization: OptimizationConfig = Field(default_factory=OptimizationConfig)
    ai_models: AIModelsConfig = Field(default_factory=AIModelsConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    notifications: NotificationConfig = Field(default_factory=NotificationConfig)

    # Direct env vars (Pydantic reads from environment)
    database_url: str = Field(
        default="postgresql://apex:apex_dev_password@localhost:5432/apex",
        alias="DATABASE_URL",
    )
    redis_url: str = Field(default="redis://localhost:6379", alias="REDIS_URL")
    alpaca_api_key: str = Field(default="", alias="ALPACA_API_KEY")
    alpaca_secret_key: str = Field(default="", alias="ALPACA_SECRET_KEY")
    alpaca_base_url: str = Field(
        default="https://paper-api.alpaca.markets", alias="ALPACA_BASE_URL"
    )
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    finnhub_api_key: str = Field(default="", alias="FINNHUB_API_KEY")
    fred_api_key: str = Field(default="", alias="FRED_API_KEY")
    voyage_api_key: str = Field(default="", alias="VOYAGE_API_KEY")

    model_config = {
        "populate_by_name": True,
        "env_prefix": "",
    }


def load_config(yaml_path: str | Path | None = None) -> SystemConfig:
    """
    Load SystemConfig from yaml file + environment variables.
    Environment variables override yaml values.
    """
    yaml_data: dict[str, Any] = {}

    if yaml_path is None:
        # Search standard locations
        candidates = [
            Path("configs/system.yaml"),
            Path(__file__).parent.parent.parent.parent / "configs" / "system.yaml",
        ]
        for candidate in candidates:
            if candidate.exists():
                yaml_path = candidate
                break

    if yaml_path and Path(yaml_path).exists():
        with open(yaml_path) as f:
            yaml_data = yaml.safe_load(f) or {}

    # Flatten yaml into env-style for pydantic
    # For nested configs, we pass them as dicts to sub-models
    config = SystemConfig(**{
        k: v for k, v in yaml_data.get("system", {}).items()
        if k not in ("portfolio", "risk", "execution", "data", "universe",
                      "scoring", "optimization", "ai_models", "backtest", "notifications")
    })
    return config


# Module-level singleton (populated on first import of the app)
_config: SystemConfig | None = None


def get_config() -> SystemConfig:
    """Get the global config singleton. Loads defaults if not yet initialized."""
    global _config
    if _config is None:
        _config = load_config()
    return _config


def set_config(cfg: SystemConfig) -> None:
    """Explicitly set the global config (used in tests and at app startup)."""
    global _config
    _config = cfg
