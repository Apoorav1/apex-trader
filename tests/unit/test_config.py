"""
Tests for apex.core.config — Config validation edge cases.
Extends existing coverage (currently ~88%) to close it out.
"""
from __future__ import annotations

import os

import pytest
from pydantic import ValidationError

from apex.core.config import (
    AIModelsConfig,
    BacktestConfig,
    DataConfig,
    ExecutionConfig,
    NotificationConfig,
    OptimizationConfig,
    PortfolioConfig,
    RiskConfig,
    ScoringConfig,
    ScoringWeights,
    SystemConfig,
    UniverseConfig,
    get_config,
    load_config,
    set_config,
)


# ---------------------------------------------------------------------------
# PortfolioConfig
# ---------------------------------------------------------------------------

class TestPortfolioConfig:
    def test_defaults(self):
        pc = PortfolioConfig()
        assert pc.initial_capital == 10_000.0
        assert pc.max_positions == 30
        assert pc.max_position_size == 0.10

    def test_invalid_max_position_zero(self):
        with pytest.raises(ValidationError):
            PortfolioConfig(max_position_size=0.0)

    def test_invalid_max_position_above_one(self):
        with pytest.raises(ValidationError):
            PortfolioConfig(max_position_size=1.5)

    def test_valid_max_position(self):
        pc = PortfolioConfig(max_position_size=0.15)
        assert pc.max_position_size == 0.15


# ---------------------------------------------------------------------------
# RiskConfig
# ---------------------------------------------------------------------------

class TestRiskConfig:
    def test_defaults(self):
        rc = RiskConfig()
        assert rc.daily_loss_limit == -0.02
        assert rc.drawdown_halt_threshold == -0.20
        assert rc.circuit_breaker_api_errors == 5

    def test_custom_values(self):
        rc = RiskConfig(
            daily_loss_limit=-0.05,
            drawdown_halt_threshold=-0.30,
            circuit_breaker_api_errors=10,
        )
        assert rc.daily_loss_limit == -0.05

    def test_var_limit_default(self):
        rc = RiskConfig()
        assert rc.var_limit_99 == 0.03


# ---------------------------------------------------------------------------
# ExecutionConfig
# ---------------------------------------------------------------------------

class TestExecutionConfig:
    def test_paper_trading_default(self):
        ec = ExecutionConfig()
        assert ec.paper_trading_only is True

    def test_live_trading_requires_env_var(self):
        """Live trading without env var should raise."""
        with pytest.raises(ValidationError):
            ExecutionConfig(paper_trading_only=False)

    def test_live_trading_with_env_var(self, monkeypatch):
        monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
        ec = ExecutionConfig(paper_trading_only=False)
        assert ec.paper_trading_only is False

    def test_paper_trading_no_env_needed(self):
        ec = ExecutionConfig(paper_trading_only=True)
        assert ec.paper_trading_only is True


# ---------------------------------------------------------------------------
# ScoringWeights
# ---------------------------------------------------------------------------

class TestScoringWeights:
    def test_default_weights_sum_to_one(self):
        sw = ScoringWeights()
        total = (sw.valuation + sw.growth + sw.quality + sw.momentum +
                 sw.profitability + sw.sentiment + sw.macro_fit +
                 sw.technical + sw.capital_efficiency)
        assert abs(total - 1.0) < 1e-9

    def test_custom_valid_weights(self):
        sw = ScoringWeights(
            valuation=0.20, growth=0.20, quality=0.20, momentum=0.10,
            profitability=0.10, sentiment=0.05, macro_fit=0.05,
            technical=0.05, capital_efficiency=0.05,
        )
        assert sw.valuation == 0.20

    def test_weights_not_summing_to_one_raises(self):
        with pytest.raises(ValidationError, match="sum to 1.0"):
            ScoringWeights(
                valuation=0.50, growth=0.50, quality=0.50, momentum=0.10,
                profitability=0.10, sentiment=0.10, macro_fit=0.10,
                technical=0.05, capital_efficiency=0.05,
            )


# ---------------------------------------------------------------------------
# ScoringConfig
# ---------------------------------------------------------------------------

class TestScoringConfig:
    def test_defaults(self):
        sc = ScoringConfig()
        assert sc.regime_aware is True
        assert sc.confidence_floor == 0.5
        assert sc.min_data_quality == 0.7

    def test_default_weights(self):
        sc = ScoringConfig()
        assert isinstance(sc.default_weights, ScoringWeights)


# ---------------------------------------------------------------------------
# DataConfig
# ---------------------------------------------------------------------------

class TestDataConfig:
    def test_defaults(self):
        dc = DataConfig()
        assert dc.primary_provider == "alpaca"
        assert "yfinance" in dc.fallback_providers

    def test_cache_ttl_defaults(self):
        dc = DataConfig()
        assert dc.ohlcv_cache_ttl_hours == 24
        assert dc.fundamentals_cache_ttl_days == 7


# ---------------------------------------------------------------------------
# UniverseConfig
# ---------------------------------------------------------------------------

class TestUniverseConfig:
    def test_defaults(self):
        uc = UniverseConfig()
        assert uc.type == "sp500_top100"
        assert uc.min_price == 5.0
        assert uc.max_tickers == 100


# ---------------------------------------------------------------------------
# OptimizationConfig
# ---------------------------------------------------------------------------

class TestOptimizationConfig:
    def test_defaults(self):
        oc = OptimizationConfig()
        assert oc.method == "black_litterman"
        assert oc.target_volatility == 0.10


# ---------------------------------------------------------------------------
# AIModelsConfig
# ---------------------------------------------------------------------------

class TestAIModelsConfig:
    def test_defaults(self):
        ai = AIModelsConfig()
        assert "claude" in ai.primary.lower() or "gpt" in ai.primary.lower() or ai.primary
        assert ai.cost_limit_daily_usd == 5.0


# ---------------------------------------------------------------------------
# BacktestConfig
# ---------------------------------------------------------------------------

class TestBacktestConfig:
    def test_defaults(self):
        bc = BacktestConfig()
        assert bc.benchmark == "SPY"
        assert bc.initial_capital == 100_000.0


# ---------------------------------------------------------------------------
# NotificationConfig
# ---------------------------------------------------------------------------

class TestNotificationConfig:
    def test_defaults(self):
        nc = NotificationConfig()
        assert nc.enabled is True
        assert "telegram" in nc.channels


# ---------------------------------------------------------------------------
# SystemConfig
# ---------------------------------------------------------------------------

class TestSystemConfig:
    def test_defaults(self):
        sc = SystemConfig()
        assert sc.name == "APEX"
        assert sc.environment == "paper"

    def test_sub_configs_present(self):
        sc = SystemConfig()
        assert isinstance(sc.portfolio, PortfolioConfig)
        assert isinstance(sc.risk, RiskConfig)
        assert isinstance(sc.scoring, ScoringConfig)
        assert isinstance(sc.data, DataConfig)

    def test_empty_api_keys_by_default(self):
        sc = SystemConfig()
        assert sc.alpaca_api_key == ""
        assert sc.anthropic_api_key == ""


# ---------------------------------------------------------------------------
# load_config
# ---------------------------------------------------------------------------

class TestLoadConfig:
    def test_load_with_no_yaml(self, tmp_path):
        """Loading with nonexistent path returns default config."""
        cfg = load_config(yaml_path=tmp_path / "nonexistent.yaml")
        assert cfg.name == "APEX"

    def test_load_with_none_path(self):
        cfg = load_config(yaml_path=None)
        assert isinstance(cfg, SystemConfig)


# ---------------------------------------------------------------------------
# get_config / set_config
# ---------------------------------------------------------------------------

class TestGetSetConfig:
    def test_get_config_returns_singleton(self):
        cfg1 = get_config()
        cfg2 = get_config()
        assert cfg1 is cfg2

    def test_set_config_replaces_singleton(self):
        original = get_config()
        custom = SystemConfig(name="CUSTOM")
        set_config(custom)
        assert get_config().name == "CUSTOM"
        # Restore
        set_config(original)

    def test_set_then_get_returns_custom(self):
        custom = SystemConfig(environment="live")
        set_config(custom)
        result = get_config()
        assert result.environment == "live"
        # Restore defaults
        set_config(SystemConfig())
