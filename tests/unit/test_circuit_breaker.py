"""
Tests for apex.agents.risk.circuit_breaker — CircuitBreaker.
"""
from __future__ import annotations

from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio

from apex.agents.risk.circuit_breaker import CircuitBreaker
from apex.core.config import RiskConfig


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def risk_config():
    return RiskConfig(
        daily_loss_limit=-0.02,
        drawdown_halt_threshold=-0.20,
        circuit_breaker_api_errors=3,
    )


@pytest.fixture
def mock_bus():
    bus = MagicMock()
    bus.publish = AsyncMock()
    return bus


@pytest.fixture
def cb(risk_config, mock_bus):
    return CircuitBreaker(config=risk_config, bus=mock_bus)


# ---------------------------------------------------------------------------
# Initial state
# ---------------------------------------------------------------------------

class TestInitialState:
    def test_not_halted_initially(self, cb):
        assert cb.is_halted() is False

    def test_halt_reason_empty(self, cb):
        assert cb.halt_reason == ""

    def test_halt_time_is_none(self, cb):
        assert cb.halt_time is None

    def test_api_error_count_zero(self, cb):
        assert cb.api_error_count == 0


# ---------------------------------------------------------------------------
# Status dict
# ---------------------------------------------------------------------------

class TestStatus:
    def test_status_keys(self, cb):
        s = cb.status()
        assert "halted" in s
        assert "halt_reason" in s
        assert "halt_time" in s
        assert "api_error_count" in s
        assert "thresholds" in s

    def test_status_thresholds_values(self, cb, risk_config):
        s = cb.status()
        assert s["thresholds"]["daily_loss_limit"] == risk_config.daily_loss_limit
        assert s["thresholds"]["drawdown_halt_threshold"] == risk_config.drawdown_halt_threshold
        assert s["thresholds"]["circuit_breaker_api_errors"] == risk_config.circuit_breaker_api_errors


# ---------------------------------------------------------------------------
# check_daily_loss
# ---------------------------------------------------------------------------

class TestCheckDailyLoss:
    @pytest.mark.asyncio
    async def test_ok_within_limit(self, cb):
        result = await cb.check_daily_loss(-0.01)  # -1%, limit is -2%
        assert result is False
        assert cb.is_halted() is False

    @pytest.mark.asyncio
    async def test_triggers_at_limit(self, cb):
        result = await cb.check_daily_loss(-0.02)  # exactly at limit
        assert result is True
        assert cb.is_halted() is True

    @pytest.mark.asyncio
    async def test_triggers_below_limit(self, cb):
        result = await cb.check_daily_loss(-0.05)
        assert result is True
        assert cb.is_halted() is True

    @pytest.mark.asyncio
    async def test_already_halted_returns_true(self, cb):
        await cb.check_daily_loss(-0.05)
        result = await cb.check_daily_loss(-0.01)  # within limit but already halted
        assert result is True

    @pytest.mark.asyncio
    async def test_publishes_events(self, cb, mock_bus):
        await cb.check_daily_loss(-0.05)
        assert mock_bus.publish.call_count == 2  # CircuitBreakerEvent + SystemHaltEvent

    @pytest.mark.asyncio
    async def test_halt_time_set(self, cb):
        before = datetime.utcnow()
        await cb.check_daily_loss(-0.05)
        after = datetime.utcnow()
        assert cb.halt_time is not None
        assert before <= cb.halt_time <= after

    @pytest.mark.asyncio
    async def test_halt_reason_set(self, cb):
        await cb.check_daily_loss(-0.05)
        assert "daily loss" in cb.halt_reason.lower()


# ---------------------------------------------------------------------------
# check_drawdown
# ---------------------------------------------------------------------------

class TestCheckDrawdown:
    @pytest.mark.asyncio
    async def test_ok_within_limit(self, cb):
        result = await cb.check_drawdown(-0.10)
        assert result is False
        assert cb.is_halted() is False

    @pytest.mark.asyncio
    async def test_triggers_at_limit(self, cb):
        result = await cb.check_drawdown(-0.20)
        assert result is True
        assert cb.is_halted() is True

    @pytest.mark.asyncio
    async def test_triggers_beyond_limit(self, cb):
        result = await cb.check_drawdown(-0.35)
        assert result is True
        assert cb.is_halted() is True

    @pytest.mark.asyncio
    async def test_halt_reason_mentions_drawdown(self, cb):
        await cb.check_drawdown(-0.25)
        assert "drawdown" in cb.halt_reason.lower()

    @pytest.mark.asyncio
    async def test_already_halted_returns_true(self, cb):
        await cb.check_drawdown(-0.30)
        result = await cb.check_drawdown(-0.05)
        assert result is True


# ---------------------------------------------------------------------------
# record_api_error / reset_api_errors
# ---------------------------------------------------------------------------

class TestApiErrors:
    @pytest.mark.asyncio
    async def test_single_error_no_halt(self, cb):
        result = await cb.record_api_error()
        assert result is False
        assert cb.api_error_count == 1

    @pytest.mark.asyncio
    async def test_at_threshold_triggers(self, cb):
        for _ in range(2):
            await cb.record_api_error()
        result = await cb.record_api_error()
        assert result is True
        assert cb.is_halted() is True
        assert cb.api_error_count == 3

    def test_reset_clears_count(self, cb):
        # Inject some count without triggering
        cb._api_error_count = 2
        cb.reset_api_errors()
        assert cb.api_error_count == 0

    @pytest.mark.asyncio
    async def test_reset_after_halt_does_not_unhalt(self, cb):
        for _ in range(3):
            await cb.record_api_error()
        cb.reset_api_errors()
        assert cb.is_halted() is True  # halt persists

    @pytest.mark.asyncio
    async def test_already_halted_record_returns_true(self, cb):
        await cb.trigger("test halt")
        result = await cb.record_api_error()
        assert result is True


# ---------------------------------------------------------------------------
# trigger (direct)
# ---------------------------------------------------------------------------

class TestTrigger:
    @pytest.mark.asyncio
    async def test_idempotent(self, cb, mock_bus):
        await cb.trigger("reason 1")
        await cb.trigger("reason 2")
        # Second trigger is a no-op; still only 2 publish calls
        assert mock_bus.publish.call_count == 2

    @pytest.mark.asyncio
    async def test_halt_reason_preserved(self, cb):
        await cb.trigger("first reason")
        await cb.trigger("second reason")
        assert cb.halt_reason == "first reason"

    @pytest.mark.asyncio
    async def test_publish_bus_failure_does_not_prevent_halt(self, cb, mock_bus):
        mock_bus.publish.side_effect = RuntimeError("bus down")
        await cb.trigger("some reason")
        # Despite bus failure, halt must complete
        assert cb.is_halted() is True

    @pytest.mark.asyncio
    async def test_trigger_with_value(self, cb):
        await cb.trigger("loss exceeded", value=-0.05)
        assert cb.is_halted() is True
