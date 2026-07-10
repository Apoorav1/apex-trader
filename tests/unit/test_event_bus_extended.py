"""
Tests for apex.core.bus — EventBus.
Extends the existing test_event_bus.py with more coverage.
"""
from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from apex.core.bus import EventBus, get_bus, reset_bus
from apex.core.events import (
    CycleStartEvent,
    DataReadyEvent,
    SystemHaltEvent,
)


# ---------------------------------------------------------------------------
# EventBus.subscribe / publish
# ---------------------------------------------------------------------------

class TestEventBus:
    @pytest.fixture
    def bus(self):
        return EventBus()

    @pytest.mark.asyncio
    async def test_handler_called_on_publish(self, bus):
        received = []

        @bus.subscribe(CycleStartEvent)
        async def handler(event):
            received.append(event)

        event = CycleStartEvent(source_agent="test")
        await bus.publish(event)
        assert len(received) == 1
        assert received[0] is event

    @pytest.mark.asyncio
    async def test_handler_not_called_for_wrong_type(self, bus):
        received = []

        @bus.subscribe(DataReadyEvent)
        async def handler(event):
            received.append(event)

        await bus.publish(CycleStartEvent(source_agent="test"))
        assert len(received) == 0

    @pytest.mark.asyncio
    async def test_multiple_handlers_called(self, bus):
        calls = []
        for i in range(3):
            async def h(e, n=i):
                calls.append(n)
            bus.subscribe(CycleStartEvent, h)

        await bus.publish(CycleStartEvent(source_agent="test"))
        assert len(calls) == 3

    @pytest.mark.asyncio
    async def test_handler_exception_does_not_stop_chain(self, bus):
        results = []

        async def failing_handler(event):
            raise RuntimeError("deliberate failure")

        async def second_handler(event):
            results.append("called")

        bus.subscribe(CycleStartEvent, failing_handler)
        bus.subscribe(CycleStartEvent, second_handler)

        await bus.publish(CycleStartEvent(source_agent="test"))
        assert "called" in results

    @pytest.mark.asyncio
    async def test_subscribe_all_wildcard(self, bus):
        received = []

        async def wildcard(event):
            received.append(type(event).__name__)

        bus.subscribe_all(wildcard)
        await bus.publish(CycleStartEvent(source_agent="test"))
        await bus.publish(DataReadyEvent(source_agent="data"))
        assert len(received) == 2

    @pytest.mark.asyncio
    async def test_unsubscribe(self, bus):
        called = []

        async def handler(event):
            called.append(event)

        bus.subscribe(CycleStartEvent, handler)
        bus.unsubscribe(CycleStartEvent, handler)
        await bus.publish(CycleStartEvent(source_agent="test"))
        assert called == []

    def test_unsubscribe_missing_handler_no_error(self, bus):
        async def handler(event):
            pass
        bus.unsubscribe(CycleStartEvent, handler)  # not subscribed, should not raise

    @pytest.mark.asyncio
    async def test_history_stores_events(self, bus):
        event = CycleStartEvent(source_agent="test")
        await bus.publish(event)
        history = bus.get_history()
        assert event in history

    @pytest.mark.asyncio
    async def test_history_filtered_by_type(self, bus):
        await bus.publish(CycleStartEvent(source_agent="test"))
        await bus.publish(DataReadyEvent(source_agent="data"))

        history = bus.get_history(event_type=CycleStartEvent)
        assert all(isinstance(e, CycleStartEvent) for e in history)

    @pytest.mark.asyncio
    async def test_history_respects_limit(self, bus):
        for _ in range(5):
            await bus.publish(CycleStartEvent(source_agent="test"))
        history = bus.get_history(limit=3)
        assert len(history) == 3

    def test_clear_history(self, bus):
        bus._event_history.append(CycleStartEvent(source_agent="test"))
        bus.clear_history()
        assert bus.get_history() == []

    def test_clear_subscriptions(self, bus):
        async def handler(event):
            pass
        bus.subscribe(CycleStartEvent, handler)
        bus.clear_subscriptions()
        assert bus._handlers == {}

    @pytest.mark.asyncio
    async def test_history_max_size(self, bus):
        bus._max_history = 5
        for _ in range(10):
            await bus.publish(CycleStartEvent(source_agent="test"))
        assert len(bus._event_history) <= 5

    @pytest.mark.asyncio
    async def test_publish_many(self, bus):
        received = []

        async def handler(event):
            received.append(event)

        bus.subscribe_all(handler)
        events = [CycleStartEvent(source_agent="test") for _ in range(3)]
        await bus.publish_many(events)
        assert len(received) == 3


# ---------------------------------------------------------------------------
# Global bus singleton
# ---------------------------------------------------------------------------

class TestGlobalBus:
    def test_get_bus_returns_singleton(self):
        b1 = get_bus()
        b2 = get_bus()
        assert b1 is b2

    def test_reset_bus_creates_new_instance(self):
        b1 = get_bus()
        reset_bus()
        b2 = get_bus()
        assert b1 is not b2

    def test_reset_clears_subscriptions(self):
        bus = get_bus()
        async def handler(event):
            pass
        bus.subscribe(CycleStartEvent, handler)
        reset_bus()
        new_bus = get_bus()
        assert new_bus._handlers == {}


# ---------------------------------------------------------------------------
# BaseAgent
# ---------------------------------------------------------------------------

class TestBaseAgent:
    def make_agent(self):
        from apex.core.agent import BaseAgent, AgentState
        from apex.core.bus import EventBus
        from apex.core.config import SystemConfig

        class ConcreteAgent(BaseAgent):
            name = "test_agent"
            description = "Test agent"

            async def setup(self):
                pass

            async def run(self, state: AgentState) -> AgentState:
                self._begin_run(state.correlation_id)
                state.errors  # access state
                self._end_run(from_time)
                return state

        from datetime import datetime
        agent = ConcreteAgent(
            config=SystemConfig(),
            bus=EventBus(),
        )
        return agent

    @pytest.mark.asyncio
    async def test_initialize(self):
        from apex.core.agent import BaseAgent, AgentState, AgentStatus
        from apex.core.bus import EventBus
        from apex.core.config import SystemConfig

        class ConcreteAgent(BaseAgent):
            name = "test_agent"
            async def setup(self): self._setup_called = True
            async def run(self, state): return state

        agent = ConcreteAgent(config=SystemConfig(), bus=EventBus())
        await agent.initialize()
        assert agent._setup_called is True

    @pytest.mark.asyncio
    async def test_health_check_returns_health(self):
        from apex.core.agent import BaseAgent, AgentHealth, AgentStatus
        from apex.core.bus import EventBus
        from apex.core.config import SystemConfig

        class ConcreteAgent(BaseAgent):
            name = "test_agent"
            async def setup(self): pass
            async def run(self, state): return state

        agent = ConcreteAgent(config=SystemConfig(), bus=EventBus())
        health = await agent.health_check()
        assert isinstance(health, AgentHealth)
        assert health.agent_name == "test_agent"

    @pytest.mark.asyncio
    async def test_system_halt_stops_agent(self):
        from apex.core.agent import BaseAgent, AgentStatus
        from apex.core.bus import EventBus
        from apex.core.config import SystemConfig

        class ConcreteAgent(BaseAgent):
            name = "test_agent"
            async def setup(self): pass
            async def run(self, state): return state

        bus = EventBus()
        agent = ConcreteAgent(config=SystemConfig(), bus=bus)
        await agent.initialize()

        halt_event = SystemHaltEvent(source_agent="circuit_breaker", reason="test halt")
        await bus.publish(halt_event)

        assert agent._halted is True
        assert agent._status == AgentStatus.HALTED

    def test_record_error_increments_count(self):
        from apex.core.agent import BaseAgent, AgentStatus
        from apex.core.bus import EventBus
        from apex.core.config import SystemConfig

        class ConcreteAgent(BaseAgent):
            name = "test_agent"
            async def setup(self): pass
            async def run(self, state): return state

        agent = ConcreteAgent(config=SystemConfig(), bus=EventBus())
        agent._record_error("Something broke")
        assert agent._health.error_count == 1
        assert agent._health.last_error == "Something broke"
        assert agent._status == AgentStatus.ERROR

    def test_agent_state_add_error(self):
        from apex.core.agent import AgentState
        state = AgentState()
        state.add_error("risk_agent", "VaR too high")
        assert "[risk_agent] VaR too high" in state.errors

    def test_agent_state_add_warning(self):
        from apex.core.agent import AgentState
        state = AgentState()
        state.add_warning("scoring_agent", "Low confidence")
        assert "[scoring_agent] Low confidence" in state.warnings
