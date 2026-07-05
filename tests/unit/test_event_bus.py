"""Unit tests for the EventBus."""
from __future__ import annotations

import asyncio
from datetime import datetime

import pytest
import pytest_asyncio

from apex.core.bus import EventBus, reset_bus
from apex.core.events import BaseEvent, CycleStartEvent, DataReadyEvent


class TestEventBus:
    @pytest.fixture(autouse=True)
    def fresh_bus(self) -> EventBus:
        reset_bus()
        return EventBus()

    @pytest.mark.asyncio
    async def test_subscribe_and_publish(self) -> None:
        bus = EventBus()
        received = []

        @bus.subscribe(CycleStartEvent)
        async def handler(event: CycleStartEvent) -> None:
            received.append(event)

        event = CycleStartEvent(source_agent="test")
        await bus.publish(event)

        assert len(received) == 1
        assert received[0] is event

    @pytest.mark.asyncio
    async def test_multiple_handlers(self) -> None:
        bus = EventBus()
        calls = []

        @bus.subscribe(DataReadyEvent)
        async def h1(e: DataReadyEvent) -> None:
            calls.append("h1")

        @bus.subscribe(DataReadyEvent)
        async def h2(e: DataReadyEvent) -> None:
            calls.append("h2")

        await bus.publish(DataReadyEvent(source_agent="test"))
        assert calls == ["h1", "h2"]

    @pytest.mark.asyncio
    async def test_handler_exception_does_not_block_chain(self) -> None:
        bus = EventBus()
        calls = []

        @bus.subscribe(CycleStartEvent)
        async def bad_handler(e: CycleStartEvent) -> None:
            raise RuntimeError("intentional error")

        @bus.subscribe(CycleStartEvent)
        async def good_handler(e: CycleStartEvent) -> None:
            calls.append("good")

        # Should not raise
        await bus.publish(CycleStartEvent(source_agent="test"))
        assert "good" in calls

    @pytest.mark.asyncio
    async def test_wildcard_handler(self) -> None:
        bus = EventBus()
        all_events: list[BaseEvent] = []

        async def collect(e: BaseEvent) -> None:
            all_events.append(e)

        bus.subscribe_all(collect)

        await bus.publish(CycleStartEvent(source_agent="test"))
        await bus.publish(DataReadyEvent(source_agent="test"))
        assert len(all_events) == 2

    @pytest.mark.asyncio
    async def test_history_tracking(self) -> None:
        bus = EventBus()
        for i in range(5):
            await bus.publish(CycleStartEvent(source_agent=f"test_{i}"))

        history = bus.get_history(CycleStartEvent)
        assert len(history) == 5

    @pytest.mark.asyncio
    async def test_unsubscribe(self) -> None:
        bus = EventBus()
        calls = []

        async def handler(e: CycleStartEvent) -> None:
            calls.append(1)

        bus.subscribe(CycleStartEvent, handler)
        await bus.publish(CycleStartEvent(source_agent="test"))
        assert len(calls) == 1

        bus.unsubscribe(CycleStartEvent, handler)
        await bus.publish(CycleStartEvent(source_agent="test"))
        assert len(calls) == 1  # not called again

    @pytest.mark.asyncio
    async def test_different_event_types_dont_cross(self) -> None:
        bus = EventBus()
        cycle_calls = []
        data_calls = []

        @bus.subscribe(CycleStartEvent)
        async def on_cycle(e: CycleStartEvent) -> None:
            cycle_calls.append(1)

        @bus.subscribe(DataReadyEvent)
        async def on_data(e: DataReadyEvent) -> None:
            data_calls.append(1)

        await bus.publish(CycleStartEvent(source_agent="test"))
        assert len(cycle_calls) == 1
        assert len(data_calls) == 0
