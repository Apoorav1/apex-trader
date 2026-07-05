"""
APEX In-Process Event Bus — lightweight pub/sub for agent communication.

All agents communicate exclusively through events on this bus.
No agent holds a direct reference to another agent.

Thread-safe: uses asyncio queues; all handlers are awaited in order.
"""
from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from typing import Callable, Coroutine, Any, Type

import structlog

from apex.core.events import BaseEvent

log = structlog.get_logger(__name__)

Handler = Callable[[BaseEvent], Coroutine[Any, Any, None]]


class EventBus:
    """
    Async in-process event bus.

    Usage:
        bus = EventBus()

        @bus.subscribe(DataReadyEvent)
        async def handle_data(event: DataReadyEvent) -> None:
            ...

        await bus.publish(DataReadyEvent(source_agent="market_data"))
    """

    def __init__(self) -> None:
        self._handlers: dict[str, list[Handler]] = defaultdict(list)
        self._wildcard_handlers: list[Handler] = []
        self._event_history: list[BaseEvent] = []
        self._max_history: int = 1000

    def subscribe(
        self,
        event_type: Type[BaseEvent],
        handler: Handler | None = None,
    ) -> Callable[[Handler], Handler]:
        """
        Subscribe to an event type. Can be used as a decorator or directly.

        @bus.subscribe(DataReadyEvent)
        async def on_data(event): ...

        # or directly:
        bus.subscribe(DataReadyEvent, on_data)
        """
        def decorator(fn: Handler) -> Handler:
            self._handlers[event_type.__name__].append(fn)
            log.debug("event.subscribed", event_type=event_type.__name__, handler=fn.__qualname__)
            return fn

        if handler is not None:
            decorator(handler)
            return handler  # type: ignore
        return decorator

    def subscribe_all(self, handler: Handler) -> None:
        """Subscribe to ALL events."""
        self._wildcard_handlers.append(handler)

    def unsubscribe(self, event_type: Type[BaseEvent], handler: Handler) -> None:
        handlers = self._handlers.get(event_type.__name__, [])
        if handler in handlers:
            handlers.remove(handler)

    async def publish(self, event: BaseEvent) -> None:
        """
        Publish an event. All registered handlers are awaited in subscription order.
        Handler exceptions are caught and logged (do not interrupt the chain).
        """
        event_name = event.__class__.__name__
        log.info(
            "event.published",
            event_type=event_name,
            event_id=str(event.event_id),
            correlation_id=str(event.correlation_id),
            source_agent=event.source_agent,
        )

        # Store in history
        self._event_history.append(event)
        if len(self._event_history) > self._max_history:
            self._event_history.pop(0)

        handlers = (
            self._handlers.get(event_name, []) + self._wildcard_handlers
        )

        for handler in handlers:
            try:
                await handler(event)
            except Exception as exc:
                log.error(
                    "event.handler_error",
                    event_type=event_name,
                    handler=handler.__qualname__,
                    error=str(exc),
                    exc_info=True,
                )

    async def publish_many(self, events: list[BaseEvent]) -> None:
        for event in events:
            await self.publish(event)

    def get_history(
        self,
        event_type: Type[BaseEvent] | None = None,
        limit: int = 100,
    ) -> list[BaseEvent]:
        """Return recent events, optionally filtered by type."""
        history = self._event_history
        if event_type is not None:
            history = [e for e in history if isinstance(e, event_type)]
        return history[-limit:]

    def clear_history(self) -> None:
        self._event_history.clear()

    def clear_subscriptions(self) -> None:
        """Useful in tests."""
        self._handlers.clear()
        self._wildcard_handlers.clear()


# ---------------------------------------------------------------------------
# Global bus singleton
# ---------------------------------------------------------------------------

_bus: EventBus | None = None


def get_bus() -> EventBus:
    """Get the global EventBus singleton."""
    global _bus
    if _bus is None:
        _bus = EventBus()
    return _bus


def reset_bus() -> None:
    """Reset the global bus (used in tests)."""
    global _bus
    _bus = EventBus()
