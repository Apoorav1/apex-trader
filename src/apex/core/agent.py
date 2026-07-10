"""
APEX Base Agent — all agents extend this class.

Each agent:
  - Has a unique name and description
  - Subscribes to events on the EventBus at startup
  - Exposes an async `run()` method called by the orchestrator
  - Reports health status
  - Logs all significant actions with correlation_id
"""
from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any
from uuid import UUID

import structlog

from apex.core.bus import EventBus, get_bus
from apex.core.config import SystemConfig, get_config
from apex.core.events import BaseEvent, SystemHaltEvent


class AgentStatus(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    WAITING = "waiting"
    ERROR = "error"
    HALTED = "halted"


@dataclass
class AgentHealth:
    agent_name: str
    status: AgentStatus
    last_run: datetime | None = None
    last_error: str | None = None
    run_count: int = 0
    error_count: int = 0
    avg_run_seconds: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentState:
    """
    Shared mutable state passed through the LangGraph orchestrator.
    Agents read from and write to this state object.
    """
    correlation_id: UUID | None = None
    cycle_date: datetime | None = None

    # Populated by each agent as the cycle progresses
    market_snapshot: Any | None = None         # MarketDataSnapshot
    scores: dict[str, Any] = field(default_factory=dict)   # ticker → CompositeScore
    regime: str = "unknown"
    target_portfolio: Any | None = None        # TargetPortfolio
    risk_result: Any | None = None             # RiskCheckResult
    proposed_orders: list[Any] = field(default_factory=list)
    executed_orders: list[Any] = field(default_factory=list)
    pending_approval: list[Any] = field(default_factory=list)

    # Persona layer signals (populated by PersonaLayerAgent)
    persona_signals: dict[str, Any] = field(default_factory=dict)  # ticker → PersonaConsensus

    # Cycle metadata
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    halted: bool = False
    halt_reason: str = ""

    # Performance tracking
    cycle_start: datetime | None = None
    cycle_end: datetime | None = None

    def add_error(self, agent: str, msg: str) -> None:
        self.errors.append(f"[{agent}] {msg}")

    def add_warning(self, agent: str, msg: str) -> None:
        self.warnings.append(f"[{agent}] {msg}")


class BaseAgent(ABC):
    """
    Abstract base for all APEX agents.

    Subclasses implement:
      - setup(): subscribe to events, initialize connections
      - run(state): main logic for this agent's turn in the cycle
      - health_check(): return current health status
    """

    name: str = "base"
    description: str = ""

    def __init__(
        self,
        config: SystemConfig | None = None,
        bus: EventBus | None = None,
    ) -> None:
        self.config = config or get_config()
        self.bus = bus or get_bus()
        self.log = structlog.get_logger(self.__class__.__name__)
        self._status = AgentStatus.IDLE
        self._health = AgentHealth(agent_name=self.name, status=AgentStatus.IDLE)
        self._halted = False

    async def initialize(self) -> None:
        """Called once at startup. Subscribe to events and open connections."""
        self.bus.subscribe(SystemHaltEvent, self._on_halt)
        await self.setup()
        self.log.info("agent.initialized", agent=self.name)

    @abstractmethod
    async def setup(self) -> None:
        """Subscribe to events, open DB connections, warm caches."""
        ...

    @abstractmethod
    async def run(self, state: AgentState) -> AgentState:
        """
        Execute this agent's work for the current cycle.
        Reads from state, writes results back to state.
        Must not mutate state in-place — return a new state or
        update the provided state and return it.
        """
        ...

    async def health_check(self) -> AgentHealth:
        """Return current health status."""
        self._health.status = self._status
        return self._health

    async def _on_halt(self, event: SystemHaltEvent) -> None:
        self._halted = True
        self._status = AgentStatus.HALTED
        self.log.warning("agent.halted", agent=self.name, reason=event.reason)

    def _begin_run(self, correlation_id: UUID | None = None) -> datetime:
        """Call at start of run(). Updates health tracking."""
        self._status = AgentStatus.RUNNING
        self._health.run_count += 1
        start = datetime.utcnow()
        self.log.info(
            "agent.run_start",
            agent=self.name,
            correlation_id=str(correlation_id) if correlation_id else None,
        )
        return start

    def _end_run(self, start: datetime, correlation_id: UUID | None = None) -> None:
        """Call at end of run(). Updates health tracking."""
        elapsed = (datetime.utcnow() - start).total_seconds()
        self._status = AgentStatus.IDLE
        self._health.last_run = start
        # Rolling average
        n = self._health.run_count
        self._health.avg_run_seconds = (
            (self._health.avg_run_seconds * (n - 1) + elapsed) / n
        )
        self.log.info(
            "agent.run_complete",
            agent=self.name,
            elapsed_seconds=round(elapsed, 2),
            correlation_id=str(correlation_id) if correlation_id else None,
        )

    def _record_error(self, error: str) -> None:
        self._status = AgentStatus.ERROR
        self._health.error_count += 1
        self._health.last_error = error
        self.log.error("agent.error", agent=self.name, error=error)
