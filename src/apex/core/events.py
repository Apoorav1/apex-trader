"""
APEX Event System — all inter-agent communication events.

Events are immutable, timestamped, and carry a correlation_id
that links all events in a single daily cycle for tracing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from apex.core.types import (
    CompositeScore,
    MarketDataSnapshot,
    MarketRegime,
    Order,
    RiskCheckResult,
    TargetPortfolio,
    TradeExplanation,
)


# ---------------------------------------------------------------------------
# Base event
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BaseEvent:
    """All APEX events inherit from this. Immutable, timestamped."""
    event_id: UUID = field(default_factory=uuid4)
    correlation_id: UUID = field(default_factory=uuid4)   # same for whole cycle
    timestamp: datetime = field(default_factory=datetime.utcnow)
    source_agent: str = "unknown"

    @property
    def event_type(self) -> str:
        return self.__class__.__name__


# ---------------------------------------------------------------------------
# System lifecycle events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CycleStartEvent(BaseEvent):
    """Fired at the beginning of each daily cycle."""
    cycle_date: datetime = field(default_factory=datetime.utcnow)
    trigger: str = "scheduled"     # "scheduled" | "manual" | "event_driven"


@dataclass(frozen=True)
class CycleCompleteEvent(BaseEvent):
    """Fired when the full daily cycle completes."""
    cycle_date: datetime = field(default_factory=datetime.utcnow)
    trades_executed: int = 0
    trades_pending_approval: int = 0
    nav: float | None = None
    errors: list[str] = field(default_factory=list)
    duration_seconds: float = 0.0


@dataclass(frozen=True)
class SystemHaltEvent(BaseEvent):
    """Kill switch: all trading halted."""
    reason: str = ""
    triggered_by: str = ""         # agent name or "human"


# ---------------------------------------------------------------------------
# Data events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DataReadyEvent(BaseEvent):
    """MarketDataAgent has collected all data for the current cycle."""
    snapshot: MarketDataSnapshot | None = None
    universe_size: int = 0
    data_quality_avg: float = 1.0
    stale_tickers_count: int = 0


@dataclass(frozen=True)
class DataQualityAlertEvent(BaseEvent):
    """Data quality below threshold for one or more tickers."""
    affected_tickers: list[str] = field(default_factory=list)
    quality_scores: dict[str, float] = field(default_factory=dict)
    action_taken: str = "excluded_from_cycle"


# ---------------------------------------------------------------------------
# Research events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ThesesUpdatedEvent(BaseEvent):
    """ResearchAgent has refreshed investment theses."""
    tickers_updated: list[str] = field(default_factory=list)
    tickers_added: list[str] = field(default_factory=list)
    tickers_removed: list[str] = field(default_factory=list)
    material_events: list[str] = field(default_factory=list)  # tickers with big news


@dataclass(frozen=True)
class MaterialEventDetectedEvent(BaseEvent):
    """Significant event detected for a ticker (earnings, filing, etc.)."""
    ticker: str = ""
    event_description: str = ""
    event_type: str = ""    # "earnings", "filing", "news", "insider"
    severity: str = "medium"  # "low" | "medium" | "high"


# ---------------------------------------------------------------------------
# Scoring events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ScoresReadyEvent(BaseEvent):
    """ScoringAgent has computed composite scores for all universe members."""
    scores: dict[str, CompositeScore] = field(default_factory=dict)
    regime: MarketRegime = MarketRegime.UNKNOWN
    universe_size: int = 0
    avg_composite_score: float = 50.0
    score_dispersion: float = 0.0   # std dev of scores across universe


# ---------------------------------------------------------------------------
# Portfolio events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TargetPortfolioReadyEvent(BaseEvent):
    """PortfolioManagerAgent has computed target weights."""
    target: TargetPortfolio | None = None
    current_nav: float = 0.0
    rebalance_required: bool = True
    estimated_turnover: float = 0.0
    method_used: str = ""


# ---------------------------------------------------------------------------
# Risk events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RiskApprovedEvent(BaseEvent):
    """RiskAgent approved the target portfolio (possibly with modifications)."""
    result: RiskCheckResult | None = None
    approved_target: TargetPortfolio | None = None


@dataclass(frozen=True)
class RiskVetoEvent(BaseEvent):
    """RiskAgent vetoed the rebalance. No trades will execute this cycle."""
    result: RiskCheckResult | None = None
    veto_reasons: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class RiskAlertEvent(BaseEvent):
    """Soft risk threshold breached — alert but don't halt."""
    metric: str = ""
    current_value: float = 0.0
    threshold: float = 0.0
    severity: str = "warning"   # "warning" | "critical"
    message: str = ""


@dataclass(frozen=True)
class CircuitBreakerEvent(BaseEvent):
    """A circuit breaker has triggered — all new orders halted."""
    trigger: str = ""
    trigger_value: float | None = None
    threshold: float | None = None
    halted_until: datetime | None = None


# ---------------------------------------------------------------------------
# Execution events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OrderProposedEvent(BaseEvent):
    """TradingAgent has proposed an order, pending approval."""
    order: Order | None = None


@dataclass(frozen=True)
class OrderApprovedEvent(BaseEvent):
    """Human (or autonomous) approved an order."""
    order_id: UUID = field(default_factory=uuid4)
    approved_by: str = "human"


@dataclass(frozen=True)
class OrderRejectedEvent(BaseEvent):
    """Human rejected a proposed order."""
    order_id: UUID = field(default_factory=uuid4)
    reason: str = ""


@dataclass(frozen=True)
class TradeExecutedEvent(BaseEvent):
    """An order has been filled (fully or partially)."""
    order: Order | None = None
    fill_price: float = 0.0
    shares_filled: int = 0
    commission: float = 0.0
    slippage_bps: float = 0.0


@dataclass(frozen=True)
class TradeFailedEvent(BaseEvent):
    """An order was rejected by the broker or timed out."""
    order: Order | None = None
    failure_reason: str = ""


# ---------------------------------------------------------------------------
# Explanation events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExplanationGeneratedEvent(BaseEvent):
    """ExplanationAgent has generated a trade rationale."""
    explanation: TradeExplanation | None = None


# ---------------------------------------------------------------------------
# Learning events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PositionClosedEvent(BaseEvent):
    """A position has been fully exited."""
    ticker: str = ""
    entry_date: datetime | None = None
    exit_date: datetime | None = None
    realized_pnl: float = 0.0
    return_pct: float = 0.0
    holding_days: int = 0


@dataclass(frozen=True)
class WeeklyReviewReadyEvent(BaseEvent):
    """LearningAgent has completed weekly performance review."""
    summary: str = ""
    recommendations: list[str] = field(default_factory=list)
    proposed_weight_changes: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Convenience: event type registry
# ---------------------------------------------------------------------------

ALL_EVENT_TYPES: dict[str, type[BaseEvent]] = {
    cls.__name__: cls
    for cls in [
        CycleStartEvent, CycleCompleteEvent, SystemHaltEvent,
        DataReadyEvent, DataQualityAlertEvent,
        ThesesUpdatedEvent, MaterialEventDetectedEvent,
        ScoresReadyEvent,
        TargetPortfolioReadyEvent,
        RiskApprovedEvent, RiskVetoEvent, RiskAlertEvent, CircuitBreakerEvent,
        OrderProposedEvent, OrderApprovedEvent, OrderRejectedEvent,
        TradeExecutedEvent, TradeFailedEvent,
        ExplanationGeneratedEvent,
        PositionClosedEvent, WeeklyReviewReadyEvent,
    ]
}
