"""
Tests for apex.core.events — event system.
"""
from __future__ import annotations

from datetime import datetime
from uuid import UUID

import pytest

from apex.core.events import (
    ALL_EVENT_TYPES,
    BaseEvent,
    CircuitBreakerEvent,
    CycleCompleteEvent,
    CycleStartEvent,
    DataQualityAlertEvent,
    DataReadyEvent,
    ExplanationGeneratedEvent,
    MaterialEventDetectedEvent,
    OrderApprovedEvent,
    OrderProposedEvent,
    OrderRejectedEvent,
    PositionClosedEvent,
    RiskAlertEvent,
    RiskApprovedEvent,
    RiskVetoEvent,
    ScoresReadyEvent,
    SystemHaltEvent,
    TargetPortfolioReadyEvent,
    ThesesUpdatedEvent,
    TradeExecutedEvent,
    TradeFailedEvent,
    WeeklyReviewReadyEvent,
)


# ---------------------------------------------------------------------------
# BaseEvent
# ---------------------------------------------------------------------------

class TestBaseEvent:
    def test_auto_event_id(self):
        e = CycleStartEvent(source_agent="test")
        assert isinstance(e.event_id, UUID)

    def test_auto_correlation_id(self):
        e = CycleStartEvent(source_agent="test")
        assert isinstance(e.correlation_id, UUID)

    def test_auto_timestamp(self):
        e = CycleStartEvent(source_agent="test")
        assert isinstance(e.timestamp, datetime)

    def test_event_type_property(self):
        e = CycleStartEvent(source_agent="test")
        assert e.event_type == "CycleStartEvent"

    def test_immutable(self):
        e = SystemHaltEvent(source_agent="test", reason="halt")
        with pytest.raises((AttributeError, TypeError)):
            e.reason = "changed"  # type: ignore

    def test_unique_ids_per_instance(self):
        e1 = CycleStartEvent(source_agent="test")
        e2 = CycleStartEvent(source_agent="test")
        assert e1.event_id != e2.event_id


# ---------------------------------------------------------------------------
# System lifecycle events
# ---------------------------------------------------------------------------

class TestLifecycleEvents:
    def test_cycle_start_defaults(self):
        e = CycleStartEvent(source_agent="orchestrator")
        assert e.source_agent == "orchestrator"
        assert e.trigger == "scheduled"

    def test_cycle_complete_defaults(self):
        e = CycleCompleteEvent(source_agent="orchestrator")
        assert e.trades_executed == 0
        assert e.trades_pending_approval == 0
        assert e.errors == []

    def test_system_halt_event(self):
        e = SystemHaltEvent(source_agent="circuit_breaker", reason="loss exceeded", triggered_by="circuit_breaker")
        assert e.reason == "loss exceeded"
        assert e.event_type == "SystemHaltEvent"

    def test_cycle_complete_with_trades(self):
        e = CycleCompleteEvent(source_agent="orchestrator", trades_executed=3, nav=105_000.0)
        assert e.trades_executed == 3
        assert e.nav == 105_000.0


# ---------------------------------------------------------------------------
# Data events
# ---------------------------------------------------------------------------

class TestDataEvents:
    def test_data_ready_defaults(self):
        e = DataReadyEvent(source_agent="market_data", universe_size=100)
        assert e.universe_size == 100
        assert e.data_quality_avg == 1.0

    def test_data_quality_alert(self):
        e = DataQualityAlertEvent(
            source_agent="market_data",
            affected_tickers=["AAPL", "MSFT"],
            quality_scores={"AAPL": 0.5, "MSFT": 0.6},
        )
        assert len(e.affected_tickers) == 2
        assert e.action_taken == "excluded_from_cycle"


# ---------------------------------------------------------------------------
# Research events
# ---------------------------------------------------------------------------

class TestResearchEvents:
    def test_theses_updated(self):
        e = ThesesUpdatedEvent(
            source_agent="research",
            tickers_updated=["AAPL"],
            tickers_added=["NVDA"],
        )
        assert "AAPL" in e.tickers_updated
        assert "NVDA" in e.tickers_added

    def test_material_event(self):
        e = MaterialEventDetectedEvent(
            source_agent="research",
            ticker="AAPL",
            event_type="earnings",
            severity="high",
        )
        assert e.ticker == "AAPL"
        assert e.severity == "high"


# ---------------------------------------------------------------------------
# Scoring events
# ---------------------------------------------------------------------------

class TestScoringEvents:
    def test_scores_ready(self):
        e = ScoresReadyEvent(
            source_agent="scoring",
            universe_size=50,
            avg_composite_score=65.0,
        )
        assert e.universe_size == 50
        assert e.scores == {}


# ---------------------------------------------------------------------------
# Portfolio events
# ---------------------------------------------------------------------------

class TestPortfolioEvents:
    def test_target_portfolio_ready(self):
        e = TargetPortfolioReadyEvent(
            source_agent="portfolio",
            current_nav=100_000.0,
            rebalance_required=True,
            estimated_turnover=0.15,
            method_used="black_litterman",
        )
        assert e.current_nav == 100_000.0
        assert e.estimated_turnover == 0.15


# ---------------------------------------------------------------------------
# Risk events
# ---------------------------------------------------------------------------

class TestRiskEvents:
    def test_risk_approved(self):
        e = RiskApprovedEvent(source_agent="risk")
        assert e.result is None

    def test_risk_veto(self):
        e = RiskVetoEvent(
            source_agent="risk",
            veto_reasons=["VaR too high", "sector concentration"],
        )
        assert len(e.veto_reasons) == 2

    def test_risk_alert(self):
        e = RiskAlertEvent(
            source_agent="risk",
            metric="var_99",
            current_value=0.05,
            threshold=0.03,
            severity="critical",
        )
        assert e.current_value == 0.05
        assert e.severity == "critical"

    def test_circuit_breaker_event(self):
        e = CircuitBreakerEvent(
            source_agent="circuit_breaker",
            trigger="Daily loss limit breached",
            trigger_value=-0.025,
            threshold=-0.02,
        )
        assert e.trigger_value == -0.025
        assert e.threshold == -0.02


# ---------------------------------------------------------------------------
# Order/Trade events
# ---------------------------------------------------------------------------

class TestOrderEvents:
    def test_order_proposed(self):
        e = OrderProposedEvent(source_agent="trading")
        assert e.order is None

    def test_order_approved(self):
        e = OrderApprovedEvent(source_agent="trading", approved_by="human")
        assert e.approved_by == "human"

    def test_order_rejected(self):
        e = OrderRejectedEvent(source_agent="trading", reason="risk veto")
        assert e.reason == "risk veto"

    def test_trade_executed(self):
        e = TradeExecutedEvent(
            source_agent="trading",
            fill_price=152.5,
            shares_filled=100,
            commission=0.0,
            slippage_bps=2.0,
        )
        assert e.fill_price == 152.5
        assert e.shares_filled == 100

    def test_trade_failed(self):
        e = TradeFailedEvent(source_agent="trading", failure_reason="rejected by broker")
        assert e.failure_reason == "rejected by broker"


# ---------------------------------------------------------------------------
# Performance/learning events
# ---------------------------------------------------------------------------

class TestPerformanceEvents:
    def test_position_closed(self):
        e = PositionClosedEvent(
            source_agent="trading",
            ticker="AAPL",
            realized_pnl=500.0,
            return_pct=0.05,
            holding_days=30,
        )
        assert e.ticker == "AAPL"
        assert e.return_pct == 0.05

    def test_weekly_review(self):
        e = WeeklyReviewReadyEvent(
            source_agent="learning",
            summary="Good week",
            recommendations=["Reduce tech exposure"],
        )
        assert len(e.recommendations) == 1


# ---------------------------------------------------------------------------
# ALL_EVENT_TYPES registry
# ---------------------------------------------------------------------------

class TestAllEventTypes:
    def test_all_types_registered(self):
        assert len(ALL_EVENT_TYPES) >= 15

    def test_can_instantiate_all(self):
        for name, cls in ALL_EVENT_TYPES.items():
            instance = cls(source_agent="test")
            # Some events have event_type as a field (e.g. MaterialEventDetectedEvent)
            # others rely on the BaseEvent property. Both should be valid strings.
            assert isinstance(instance.event_type, str)

    def test_key_types_present(self):
        expected = {
            "CycleStartEvent", "SystemHaltEvent", "CircuitBreakerEvent",
            "TradeExecutedEvent", "RiskApprovedEvent",
        }
        assert expected.issubset(set(ALL_EVENT_TYPES.keys()))
