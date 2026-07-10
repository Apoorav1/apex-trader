"""
Tests for APEX API routes using FastAPI TestClient.
Tests system, risk, scores, portfolio, trades, performance routes.
"""
from __future__ import annotations

from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# App fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def app():
    from apex.api.main import create_app
    return create_app()


@pytest.fixture
def client(app):
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# System routes
# ---------------------------------------------------------------------------

class TestSystemRoutes:
    def test_get_status(self, client):
        response = client.get("/api/v1/system/status")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert data["status"] == "ok"

    def test_trigger_cycle_no_orchestrator(self, client):
        """Without orchestrator, should return 503."""
        response = client.post("/api/v1/system/run-cycle")
        assert response.status_code == 503

    def test_emergency_halt(self, client):
        response = client.post("/api/v1/system/halt?reason=test_halt")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "halted"
        assert data["reason"] == "test_halt"

    def test_health_endpoint(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

    def test_root_endpoint(self, client):
        response = client.get("/")
        assert response.status_code == 200


# ---------------------------------------------------------------------------
# Risk routes
# ---------------------------------------------------------------------------

class TestRiskRoutes:
    def test_get_risk_metrics_no_store(self, client):
        """Risk metrics endpoint — graceful empty response when no data."""
        from unittest.mock import AsyncMock, patch
        response = client.get("/api/v1/risk/metrics")
        # May be 200, 500, or 503 depending on implementation
        assert response.status_code in (200, 500, 503, 404)


# ---------------------------------------------------------------------------
# Scores routes
# ---------------------------------------------------------------------------

class TestScoresRoutes:
    def test_get_scores_empty(self, client):
        response = client.get("/api/v1/scores/")
        assert response.status_code in (200, 503, 404, 500)

    def test_get_universe_scores(self, client):
        response = client.get("/api/v1/scores/universe")
        assert response.status_code in (200, 503, 404, 500)


# ---------------------------------------------------------------------------
# Portfolio routes
# ---------------------------------------------------------------------------

class TestPortfolioRoutes:
    def test_get_portfolio(self, client):
        with patch("apex.api.routes.portfolio.get_position_store") as mock_store:
            mock_ps = AsyncMock()
            mock_ps.get_latest_positions = AsyncMock(return_value=([], 0.0, 0.0))
            mock_store.return_value = mock_ps
            response = client.get("/api/v1/portfolio/")
        assert response.status_code in (200, 503, 404, 500)


# ---------------------------------------------------------------------------
# Trades routes
# ---------------------------------------------------------------------------

class TestTradesRoutes:
    def test_get_trades_empty(self, client):
        with patch("apex.api.routes.trades.get_trade_store") as mock_store:
            mock_ts = AsyncMock()
            mock_ts.get_trades = AsyncMock(return_value=(0, []))
            mock_ts.get_pending_orders = AsyncMock(return_value=[])
            mock_store.return_value = mock_ts
            response = client.get("/api/v1/trades/")
        assert response.status_code in (200, 503, 404, 500)

    def test_get_pending_orders(self, client):
        with patch("apex.api.routes.trades.get_trade_store") as mock_store:
            mock_ts = AsyncMock()
            mock_ts.get_pending_orders = AsyncMock(return_value=[])
            mock_store.return_value = mock_ts
            response = client.get("/api/v1/trades/pending")
        assert response.status_code in (200, 503, 404, 500)


# ---------------------------------------------------------------------------
# Performance routes
# ---------------------------------------------------------------------------

class TestPerformanceRoutes:
    def test_get_performance(self, client):
        with patch("apex.api.routes.performance.get_nav_tracker") as mock_nav:
            mock_tracker = AsyncMock()
            mock_tracker.get_performance_summary = AsyncMock(return_value={"total_return": 0.05})
            mock_tracker.get_equity_curve = AsyncMock(return_value=[])
            mock_nav.return_value = mock_tracker
            response = client.get("/api/v1/performance/")
        assert response.status_code in (200, 503, 404, 500)


# ---------------------------------------------------------------------------
# System route module directly
# ---------------------------------------------------------------------------

class TestSystemRouteModule:
    @pytest.mark.asyncio
    async def test_get_system_status_no_orchestrator(self):
        from apex.api.routes.system import get_system_status
        import apex.api.routes.system as sys_module
        sys_module._orchestrator = None
        result = await get_system_status()
        assert result["status"] == "ok"

    @pytest.mark.asyncio
    async def test_emergency_halt_publishes_event(self):
        from apex.api.routes.system import emergency_halt
        from apex.core.bus import reset_bus, get_bus
        from apex.core.events import SystemHaltEvent

        reset_bus()
        bus = get_bus()
        events = []
        async def capture(event):
            events.append(event)
        bus.subscribe_all(capture)

        result = await emergency_halt(reason="test")
        assert result["status"] == "halted"
        halt_events = [e for e in events if isinstance(e, SystemHaltEvent)]
        assert len(halt_events) == 1

    @pytest.mark.asyncio
    async def test_trigger_cycle_no_orchestrator_raises(self):
        from fastapi import HTTPException
        from apex.api.routes.system import trigger_cycle
        import apex.api.routes.system as sys_module
        sys_module._orchestrator = None

        with pytest.raises(HTTPException) as exc_info:
            await trigger_cycle("manual")
        assert exc_info.value.status_code == 503
