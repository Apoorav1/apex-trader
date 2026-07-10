"""
Tests for apex.db.store and apex.db.audit.
"""
from __future__ import annotations

import json
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from apex.db.store import get_nav_tracker, get_position_store, get_trade_store
from apex.db.nav_tracker import NAVTracker
from apex.db.position_store import PositionStore
from apex.db.trade_store import TradeStore


# ---------------------------------------------------------------------------
# db.store singletons
# ---------------------------------------------------------------------------

class TestDbStore:
    def test_get_position_store_returns_instance(self):
        # Reset singleton
        import apex.db.store as store_module
        store_module._position_store = None
        result = get_position_store()
        assert isinstance(result, PositionStore)

    def test_get_position_store_returns_singleton(self):
        p1 = get_position_store()
        p2 = get_position_store()
        assert p1 is p2

    def test_get_trade_store_returns_instance(self):
        import apex.db.store as store_module
        store_module._trade_store = None
        result = get_trade_store()
        assert isinstance(result, TradeStore)

    def test_get_trade_store_returns_singleton(self):
        t1 = get_trade_store()
        t2 = get_trade_store()
        assert t1 is t2

    def test_get_nav_tracker_returns_instance(self):
        import apex.db.store as store_module
        store_module._nav_tracker = None
        result = get_nav_tracker()
        assert isinstance(result, NAVTracker)

    def test_get_nav_tracker_returns_singleton(self):
        n1 = get_nav_tracker()
        n2 = get_nav_tracker()
        assert n1 is n2


# ---------------------------------------------------------------------------
# AuditLogger
# ---------------------------------------------------------------------------

class TestAuditLogger:
    @pytest.fixture
    def audit_logger(self, tmp_path):
        from apex.db.audit import AuditLogger
        return AuditLogger(jsonl_path=str(tmp_path / "audit.jsonl"))

    def test_init_creates_directory(self, tmp_path):
        from apex.db.audit import AuditLogger
        jsonl_path = tmp_path / "subdir" / "audit.jsonl"
        AuditLogger(jsonl_path=str(jsonl_path))
        assert jsonl_path.parent.exists()

    def test_write_jsonl(self, audit_logger):
        """JSONL file should be written immediately."""
        record = {
            "id": "test-id",
            "event_time": "2024-01-01T00:00:00",
            "event_type": "trade.submitted",
            "agent_name": "trading_agent",
            "action": "BUY AAPL",
            "details": {"shares": 100},
            "git_sha": "abc123",
            "entity_id": None, "entity_type": None,
            "session_id": None, "correlation_id": None,
        }
        audit_logger._write_jsonl(record)
        path = audit_logger._jsonl_path
        assert path.exists()
        content = path.read_text()
        parsed = json.loads(content.strip())
        assert parsed["event_type"] == "trade.submitted"

    def test_write_jsonl_appends(self, audit_logger):
        """Multiple writes should append to the file."""
        for i in range(3):
            audit_logger._write_jsonl({"id": f"event-{i}", "data": i})
        lines = audit_logger._jsonl_path.read_text().strip().split("\n")
        assert len(lines) == 3

    @pytest.mark.asyncio
    async def test_log_writes_jsonl(self, audit_logger):
        """log() should write to JSONL even if Postgres fails."""
        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)

        @asynccontextmanager
        async def mock_get_session():
            yield mock_session

        with patch("apex.db.audit.get_session", mock_get_session):
            await audit_logger.log(
                event_type="trade.submitted",
                agent_name="trading_agent",
                action="Submitted BUY AAPL",
                details={"ticker": "AAPL", "shares": 100},
            )

        assert audit_logger._jsonl_path.exists()
        content = audit_logger._jsonl_path.read_text()
        assert "trade.submitted" in content

    @pytest.mark.asyncio
    async def test_log_with_all_params(self, audit_logger):
        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)

        @asynccontextmanager
        async def mock_get_session():
            yield mock_session

        with patch("apex.db.audit.get_session", mock_get_session):
            await audit_logger.log(
                event_type="risk.veto",
                agent_name="risk_agent",
                action="Vetoed portfolio rebalance",
                details={"reason": "VaR too high"},
                entity_id="trade-123",
                entity_type="trade",
                session_id="session-456",
                correlation_id="corr-789",
            )

        content = audit_logger._jsonl_path.read_text()
        parsed = json.loads(content.strip())
        assert parsed["entity_id"] == "trade-123"
        assert parsed["correlation_id"] == "corr-789"

    @pytest.mark.asyncio
    async def test_query_recent_returns_empty_on_error(self, audit_logger):
        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = []
        mock_session.execute = AsyncMock(return_value=mock_result)

        @asynccontextmanager
        async def mock_get_session():
            yield mock_session

        with patch("apex.db.audit.get_session", mock_get_session):
            result = await audit_logger.query_recent(limit=10)
        assert result == []

    @pytest.mark.asyncio
    async def test_query_by_entity(self, audit_logger):
        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = []
        mock_session.execute = AsyncMock(return_value=mock_result)

        @asynccontextmanager
        async def mock_get_session():
            yield mock_session

        with patch("apex.db.audit.get_session", mock_get_session):
            result = await audit_logger.query_by_entity("trade-123")
        assert result == []

    @pytest.mark.asyncio
    async def test_query_by_event_type(self, audit_logger):
        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = []
        mock_session.execute = AsyncMock(return_value=mock_result)

        @asynccontextmanager
        async def mock_get_session():
            yield mock_session

        with patch("apex.db.audit.get_session", mock_get_session):
            result = await audit_logger.query_by_event_type("trade.submitted")
        assert result == []


# ---------------------------------------------------------------------------
# _resolve_git_sha
# ---------------------------------------------------------------------------

class TestResolveGitSha:
    def test_returns_string(self):
        from apex.db.audit import _resolve_git_sha
        import apex.db.audit as audit_module
        audit_module._GIT_SHA = None  # reset cache
        result = _resolve_git_sha()
        assert isinstance(result, str)
        assert len(result) > 0

    def test_uses_env_var(self):
        from apex.db.audit import _resolve_git_sha
        import apex.db.audit as audit_module
        audit_module._GIT_SHA = None  # reset cache
        with patch.dict(os.environ, {"GIT_SHA": "abc123def"}):
            result = _resolve_git_sha()
        assert result == "abc123def"

    def test_cached_after_first_call(self):
        from apex.db.audit import _resolve_git_sha
        import apex.db.audit as audit_module
        audit_module._GIT_SHA = "cached_sha"
        result = _resolve_git_sha()
        assert result == "cached_sha"


# ---------------------------------------------------------------------------
# get_audit_logger singleton
# ---------------------------------------------------------------------------

class TestGetAuditLogger:
    def test_returns_singleton(self, tmp_path):
        from apex.db.audit import get_audit_logger, AuditLogger
        import apex.db.audit as audit_module
        audit_module._default_audit_logger = None  # reset
        l1 = get_audit_logger(jsonl_path=str(tmp_path / "a.jsonl"))
        l2 = get_audit_logger(jsonl_path=str(tmp_path / "b.jsonl"))
        assert l1 is l2

    def test_returns_audit_logger_instance(self, tmp_path):
        from apex.db.audit import get_audit_logger, AuditLogger
        import apex.db.audit as audit_module
        audit_module._default_audit_logger = None
        result = get_audit_logger(jsonl_path=str(tmp_path / "audit.jsonl"))
        assert isinstance(result, AuditLogger)
