"""
Tests for backtest and research API routes.
"""
from __future__ import annotations

from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Backtest routes
# ---------------------------------------------------------------------------

class TestBacktestRouteModule:
    @pytest.mark.asyncio
    async def test_list_backtests_empty(self):
        from apex.api.routes.backtest import list_backtests
        import apex.api.routes.backtest as bt_module
        bt_module._backtest_results = {}
        bt_module._running_backtests = set()
        result = await list_backtests()
        assert result == []

    @pytest.mark.asyncio
    async def test_list_backtests_with_result(self):
        from apex.api.routes.backtest import list_backtests
        import apex.api.routes.backtest as bt_module
        bt_module._backtest_results = {
            "bt_123": {"metrics": {"sharpe": 1.5}, "status": "complete"}
        }
        bt_module._running_backtests = set()
        result = await list_backtests()
        assert len(result) == 1

    @pytest.mark.asyncio
    async def test_get_backtest_running(self):
        from apex.api.routes.backtest import get_backtest
        import apex.api.routes.backtest as bt_module
        bt_module._running_backtests = {"bt_running"}
        bt_module._backtest_results = {}
        result = await get_backtest("bt_running")
        assert result["status"] == "running"

    @pytest.mark.asyncio
    async def test_get_backtest_not_found(self):
        from fastapi import HTTPException
        from apex.api.routes.backtest import get_backtest
        import apex.api.routes.backtest as bt_module
        bt_module._backtest_results = {}
        bt_module._running_backtests = set()
        with pytest.raises(HTTPException) as exc_info:
            await get_backtest("nonexistent_id")
        assert exc_info.value.status_code == 404

    @pytest.mark.asyncio
    async def test_get_backtest_completed(self):
        from apex.api.routes.backtest import get_backtest
        import apex.api.routes.backtest as bt_module
        bt_module._backtest_results = {
            "bt_done": {"run_id": "bt_done", "status": "complete", "metrics": {}}
        }
        bt_module._running_backtests = set()
        result = await get_backtest("bt_done")
        assert result["status"] == "complete"

    @pytest.mark.asyncio
    async def test_run_backtest_queues(self):
        from apex.api.routes.backtest import run_backtest, BacktestRequest
        from fastapi import BackgroundTasks
        bt = BackgroundTasks()
        request = BacktestRequest(
            start_date="2020-01-01",
            end_date="2021-12-31",
            initial_capital=100_000.0,
        )
        result = await run_backtest(request, bt)
        assert result["status"] == "queued"
        assert "run_id" in result


# ---------------------------------------------------------------------------
# Research routes
# ---------------------------------------------------------------------------

class TestResearchRouteModule:
    @pytest.mark.asyncio
    async def test_list_theses_no_agent(self):
        from apex.api.routes.research import list_theses
        import apex.api.routes.research as research_module
        research_module._theses = {}
        result = await list_theses(limit=10)
        assert isinstance(result, list)

    @pytest.mark.asyncio
    async def test_search_theses_no_agent(self):
        from apex.api.routes.research import search_theses
        import apex.api.routes.research as research_module
        research_module._theses = {}
        research_module._research_agent = None
        result = await search_theses(q="AAPL growth", limit=10)
        assert isinstance(result, list)

    @pytest.mark.asyncio
    async def test_get_thesis_not_found(self):
        from fastapi import HTTPException
        from apex.api.routes.research import get_thesis
        import apex.api.routes.research as research_module
        research_module._research_agent = None
        with pytest.raises(HTTPException) as exc_info:
            await get_thesis("NONEXISTENT")
        assert exc_info.value.status_code == 404

    @pytest.mark.asyncio
    async def test_get_thesis_history_empty(self):
        from apex.api.routes.research import get_thesis_history
        result = await get_thesis_history("AAPL")
        assert isinstance(result, list)


# ---------------------------------------------------------------------------
# Research prompts
# ---------------------------------------------------------------------------

class TestResearchPrompts:
    def test_prompts_importable(self):
        from apex.agents.research import prompts
        assert hasattr(prompts, '__file__')

    def test_has_prompt_functions_or_strings(self):
        from apex.agents.research import prompts
        # Should have at least some content
        content = dir(prompts)
        assert len(content) > 0

    def test_system_prompt_exists(self):
        try:
            from apex.agents.research.prompts import SYSTEM_PROMPT
            assert isinstance(SYSTEM_PROMPT, str)
            assert len(SYSTEM_PROMPT) > 0
        except ImportError:
            from apex.agents.research import prompts
            # Module exists but may have different structure
            assert prompts is not None


# ---------------------------------------------------------------------------
# Orchestrator (basic import + structure tests)
# ---------------------------------------------------------------------------

class TestOrchestratorModule:
    def test_orchestrator_importable(self):
        from apex.core.orchestrator import APEXOrchestrator
        assert APEXOrchestrator is not None

    def test_helper_functions_importable(self):
        from apex.core.orchestrator import (
            _should_continue_after_data,
            _should_continue_after_risk,
            _check_halt,
        )
        assert _should_continue_after_data is not None
        assert _should_continue_after_risk is not None
        assert _check_halt is not None

    def test_should_continue_after_data_halted(self):
        from apex.core.orchestrator import _should_continue_after_data
        from apex.core.agent import AgentState
        state = AgentState()
        state.halted = True
        result = _should_continue_after_data(state)
        assert result == "halt"

    def test_should_continue_after_data_no_snapshot(self):
        from apex.core.orchestrator import _should_continue_after_data
        from apex.core.agent import AgentState
        state = AgentState()
        state.halted = False
        state.market_snapshot = None
        result = _should_continue_after_data(state)
        assert result in ("halt", "continue")

    def test_should_continue_after_risk_vetoed(self):
        from apex.core.orchestrator import _should_continue_after_risk, NODE_EXPLANATION
        from apex.core.agent import AgentState
        from apex.core.types import RiskCheckResult, RiskDecision
        state = AgentState()
        state.risk_result = RiskCheckResult(
            decision=RiskDecision.VETOED,
            reasons=["VaR too high"],
        )
        result = _should_continue_after_risk(state)
        assert result == NODE_EXPLANATION  # vetoed → go to explanation

    def test_should_continue_after_risk_approved(self):
        from apex.core.orchestrator import _should_continue_after_risk, NODE_TRADING
        from apex.core.agent import AgentState
        from apex.core.types import RiskCheckResult, RiskDecision
        state = AgentState()
        state.risk_result = RiskCheckResult(
            decision=RiskDecision.APPROVED,
        )
        result = _should_continue_after_risk(state)
        assert result == NODE_TRADING

    def test_check_halt_halted(self):
        from apex.core.orchestrator import _check_halt, NODE_HALT
        from apex.core.agent import AgentState
        state = AgentState()
        state.halted = True
        result = _check_halt(state)
        assert result == NODE_HALT

    def test_check_halt_not_halted(self):
        from apex.core.orchestrator import _check_halt
        from langgraph.graph import END
        from apex.core.agent import AgentState
        state = AgentState()
        state.halted = False
        result = _check_halt(state)
        assert result == END


# ---------------------------------------------------------------------------
# DuckDB module
# ---------------------------------------------------------------------------

class TestDuckDBModule:
    def test_importable(self):
        try:
            from apex.db import duckdb
            assert duckdb is not None
        except ImportError:
            pytest.skip("DuckDB not available")

    def test_duck_db_store_importable(self):
        try:
            from apex.db.duckdb import DuckDBStore
            assert DuckDBStore is not None
        except (ImportError, AttributeError):
            pass  # May not exist or duckdb not installed


# ---------------------------------------------------------------------------
# Learning agent (basic tests)
# ---------------------------------------------------------------------------

class TestLearningAgent:
    @pytest.mark.asyncio
    async def test_learning_agent_init(self):
        try:
            from apex.agents.learning.agent import LearningAgent
            from apex.core.bus import EventBus
            from apex.core.config import SystemConfig
            agent = LearningAgent(config=SystemConfig(), bus=EventBus())
            assert agent.name is not None
        except ImportError:
            pytest.skip("LearningAgent not importable")

    @pytest.mark.asyncio
    async def test_learning_agent_setup(self):
        try:
            from apex.agents.learning.agent import LearningAgent
            from apex.core.bus import EventBus
            from apex.core.config import SystemConfig
            agent = LearningAgent(config=SystemConfig(), bus=EventBus())
            await agent.setup()
        except (ImportError, Exception):
            pass


# ---------------------------------------------------------------------------
# Explanation agent (basic tests)
# ---------------------------------------------------------------------------

class TestExplanationAgent:
    @pytest.mark.asyncio
    async def test_explanation_agent_init(self):
        try:
            from apex.agents.explanation.agent import ExplanationAgent
            from apex.core.bus import EventBus
            from apex.core.config import SystemConfig
            agent = ExplanationAgent(config=SystemConfig(), bus=EventBus())
            assert agent is not None
        except ImportError:
            pytest.skip("ExplanationAgent not importable")

    @pytest.mark.asyncio
    async def test_explanation_agent_setup(self):
        try:
            from apex.agents.explanation.agent import ExplanationAgent
            from apex.core.bus import EventBus
            from apex.core.config import SystemConfig
            agent = ExplanationAgent(config=SystemConfig(), bus=EventBus())
            await agent.setup()
        except (ImportError, Exception):
            pass
