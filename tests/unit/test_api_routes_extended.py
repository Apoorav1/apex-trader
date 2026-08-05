"""
Extended API route tests — scores, portfolio, trades, performance routes.
Uses the route modules directly to avoid complex mock setup.
"""
from __future__ import annotations

from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Scores routes (direct module tests)
# ---------------------------------------------------------------------------

class TestScoresRouteModule:
    @pytest.mark.asyncio
    async def test_list_scores_empty(self):
        from apex.api.routes.scores import list_scores
        import apex.api.routes.scores as scores_module
        scores_module._scores = {}
        result = await list_scores(min_score=0, max_score=100, limit=100, sort_by="composite")
        assert result == []

    @pytest.mark.asyncio
    async def test_list_scores_with_data(self):
        from apex.api.routes.scores import list_scores
        import apex.api.routes.scores as scores_module
        scores_module._scores = {
            "AAPL": {"ticker": "AAPL", "composite": 75.0, "percentile_rank": 80.0},
            "MSFT": {"ticker": "MSFT", "composite": 65.0, "percentile_rank": 70.0},
        }
        result = await list_scores(min_score=0, max_score=100, limit=100, sort_by="composite")
        assert len(result) == 2
        assert result[0]["ticker"] == "AAPL"  # higher score first

    @pytest.mark.asyncio
    async def test_list_scores_min_filter(self):
        from apex.api.routes.scores import list_scores
        import apex.api.routes.scores as scores_module
        scores_module._scores = {
            "AAPL": {"ticker": "AAPL", "composite": 75.0},
            "MSFT": {"ticker": "MSFT", "composite": 40.0},
        }
        result = await list_scores(min_score=50, max_score=100, limit=100, sort_by="composite")
        assert len(result) == 1
        assert result[0]["ticker"] == "AAPL"

    @pytest.mark.asyncio
    async def test_list_scores_sort_by_ticker(self):
        from apex.api.routes.scores import list_scores
        import apex.api.routes.scores as scores_module
        scores_module._scores = {
            "MSFT": {"ticker": "MSFT", "composite": 65.0},
            "AAPL": {"ticker": "AAPL", "composite": 75.0},
        }
        result = await list_scores(min_score=0, max_score=100, limit=100, sort_by="ticker")
        assert result[0]["ticker"] == "AAPL"

    @pytest.mark.asyncio
    async def test_get_score_found(self):
        from apex.api.routes.scores import get_score
        import apex.api.routes.scores as scores_module
        scores_module._scores = {"AAPL": {"ticker": "AAPL", "composite": 75.0}}
        result = await get_score("aapl")  # lowercase should be uppercased
        assert result["ticker"] == "AAPL"

    @pytest.mark.asyncio
    async def test_get_score_not_found(self):
        from fastapi import HTTPException
        from apex.api.routes.scores import get_score
        import apex.api.routes.scores as scores_module
        scores_module._scores = {}
        with pytest.raises(HTTPException) as exc_info:
            await get_score("NONEXISTENT")
        assert exc_info.value.status_code == 404

    @pytest.mark.asyncio
    async def test_get_score_history(self):
        from apex.api.routes.scores import get_score_history
        result = await get_score_history("AAPL", days=30)
        # Result is either an empty list (no data) or a list of dicts.
        # In CI without a real DB the route gracefully returns an error dict;
        # both cases are acceptable for this unit test.
        assert isinstance(result, list)


# ---------------------------------------------------------------------------
# Portfolio routes (direct module tests)
# ---------------------------------------------------------------------------

class TestPortfolioRouteModule:
    @pytest.mark.asyncio
    async def test_get_portfolio_empty(self):
        from apex.api.routes.portfolio import get_portfolio

        mock_pos_store = AsyncMock()
        mock_pos_store.get_latest_positions = AsyncMock(return_value=([], 0.0, 0.0))

        with patch("apex.api.routes.portfolio.get_position_store", return_value=mock_pos_store):
            result = await get_portfolio()
        assert result["n_positions"] == 0
        assert result["nav"] == 0.0

    @pytest.mark.asyncio
    async def test_get_portfolio_history(self):
        from apex.api.routes.portfolio import get_portfolio_history

        mock_pos_store = AsyncMock()
        mock_pos_store.get_snapshot_history = AsyncMock(return_value=[
            {"timestamp": "2024-01-01", "nav": 100000.0, "cash": 10000.0, "n_positions": 10}
        ])

        with patch("apex.api.routes.portfolio.get_position_store", return_value=mock_pos_store):
            result = await get_portfolio_history(days=30)
        assert len(result) == 1

    @pytest.mark.asyncio
    async def test_get_portfolio_risk(self):
        from apex.api.routes.portfolio import get_portfolio_risk

        mock_nav_tracker = AsyncMock()
        mock_nav_tracker.get_high_water_mark = AsyncMock(return_value=100000.0)
        mock_nav_tracker.get_current_drawdown = AsyncMock(return_value=-0.05)

        mock_pos_store = AsyncMock()
        mock_pos_store.get_latest_positions = AsyncMock(return_value=([], 5000.0, 95000.0))

        with patch("apex.api.routes.portfolio.get_nav_tracker", return_value=mock_nav_tracker):
            with patch("apex.api.routes.portfolio.get_position_store", return_value=mock_pos_store):
                result = await get_portfolio_risk()
        assert "current_drawdown_pct" in result


# ---------------------------------------------------------------------------
# Trades routes (direct module tests)
# ---------------------------------------------------------------------------

class TestTradesRouteModule:
    @pytest.mark.asyncio
    async def test_list_trades_empty(self):
        from apex.api.routes.trades import list_trades

        mock_ts = AsyncMock()
        mock_ts.get_trades = AsyncMock(return_value=(0, []))

        with patch("apex.api.routes.trades.get_trade_store", return_value=mock_ts):
            result = await list_trades(limit=50, offset=0, ticker=None, side=None)
        assert result["total"] == 0
        assert result["trades"] == []

    @pytest.mark.asyncio
    async def test_get_pending_orders(self):
        from apex.api.routes.trades import list_pending_trades

        mock_ts = AsyncMock()
        mock_ts.get_pending_orders = AsyncMock(return_value=[])

        with patch("apex.api.routes.trades.get_trade_store", return_value=mock_ts):
            result = await list_pending_trades()
        assert isinstance(result, list)


# ---------------------------------------------------------------------------
# Performance routes (direct module tests)
# ---------------------------------------------------------------------------

class TestPerformanceRouteModule:
    @pytest.mark.asyncio
    async def test_get_performance(self):
        from apex.api.routes.performance import get_performance

        mock_nav = AsyncMock()
        mock_nav.get_performance_summary = AsyncMock(return_value={
            "total_return": 5.0, "sharpe_ratio": 1.2, "max_drawdown": -8.5,
        })

        with patch("apex.api.routes.performance.get_nav_tracker", return_value=mock_nav):
            result = await get_performance(period="ytd")
        assert "total_return" in result
        assert "period" in result

    @pytest.mark.asyncio
    async def test_get_daily_returns(self):
        from apex.api.routes.performance import get_daily_returns

        mock_nav = AsyncMock()
        mock_nav.get_equity_curve = AsyncMock(return_value=[
            {"date": "2024-01-01", "nav": 100000.0, "daily_return": 0.01}
        ])

        with patch("apex.api.routes.performance.get_nav_tracker", return_value=mock_nav):
            result = await get_daily_returns(days=30)
        assert len(result) == 1

    @pytest.mark.asyncio
    async def test_get_attribution(self):
        from apex.api.routes.performance import get_attribution
        result = await get_attribution()
        assert "factor_attribution" in result
        assert "sector_attribution" in result


# ---------------------------------------------------------------------------
# Risk routes (direct module tests)
# ---------------------------------------------------------------------------

class TestRiskRouteModule:
    @pytest.mark.asyncio
    async def test_get_risk_metrics(self):
        from apex.api.routes.risk import get_risk_metrics
        result = await get_risk_metrics()
        assert isinstance(result, dict)
        assert "as_of" in result

    @pytest.mark.asyncio
    async def test_get_stress_tests(self):
        from apex.api.routes.risk import get_stress_tests
        result = await get_stress_tests()
        assert "scenarios" in result

    @pytest.mark.asyncio
    async def test_get_circuit_breaker(self):
        from apex.api.routes.risk import get_circuit_breaker
        import apex.api.routes.risk as risk_module
        risk_module._risk_agent = None
        result = await get_circuit_breaker()
        assert "halted" in result
        assert result["halted"] is False

    @pytest.mark.asyncio
    async def test_get_circuit_breaker_with_agent(self):
        from apex.api.routes.risk import get_circuit_breaker
        import apex.api.routes.risk as risk_module
        mock_agent = MagicMock()
        mock_agent._circuit_breaker.is_halted.return_value = True
        risk_module._risk_agent = mock_agent
        result = await get_circuit_breaker()
        assert result["halted"] is True
        risk_module._risk_agent = None  # cleanup
