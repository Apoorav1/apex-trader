"""Risk routes — current risk metrics, stress tests, circuit breaker status."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter

router = APIRouter()

_risk_metrics: dict[str, Any] = {}
_risk_agent: Any = None


def set_risk_agent(agent: Any) -> None:
    global _risk_agent
    _risk_agent = agent


@router.get("")
async def get_risk_metrics() -> dict[str, Any]:
    """Current portfolio risk metrics."""
    # Return the latest RiskMetrics from the agent's cached result if available
    if _risk_agent is not None and hasattr(_risk_agent, "last_risk_result") and _risk_agent.last_risk_result is not None:
        result = _risk_agent.last_risk_result
        return {
            "var_95": getattr(result, "var_95", None),
            "var_99": getattr(result, "var_99", None),
            "expected_shortfall_95": getattr(result, "expected_shortfall_95", None),
            "portfolio_volatility": getattr(result, "portfolio_volatility", None),
            "max_drawdown_30d": getattr(result, "max_drawdown_30d", None),
            "concentration_hhi": getattr(result, "concentration_hhi", None),
            "beta": getattr(result, "beta", None),
            "circuit_breaker_triggered": getattr(result, "circuit_breaker_triggered", False),
            "approved": getattr(result, "approved", None),
            "rejection_reasons": getattr(result, "rejection_reasons", []),
            "as_of": datetime.utcnow().isoformat(),
        }
    return {
        **_risk_metrics,
        "as_of": datetime.utcnow().isoformat(),
        "note": "Risk metrics populated after each cycle.",
    }


@router.get("/stress-tests")
async def get_stress_tests() -> dict[str, Any]:
    """Latest stress test results."""
    return {
        "scenarios": {
            "gfc_2008": None,
            "covid_2020": None,
            "rate_hike_2022": None,
            "dot_com_2000": None,
            "black_monday_1987": None,
        },
        "note": "Stress tests run weekly and after large rebalances.",
    }


@router.get("/circuit-breaker")
async def get_circuit_breaker() -> dict[str, Any]:
    """Circuit breaker status."""
    halted = False
    if _risk_agent is not None and hasattr(_risk_agent, "_circuit_breaker"):
        halted = _risk_agent._circuit_breaker.is_halted()
    return {
        "halted": halted,
        "as_of": datetime.utcnow().isoformat(),
    }
