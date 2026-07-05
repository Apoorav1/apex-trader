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
    if _risk_agent is not None:
        # TODO: return latest cached RiskMetrics from agent
        pass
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
