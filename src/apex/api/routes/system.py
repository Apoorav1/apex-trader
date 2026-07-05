"""System routes — health, cycle trigger, halt."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, HTTPException

router = APIRouter()

_orchestrator: Any = None
_last_cycle_result: dict[str, Any] = {}


def set_orchestrator(orch: Any) -> None:
    global _orchestrator
    _orchestrator = orch


@router.get("/status")
async def get_system_status() -> dict[str, Any]:
    """System health status — all agents, config, environment."""
    import os
    agent_health = {}
    if _orchestrator is not None:
        agent_health = await _orchestrator.health_check()

    return {
        "status": "ok",
        "version": "1.0.0",
        "environment": os.environ.get("APEX_ENV", "paper"),
        "paper_trading_only": os.environ.get("PAPER_TRADING_ONLY", "true") == "true",
        "human_approval_required": True,
        "agents": agent_health,
        "last_cycle": _last_cycle_result,
        "timestamp": datetime.utcnow().isoformat(),
    }


@router.post("/run-cycle")
async def trigger_cycle(trigger: str = "manual") -> dict[str, Any]:
    """Manually trigger a full trading cycle."""
    if _orchestrator is None:
        raise HTTPException(
            status_code=503,
            detail="Orchestrator not initialized. Start the APEX worker first.",
        )
    try:
        state = await _orchestrator.run_cycle(trigger=trigger)
        result = {
            "status": "complete",
            "trades_executed": len(state.executed_orders),
            "trades_pending_approval": len(state.pending_approval),
            "errors": state.errors,
            "warnings": state.warnings,
            "halted": state.halted,
            "cycle_duration_seconds": (
                (state.cycle_end - state.cycle_start).total_seconds()
                if state.cycle_end and state.cycle_start else None
            ),
            "timestamp": datetime.utcnow().isoformat(),
        }
        _last_cycle_result.update(result)
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/halt")
async def emergency_halt(reason: str = "manual_halt") -> dict[str, Any]:
    """Emergency halt — stops all trading immediately."""
    from apex.core.bus import get_bus
    from apex.core.events import SystemHaltEvent

    bus = get_bus()
    await bus.publish(
        SystemHaltEvent(
            source_agent="api",
            reason=reason,
            triggered_by="human",
        )
    )
    return {
        "status": "halted",
        "reason": reason,
        "timestamp": datetime.utcnow().isoformat(),
        "message": "System halt triggered. Restart the APEX worker to resume.",
    }
