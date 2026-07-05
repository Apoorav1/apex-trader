"""
Append-only audit logger for APEX.

Every significant system event is written to two durable sinks:
1. PostgreSQL ``audit_log`` table — queryable, indexed, relational
2. JSONL flat file — simple backup that survives DB outages

The git SHA is embedded in every record for code-version traceability.
It is read from the ``GIT_SHA`` environment variable (set by the CI/CD
pipeline or ``make run``) or computed on-the-fly via subprocess.

Design rules
------------
- Audit records are NEVER modified or deleted after insertion.
- All writes are async-safe (one coroutine per write).
- The JSONL file is written atomically per-line (line-buffered).
- If the PostgreSQL write fails, the JSONL write still proceeds (best-effort
  dual-write; operator should monitor for divergence).
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select

from apex.db.models import AuditLog
from apex.db.postgres import get_session

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Git SHA resolution (cached after first call)
# ---------------------------------------------------------------------------

_GIT_SHA: str | None = None


def _resolve_git_sha() -> str:
    """
    Return the current git commit SHA.

    Resolution order:
    1. ``GIT_SHA`` environment variable (injected by CI or Makefile)
    2. ``git rev-parse --short HEAD`` subprocess call
    3. ``"unknown"`` if neither is available
    """
    global _GIT_SHA

    if _GIT_SHA is not None:
        return _GIT_SHA

    # 1. Environment variable
    env_sha = os.environ.get("GIT_SHA", "").strip()
    if env_sha:
        _GIT_SHA = env_sha
        return _GIT_SHA

    # 2. Subprocess
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            _GIT_SHA = result.stdout.strip()
            return _GIT_SHA
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass

    _GIT_SHA = "unknown"
    return _GIT_SHA


# ---------------------------------------------------------------------------
# AuditLogger
# ---------------------------------------------------------------------------

class AuditLogger:
    """
    Append-only audit logger that writes to PostgreSQL and a JSONL file.

    Parameters
    ----------
    jsonl_path:
        Path to the backup JSONL file. Parent directories are created
        automatically. Defaults to ``.cache/apex/audit.jsonl``.
    """

    def __init__(
        self,
        jsonl_path: str = ".cache/apex/audit.jsonl",
    ) -> None:
        self._jsonl_path = Path(jsonl_path)
        self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def log(
        self,
        event_type: str,
        agent_name: str,
        action: str,
        details: dict[str, Any],
        *,
        entity_id: str | None = None,
        entity_type: str | None = None,
        session_id: str | None = None,
        correlation_id: str | None = None,
    ) -> None:
        """
        Record an audit event.

        Parameters
        ----------
        event_type:
            High-level event category, e.g. ``"trade.submitted"``,
            ``"risk.veto"``, ``"thesis.generated"``.
        agent_name:
            Name of the agent or component that produced the event,
            e.g. ``"trading_agent"``, ``"risk_agent"``.
        action:
            Human-readable description of the action taken.
        details:
            Arbitrary key-value payload describing the event context.
            Must be JSON-serialisable.
        entity_id:
            Optional identifier of the primary entity involved
            (e.g. trade UUID, ticker symbol).
        entity_type:
            Optional type label for ``entity_id``
            (e.g. ``"trade"``, ``"portfolio"``).
        session_id:
            Optional session or run identifier for correlation.
        correlation_id:
            Optional cross-service correlation token.
        """
        now = datetime.now(tz=timezone.utc)
        git_sha = _resolve_git_sha()

        record: dict[str, Any] = {
            "id": str(uuid.uuid4()),
            "event_time": now.isoformat(),
            "event_type": event_type,
            "agent_name": agent_name,
            "action": action,
            "entity_id": entity_id,
            "entity_type": entity_type,
            "details": details,
            "git_sha": git_sha,
            "session_id": session_id,
            "correlation_id": correlation_id,
        }

        # Write to JSONL first (survives DB failure)
        self._write_jsonl(record)

        # Write to PostgreSQL
        await self._write_postgres(
            event_time=now,
            event_type=event_type,
            agent_name=agent_name,
            action=action,
            details=details,
            entity_id=entity_id,
            entity_type=entity_type,
            git_sha=git_sha,
            session_id=session_id,
            correlation_id=correlation_id,
        )

    async def query_recent(self, limit: int = 100) -> list[dict[str, Any]]:
        """
        Return the most recent audit records from PostgreSQL.

        Parameters
        ----------
        limit:
            Maximum number of records to return (newest-first).

        Returns
        -------
        list[dict]
            Each dict maps column names to Python values.
        """
        async with get_session() as session:
            stmt = (
                select(AuditLog)
                .order_by(AuditLog.event_time.desc())
                .limit(limit)
            )
            result = await session.execute(stmt)
            rows = result.scalars().all()

        return [
            {
                "id": row.id,
                "event_time": row.event_time.isoformat() if row.event_time else None,
                "event_type": row.event_type,
                "agent_name": row.agent_name,
                "action": row.action,
                "entity_id": row.entity_id,
                "entity_type": row.entity_type,
                "details": row.details,
                "git_sha": row.git_sha,
                "session_id": row.session_id,
                "correlation_id": row.correlation_id,
            }
            for row in rows
        ]

    async def query_by_entity(
        self,
        entity_id: str,
        entity_type: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """
        Retrieve audit events for a specific entity.

        Useful for tracing the complete history of a trade, portfolio
        snapshot, or thesis record.
        """
        async with get_session() as session:
            stmt = (
                select(AuditLog)
                .where(AuditLog.entity_id == entity_id)
                .order_by(AuditLog.event_time.desc())
                .limit(limit)
            )
            if entity_type is not None:
                stmt = stmt.where(AuditLog.entity_type == entity_type)
            result = await session.execute(stmt)
            rows = result.scalars().all()

        return [_row_to_dict(row) for row in rows]

    async def query_by_event_type(
        self,
        event_type: str,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Retrieve audit events filtered by event_type."""
        async with get_session() as session:
            stmt = (
                select(AuditLog)
                .where(AuditLog.event_type == event_type)
                .order_by(AuditLog.event_time.desc())
                .limit(limit)
            )
            result = await session.execute(stmt)
            rows = result.scalars().all()

        return [_row_to_dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _write_jsonl(self, record: dict[str, Any]) -> None:
        """Append one JSON record to the JSONL backup file (line-buffered)."""
        try:
            with self._jsonl_path.open("a", buffering=1, encoding="utf-8") as fh:
                fh.write(json.dumps(record, default=str) + "\n")
        except OSError as exc:
            logger.error(
                "Failed to write audit record to JSONL file",
                exc_info=exc,
                extra={"path": str(self._jsonl_path)},
            )

    async def _write_postgres(
        self,
        *,
        event_time: datetime,
        event_type: str,
        agent_name: str,
        action: str,
        details: dict[str, Any],
        entity_id: str | None,
        entity_type: str | None,
        git_sha: str,
        session_id: str | None,
        correlation_id: str | None,
    ) -> None:
        """Insert one row into the PostgreSQL audit_log table."""
        try:
            audit_row = AuditLog(
                event_time=event_time,
                event_type=event_type,
                agent_name=agent_name,
                action=action,
                details=details,
                entity_id=entity_id,
                entity_type=entity_type,
                git_sha=git_sha,
                session_id=session_id,
                correlation_id=correlation_id,
            )
            async with get_session() as session:
                session.add(audit_row)
                # Commit happens automatically in the context manager
        except Exception as exc:
            logger.error(
                "Failed to write audit record to PostgreSQL (JSONL backup succeeded)",
                exc_info=exc,
                extra={"event_type": event_type, "agent_name": agent_name},
            )


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _row_to_dict(row: AuditLog) -> dict[str, Any]:
    """Convert an AuditLog ORM row to a plain dict."""
    return {
        "id": row.id,
        "event_time": row.event_time.isoformat() if row.event_time else None,
        "event_type": row.event_type,
        "agent_name": row.agent_name,
        "action": row.action,
        "entity_id": row.entity_id,
        "entity_type": row.entity_type,
        "details": row.details,
        "git_sha": row.git_sha,
        "session_id": row.session_id,
        "correlation_id": row.correlation_id,
    }


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_default_audit_logger: AuditLogger | None = None


def get_audit_logger(jsonl_path: str = ".cache/apex/audit.jsonl") -> AuditLogger:
    """
    Return the module-level AuditLogger singleton.

    Creates a new instance on the first call (or if the module was reset).
    """
    global _default_audit_logger
    if _default_audit_logger is None:
        _default_audit_logger = AuditLogger(jsonl_path=jsonl_path)
    return _default_audit_logger
