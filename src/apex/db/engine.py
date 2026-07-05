"""
APEX Database Engine — unified connection manager.

Supports:
  - PostgreSQL (production, live trading)
  - SQLite   (development, no-server fallback)

Auto-detects from DATABASE_URL:
  postgresql://... → asyncpg
  sqlite:///...    → aiosqlite  (fallback when postgres unavailable)

All tables created idempotently on first connect.
"""
from __future__ import annotations

import os
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

import structlog
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from apex.db.models import Base

log = structlog.get_logger(__name__)

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker | None = None


def _build_url(raw_url: str) -> str:
    """Normalise DATABASE_URL to an async-compatible driver URL."""
    if raw_url.startswith("postgresql://"):
        return raw_url.replace("postgresql://", "postgresql+asyncpg://", 1)
    if raw_url.startswith("postgres://"):
        return raw_url.replace("postgres://", "postgresql+asyncpg://", 1)
    if raw_url.startswith("sqlite:///"):
        return raw_url.replace("sqlite:///", "sqlite+aiosqlite:///", 1)
    if raw_url.startswith("sqlite+aiosqlite"):
        return raw_url
    if raw_url.startswith("postgresql+asyncpg"):
        return raw_url
    return raw_url


def _sqlite_url() -> str:
    cache_dir = os.environ.get("APEX_CACHE_DIR", ".cache/apex")
    db_path = Path(cache_dir) / "apex.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite+aiosqlite:///{db_path.resolve()}"


async def get_engine() -> AsyncEngine:
    """Return (or lazily create) the global async engine."""
    global _engine, _session_factory

    if _engine is not None:
        return _engine

    raw_url = os.environ.get("DATABASE_URL", "")
    async_url = _build_url(raw_url) if raw_url else ""

    # Try PostgreSQL first; fall back to SQLite automatically
    if "asyncpg" in async_url or "postgresql" in async_url:
        try:
            engine = create_async_engine(
                async_url,
                pool_size=5,
                max_overflow=10,
                pool_pre_ping=True,
                echo=False,
            )
            # Quick connectivity test
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            _engine = engine
            log.info("db.connected", driver="postgresql")
        except Exception as exc:
            log.warning(
                "db.postgres_unavailable",
                error=str(exc),
                fallback="sqlite",
            )
            async_url = _sqlite_url()
            _engine = create_async_engine(async_url, echo=False)
            log.info("db.connected", driver="sqlite", path=async_url)
    else:
        # SQLite (default when no DATABASE_URL set)
        if not async_url:
            async_url = _sqlite_url()
        _engine = create_async_engine(async_url, echo=False)
        log.info("db.connected", driver="sqlite", path=async_url)

    _session_factory = async_sessionmaker(
        _engine, expire_on_commit=False, class_=AsyncSession
    )
    return _engine


async def init_db() -> None:
    """Create all tables idempotently. Safe to call on every startup."""
    engine = await get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    log.info("db.schema_ready")


@asynccontextmanager
async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """Async context manager for a DB session with auto-commit/rollback."""
    if _session_factory is None:
        await get_engine()
    async with _session_factory() as session:  # type: ignore[misc]
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def check_connectivity() -> bool:
    """Returns True if the database is reachable."""
    try:
        engine = await get_engine()
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:
        log.error("db.connectivity_check_failed", error=str(exc))
        return False


async def dispose_engine() -> None:
    """Graceful shutdown — close all pooled connections."""
    global _engine, _session_factory
    if _engine:
        await _engine.dispose()
        _engine = None
        _session_factory = None
        log.info("db.disposed")
