"""
PostgreSQL async connection management for APEX.

Uses SQLAlchemy 2.0 async engine backed by asyncpg.

Public API
----------
get_engine()          → AsyncEngine  (singleton, created once)
get_session()         → async context manager yielding AsyncSession
init_db()             → create all ORM-mapped tables (idempotent)
dispose_engine()      → gracefully close all pooled connections
check_connectivity()  → raises if the database is unreachable

Pool defaults (configurable via environment):
  pool_size    = 5    (number of persistent connections)
  max_overflow = 10   (extra connections allowed above pool_size)
  pool_timeout = 30s
  pool_recycle = 1800s (30 min — avoids stale TCP connections)
"""
from __future__ import annotations

import logging
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from apex.db.models import Base

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level singletons (lazily initialised)
# ---------------------------------------------------------------------------

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


# ---------------------------------------------------------------------------
# Engine factory
# ---------------------------------------------------------------------------

def _build_database_url(url: str) -> str:
    """
    Ensure the connection string uses the asyncpg dialect.

    Accepts both:
    - ``postgresql://user:pass@host/db``      → normalised
    - ``postgresql+asyncpg://user:pass@host/db`` → returned as-is
    """
    if url.startswith("postgresql+asyncpg://"):
        return url
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+asyncpg://", 1)
    if url.startswith("postgres://"):
        # Heroku-style
        return url.replace("postgres://", "postgresql+asyncpg://", 1)
    raise ValueError(
        f"Unsupported DATABASE_URL scheme. Expected 'postgresql://' or "
        f"'postgresql+asyncpg://', got: {url!r}"
    )


async def get_engine(
    *,
    pool_size: int = 5,
    max_overflow: int = 10,
    pool_timeout: float = 30.0,
    pool_recycle: float = 1800.0,
    echo: bool = False,
) -> AsyncEngine:
    """
    Return the module-level AsyncEngine, creating it on first call.

    Parameters are only applied on the first invocation; subsequent calls
    return the cached engine regardless of the provided parameters.

    The DATABASE_URL is read from:
    1. The ``DATABASE_URL`` environment variable (highest priority)
    2. The APEX SystemConfig (falls back to its own default)
    """
    global _engine, _session_factory

    if _engine is not None:
        return _engine

    raw_url = os.environ.get("DATABASE_URL")
    if not raw_url:
        # Lazy import to avoid circular dependencies at module level
        from apex.core.config import get_config
        raw_url = get_config().database_url

    async_url = _build_database_url(raw_url)

    logger.info("Creating async PostgreSQL engine", extra={"url_safe": async_url.split("@")[-1]})

    _engine = create_async_engine(
        async_url,
        pool_size=pool_size,
        max_overflow=max_overflow,
        pool_timeout=pool_timeout,
        pool_recycle=pool_recycle,
        pool_pre_ping=True,   # detect stale connections before checkout
        echo=echo,
        future=True,
    )

    _session_factory = async_sessionmaker(
        bind=_engine,
        class_=AsyncSession,
        expire_on_commit=False,  # avoids lazy-load errors after commit
        autoflush=False,
        autocommit=False,
    )

    return _engine


# ---------------------------------------------------------------------------
# Session context manager
# ---------------------------------------------------------------------------

@asynccontextmanager
async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """
    Async context manager that yields a transactional AsyncSession.

    Usage::

        async with get_session() as session:
            result = await session.execute(select(Trade))
            trades = result.scalars().all()

    The session is committed on successful exit and rolled back on exception.
    The engine is initialised lazily on the first call.
    """
    global _session_factory

    if _session_factory is None:
        await get_engine()

    assert _session_factory is not None  # guaranteed by get_engine()

    async with _session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


# ---------------------------------------------------------------------------
# Table initialisation
# ---------------------------------------------------------------------------

async def init_db() -> None:
    """
    Create all SQLAlchemy-mapped tables in the database (idempotent).

    Equivalent to running ``CREATE TABLE IF NOT EXISTS`` for every model.
    In production, prefer Alembic migrations; use this only for
    development / test environments and initial bootstrapping.
    """
    engine = await get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables created (or already exist).")


# ---------------------------------------------------------------------------
# Connectivity check
# ---------------------------------------------------------------------------

async def check_connectivity() -> None:
    """
    Execute a trivial query to verify the database is reachable.

    Raises ``sqlalchemy.exc.OperationalError`` if the connection fails.
    """
    engine = await get_engine()
    async with engine.connect() as conn:
        await conn.execute(text("SELECT 1"))
    logger.info("PostgreSQL connectivity check passed.")


# ---------------------------------------------------------------------------
# Graceful shutdown
# ---------------------------------------------------------------------------

async def dispose_engine() -> None:
    """
    Dispose the connection pool and reset module singletons.

    Call this during application shutdown to release all open connections
    and allow the process to exit cleanly.
    """
    global _engine, _session_factory

    if _engine is not None:
        await _engine.dispose()
        logger.info("PostgreSQL connection pool disposed.")

    _engine = None
    _session_factory = None
