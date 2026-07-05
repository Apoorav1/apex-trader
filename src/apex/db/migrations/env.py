"""
Alembic environment configuration for APEX database migrations.

This file is loaded by Alembic when running migration commands.  It reads
the database URL from the ``DATABASE_URL`` environment variable (with a
fallback to the APEX SystemConfig default) and supports both:

- **Offline mode** (``alembic upgrade head --sql``) — generates SQL without
  a live connection, useful for review or running in restricted environments.
- **Online mode** (``alembic upgrade head``) — connects to the database and
  applies migrations directly.

Async engine
------------
APEX uses an async (asyncpg) driver, but Alembic's migration runner is
synchronous.  We bridge this with ``run_sync`` via a synchronous connection
extracted from the async engine.  The standard pattern recommended by
SQLAlchemy 2.0 docs is used here.

Auto-generation
---------------
All ORM models are imported so that ``alembic revision --autogenerate``
can detect schema differences between the model definitions and the
current database state.
"""
from __future__ import annotations

import asyncio
import os
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

# ---------------------------------------------------------------------------
# Import all ORM models so autogenerate can see them
# ---------------------------------------------------------------------------
# This import must occur BEFORE target_metadata is set, so that all
# Table objects are registered on the Base.metadata.

from apex.db.models import Base  # noqa: F401 — side-effect import

# ---------------------------------------------------------------------------
# Alembic Config object
# ---------------------------------------------------------------------------

config = context.config

# ---------------------------------------------------------------------------
# Python logging setup (reads from alembic.ini [loggers] section)
# ---------------------------------------------------------------------------

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# ---------------------------------------------------------------------------
# Metadata target for autogenerate
# ---------------------------------------------------------------------------

target_metadata = Base.metadata

# ---------------------------------------------------------------------------
# Database URL resolution
# ---------------------------------------------------------------------------


def _get_database_url() -> str:
    """
    Resolve the database URL for Alembic.

    Priority:
    1. ``DATABASE_URL`` environment variable
    2. Value already set in alembic.ini (``sqlalchemy.url``)
    3. APEX SystemConfig default

    The URL is normalised to use the asyncpg dialect.
    """
    url = os.environ.get("DATABASE_URL", "").strip()

    if not url:
        # Try the alembic.ini value
        url = config.get_main_option("sqlalchemy.url", "") or ""

    if not url:
        # Fall back to APEX config
        try:
            from apex.core.config import get_config
            url = get_config().database_url
        except Exception:
            url = "postgresql://apex:apex_dev_password@localhost:5432/apex"

    # Normalise to asyncpg dialect
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+asyncpg://", 1)
    elif url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql+asyncpg://", 1)

    return url


# ---------------------------------------------------------------------------
# Offline migration mode
# ---------------------------------------------------------------------------


def run_migrations_offline() -> None:
    """
    Run migrations in 'offline' mode.

    Configures the context with just a URL and not an Engine; calls to the
    context do not require a DBAPI connection to be available.  Emits DDL
    to stdout or a file (depending on ``--sql`` output configuration).
    """
    url = _get_database_url()

    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        compare_server_default=True,
    )

    with context.begin_transaction():
        context.run_migrations()


# ---------------------------------------------------------------------------
# Online migration mode (async engine → sync bridge)
# ---------------------------------------------------------------------------


def do_run_migrations(connection: Connection) -> None:
    """Execute migrations using the provided synchronous Connection."""
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
        compare_server_default=True,
    )

    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """
    Create an async engine and run migrations via a sync connection bridge.

    SQLAlchemy's ``run_sync`` extracts a synchronous DBAPI connection from
    the async engine, which Alembic then uses through its normal sync path.
    """
    url = _get_database_url()

    # Merge the resolved URL into Alembic's config dict
    configuration = config.get_section(config.config_ini_section, {})
    configuration["sqlalchemy.url"] = url

    connectable = async_engine_from_config(
        configuration,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,  # no pooling for migration runs
    )

    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)

    await connectable.dispose()


def run_migrations_online() -> None:
    """Entry point for online migrations; bridges async → sync for Alembic."""
    asyncio.run(run_async_migrations())


# ---------------------------------------------------------------------------
# Main dispatch
# ---------------------------------------------------------------------------

if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
