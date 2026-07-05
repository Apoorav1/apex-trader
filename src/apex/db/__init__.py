"""
APEX database layer.

Public sub-modules
------------------
models   — SQLAlchemy 2.0 ORM models (PostgreSQL)
postgres — Async engine + session management
duckdb   — DuckDB analytical store
audit    — Append-only audit logger

Typical usage
-------------
    from apex.db.postgres import get_session, init_db
    from apex.db.duckdb import DuckDBStore
    from apex.db.audit import get_audit_logger
    from apex.db import models
"""
from __future__ import annotations
