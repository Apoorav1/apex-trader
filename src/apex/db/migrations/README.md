# APEX — Database Migrations

APEX uses [Alembic](https://alembic.sqlalchemy.org/) for schema migrations.
The Alembic configuration lives alongside the application code so that
migrations are always in sync with the ORM models.

---

## Prerequisites

```bash
# Alembic and the asyncpg driver must be installed
pip install alembic asyncpg sqlalchemy

# Set your database URL (or add it to .env)
export DATABASE_URL="postgresql://apex:apex_dev_password@localhost:5432/apex"
```

All commands below should be run from the **project root**
(`apex-trader/`) unless otherwise noted.

---

## Quick Start

### 1. Apply all pending migrations

```bash
alembic -c alembic.ini upgrade head
```

This is the command you run on a fresh database or after pulling new code
that includes migration files.

### 2. Check current migration state

```bash
alembic -c alembic.ini current
```

### 3. View migration history

```bash
alembic -c alembic.ini history --verbose
```

---

## Creating a New Migration

### Auto-generate from model changes (recommended)

After editing `src/apex/db/models.py`, generate a migration automatically:

```bash
alembic -c alembic.ini revision --autogenerate -m "short description of change"
```

Alembic compares your ORM models (`Base.metadata`) against the live
database schema and generates a migration file in
`src/apex/db/migrations/versions/`.

**Always review the generated file before applying it.**
Auto-generation is good but not perfect — it may miss:
- Custom SQL functions / triggers
- Partial indexes
- Column reordering (Alembic ignores column order)

### Create an empty migration for manual SQL

```bash
alembic -c alembic.ini revision -m "add partial index on audit_log"
```

Then hand-edit the generated file to add your `op.*` calls.

---

## Applying Migrations

### Upgrade to the latest revision

```bash
alembic -c alembic.ini upgrade head
```

### Upgrade to a specific revision

```bash
alembic -c alembic.ini upgrade <revision_id>
```

### Upgrade N steps forward

```bash
alembic -c alembic.ini upgrade +2
```

---

## Rolling Back Migrations

### Downgrade one step

```bash
alembic -c alembic.ini downgrade -1
```

### Downgrade to a specific revision

```bash
alembic -c alembic.ini downgrade <revision_id>
```

### Downgrade all the way (empty database)

```bash
alembic -c alembic.ini downgrade base
```

> ⚠️ **Warning:** Downgrading drops tables and data.  Always take a
> database backup before rolling back in production.

---

## Generating SQL Without Running It (Offline Mode)

Useful for reviewing DDL or running migrations in restricted environments:

```bash
alembic -c alembic.ini upgrade head --sql > migration.sql
```

Review `migration.sql`, then apply it manually with `psql`.

---

## Development vs Production

| Environment | Approach |
|-------------|---------|
| Local dev   | `alembic upgrade head` — apply directly |
| CI pipeline | `alembic upgrade head` — run against test DB |
| Production  | Generate SQL offline → review → apply via `psql` or DB console |

---

## Configuration (`alembic.ini`)

The `alembic.ini` file at the project root controls:
- `script_location` — points to `src/apex/db/migrations`
- `sqlalchemy.url` — overridden at runtime by `DATABASE_URL` env var

The `env.py` in this directory resolves the DB URL in this order:
1. `DATABASE_URL` environment variable (**highest priority**)
2. `sqlalchemy.url` in `alembic.ini`
3. APEX `SystemConfig` default

---

## Audit Trail for Migrations

Every `alembic upgrade` or `downgrade` run is recorded in the
`alembic_version` table in PostgreSQL.  Alembic uses this table to track
which revision the database is currently at.

APEX's own `AuditLogger` is **not** invoked during migrations — migrations
run before the application is fully initialised.  If you need a migration
audit trail, log it through your deployment pipeline.

---

## Troubleshooting

### `Can't locate revision identifier`

The revision ID in `alembic_version` doesn't match any file in `versions/`.
This usually means a migration file was deleted or the database was
stamped manually.

Fix:

```bash
# Reset to a known good revision (e.g. head)
alembic -c alembic.ini stamp head
```

### `Target database is not up to date`

Run `alembic upgrade head` to apply missing migrations.

### Multiple heads

If two developers created migrations from the same base:

```bash
alembic -c alembic.ini heads      # list all heads
alembic -c alembic.ini merge head # create a merge migration
```

### Async driver errors during migration

Alembic uses a sync connection bridge internally.  If you see asyncpg
errors, verify that `DATABASE_URL` uses `postgresql+asyncpg://` or
`postgresql://` (the `env.py` normalises both).

---

## File Structure

```
src/apex/db/migrations/
├── env.py           ← This file; Alembic entry point
├── README.md        ← This document
├── script.py.mako   ← Template for new migration files
└── versions/        ← Auto-generated migration scripts
    ├── 0001_initial_schema.py
    └── ...
```

---

## Makefile Shortcuts

```makefile
# From the project root Makefile:
make db-migrate          # alembic upgrade head
make db-rollback         # alembic downgrade -1
make db-revision msg=""  # alembic revision --autogenerate -m "$(msg)"
make db-history          # alembic history --verbose
make db-current          # alembic current
```
