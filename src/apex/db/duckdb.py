"""
DuckDB analytical store for APEX.

DuckDB is used for columnar, OLAP-style queries over the feature matrix
and backtest results. It complements PostgreSQL (operational) and ChromaDB
(vector) by providing fast, in-process analytics over millions of rows.

Schema
------
features         — per-ticker daily feature matrix (PRIMARY KEY date, ticker)
backtest_results — results from strategy backtests

Thread safety
-------------
DuckDB connections are not thread-safe. ``DuckDBStore`` is safe to use from
a single thread or event-loop thread. For concurrent access, create one
instance per thread / worker.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# DDL constants
# ---------------------------------------------------------------------------

_CREATE_FEATURES_TABLE = """
CREATE TABLE IF NOT EXISTS features (
    date             DATE    NOT NULL,
    ticker           TEXT    NOT NULL,

    -- Returns
    ret_1d           DOUBLE,
    ret_5d           DOUBLE,
    ret_21d          DOUBLE,
    ret_63d          DOUBLE,
    ret_252d         DOUBLE,

    -- Momentum signals
    momentum_12_1    DOUBLE,
    rsi_14           DOUBLE,
    mom_zscore       DOUBLE,

    -- Volatility
    vol_21d          DOUBLE,
    vol_63d          DOUBLE,
    atr_14           DOUBLE,

    -- Moving averages
    sma_20           DOUBLE,
    sma_50           DOUBLE,
    sma_200          DOUBLE,
    price_vs_sma50   DOUBLE,
    price_vs_sma200  DOUBLE,

    -- Volume / liquidity
    adv_20           DOUBLE,
    volume_ratio     DOUBLE,

    -- Regime labels
    market_regime    TEXT,
    vix_regime       TEXT,

    PRIMARY KEY (date, ticker)
);
"""

_CREATE_BACKTEST_RESULTS_TABLE = """
CREATE TABLE IF NOT EXISTS backtest_results (
    id              TEXT PRIMARY KEY,
    run_at          TIMESTAMPTZ,
    strategy        TEXT,
    start_date      DATE,
    end_date        DATE,

    -- Key metrics
    cagr            DOUBLE,
    sharpe          DOUBLE,
    sortino         DOUBLE,
    max_drawdown    DOUBLE,
    calmar          DOUBLE,
    win_rate        DOUBLE,
    turnover        DOUBLE,
    n_trades        INTEGER,
    benchmark_cagr  DOUBLE,
    alpha           DOUBLE,

    -- Serialised structures (JSON strings for portability)
    params          TEXT,          -- JSON: {param_name: value}
    equity_curve    DOUBLE[],      -- array of NAV values (daily)
    drawdown_series DOUBLE[],      -- array of drawdown values (daily)
    metadata        TEXT           -- JSON: arbitrary extra fields
);
"""


# ---------------------------------------------------------------------------
# DuckDBStore
# ---------------------------------------------------------------------------

class DuckDBStore:
    """
    Thin wrapper around a DuckDB connection for APEX analytical queries.

    Parameters
    ----------
    db_path:
        File path for the DuckDB database. Defaults to
        ``.cache/apex/analytics.duckdb`` relative to the working directory.
        Pass ``':memory:'`` for an in-memory database (tests).
    read_only:
        Open the database in read-only mode (useful for concurrent readers).
    """

    def __init__(
        self,
        db_path: str = ".cache/apex/analytics.duckdb",
        *,
        read_only: bool = False,
    ) -> None:
        self._db_path = db_path
        self._read_only = read_only
        self._conn: duckdb.DuckDBPyConnection | None = None

    # ------------------------------------------------------------------
    # Connection lifecycle
    # ------------------------------------------------------------------

    def _get_conn(self) -> duckdb.DuckDBPyConnection:
        """Return the open connection, creating it if necessary."""
        if self._conn is None:
            if self._db_path != ":memory:":
                Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = duckdb.connect(
                database=self._db_path,
                read_only=self._read_only,
            )
            logger.info(
                "DuckDB connection opened",
                extra={"db_path": self._db_path, "read_only": self._read_only},
            )
        return self._conn

    def close(self) -> None:
        """Close the DuckDB connection and release file locks."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None
            logger.info("DuckDB connection closed.", extra={"db_path": self._db_path})

    def __enter__(self) -> "DuckDBStore":
        self._get_conn()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Schema initialisation
    # ------------------------------------------------------------------

    def init_schema(self) -> None:
        """
        Create the ``features`` and ``backtest_results`` tables if they
        do not already exist. Idempotent — safe to call on every startup.
        """
        conn = self._get_conn()
        conn.execute(_CREATE_FEATURES_TABLE)
        conn.execute(_CREATE_BACKTEST_RESULTS_TABLE)
        logger.info("DuckDB schema initialised (features + backtest_results).")

    # ------------------------------------------------------------------
    # Features table
    # ------------------------------------------------------------------

    def insert_features(self, df: pd.DataFrame, date: str) -> None:
        """
        Upsert a DataFrame of feature rows for a given date.

        The DataFrame must contain at least ``ticker`` plus the feature
        columns defined in the schema. The ``date`` column is added /
        overridden from the ``date`` parameter (ensures consistency).

        Existing rows for the same (date, ticker) pairs are replaced.

        Parameters
        ----------
        df:
            DataFrame with one row per ticker.
        date:
            ISO-format date string (``'YYYY-MM-DD'``).
        """
        conn = self._get_conn()
        df = df.copy()
        df["date"] = pd.to_datetime(date).date()

        # Ensure column ordering matches the table (extra columns are ignored)
        _feature_cols = [
            "date", "ticker",
            "ret_1d", "ret_5d", "ret_21d", "ret_63d", "ret_252d",
            "momentum_12_1", "rsi_14", "mom_zscore",
            "vol_21d", "vol_63d", "atr_14",
            "sma_20", "sma_50", "sma_200", "price_vs_sma50", "price_vs_sma200",
            "adv_20", "volume_ratio",
            "market_regime", "vix_regime",
        ]
        # Keep only columns that exist in both df and the schema
        cols_present = [c for c in _feature_cols if c in df.columns]
        df_insert = df[cols_present]

        # DuckDB DELETE + INSERT is the idiomatic upsert for DOUBLE[] PKs
        tickers_for_date = df_insert["ticker"].tolist()
        if tickers_for_date:
            placeholders = ", ".join(f"'{t}'" for t in tickers_for_date)
            conn.execute(
                f"DELETE FROM features WHERE date = '{date}' "
                f"AND ticker IN ({placeholders})"
            )

        conn.register("_features_insert", df_insert)
        conn.execute("INSERT INTO features SELECT * FROM _features_insert")
        conn.unregister("_features_insert")

        logger.debug(
            "Inserted feature rows",
            extra={"date": date, "row_count": len(df_insert)},
        )

    def query_features(
        self,
        tickers: list[str],
        start: str,
        end: str,
    ) -> pd.DataFrame:
        """
        Retrieve feature rows for the specified tickers and date range.

        Parameters
        ----------
        tickers:
            List of ticker symbols to include (empty list = all tickers).
        start:
            ISO date string for the start of the range (inclusive).
        end:
            ISO date string for the end of the range (inclusive).

        Returns
        -------
        pd.DataFrame
            One row per (date, ticker) combination, sorted by date then ticker.
        """
        conn = self._get_conn()

        where_clauses = [f"date >= '{start}'", f"date <= '{end}'"]
        if tickers:
            ticker_list = ", ".join(f"'{t}'" for t in tickers)
            where_clauses.append(f"ticker IN ({ticker_list})")

        where_sql = " AND ".join(where_clauses)
        sql = f"SELECT * FROM features WHERE {where_sql} ORDER BY date, ticker"

        return conn.execute(sql).df()

    # ------------------------------------------------------------------
    # Backtest results table
    # ------------------------------------------------------------------

    def insert_backtest_result(self, result: dict[str, Any]) -> None:
        """
        Persist a backtest result record.

        The ``result`` dict must contain at minimum:
        - ``id`` (str): unique run identifier
        - ``run_at`` (datetime | str): when the backtest was executed
        - ``strategy`` (str): strategy name

        All dict values are mapped to the corresponding table columns.
        Unknown keys are silently ignored (stored in ``metadata`` JSON).
        """
        import json
        from datetime import datetime

        conn = self._get_conn()

        # Extract known columns
        known = {
            "id", "run_at", "strategy", "start_date", "end_date",
            "cagr", "sharpe", "sortino", "max_drawdown", "calmar",
            "win_rate", "turnover", "n_trades", "benchmark_cagr", "alpha",
            "params", "equity_curve", "drawdown_series",
        }
        extra = {k: v for k, v in result.items() if k not in known}

        # Serialise complex fields
        params = result.get("params")
        if isinstance(params, dict):
            params = json.dumps(params)

        metadata = json.dumps(extra) if extra else None

        equity_curve = result.get("equity_curve") or []
        drawdown_series = result.get("drawdown_series") or []

        run_at = result.get("run_at")
        if isinstance(run_at, datetime):
            run_at = run_at.isoformat()

        conn.execute(
            """
            INSERT OR REPLACE INTO backtest_results (
                id, run_at, strategy, start_date, end_date,
                cagr, sharpe, sortino, max_drawdown, calmar,
                win_rate, turnover, n_trades, benchmark_cagr, alpha,
                params, equity_curve, drawdown_series, metadata
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                result.get("id"),
                run_at,
                result.get("strategy"),
                result.get("start_date"),
                result.get("end_date"),
                result.get("cagr"),
                result.get("sharpe"),
                result.get("sortino"),
                result.get("max_drawdown"),
                result.get("calmar"),
                result.get("win_rate"),
                result.get("turnover"),
                result.get("n_trades"),
                result.get("benchmark_cagr"),
                result.get("alpha"),
                params,
                equity_curve,
                drawdown_series,
                metadata,
            ],
        )
        logger.debug(
            "Inserted backtest result", extra={"id": result.get("id")}
        )

    def query_performance(self, start: str, end: str) -> pd.DataFrame:
        """
        Retrieve backtest performance records for runs within the date range.

        Filters on ``start_date >= start`` AND ``end_date <= end``.

        Returns
        -------
        pd.DataFrame
            One row per matching backtest run, sorted by ``run_at`` descending.
        """
        conn = self._get_conn()
        sql = """
            SELECT
                id, run_at, strategy, start_date, end_date,
                cagr, sharpe, sortino, max_drawdown, calmar,
                win_rate, turnover, n_trades, benchmark_cagr, alpha,
                params
            FROM backtest_results
            WHERE start_date >= ?
              AND end_date   <= ?
            ORDER BY run_at DESC
        """
        return conn.execute(sql, [start, end]).df()

    # ------------------------------------------------------------------
    # Generic query helper
    # ------------------------------------------------------------------

    def execute(self, sql: str, params: list[Any] | None = None) -> pd.DataFrame:
        """
        Execute an arbitrary SQL statement and return results as a DataFrame.

        Parameters
        ----------
        sql:
            DuckDB-compatible SQL query.
        params:
            Optional list of positional parameters (``?`` placeholders).

        Returns
        -------
        pd.DataFrame
        """
        conn = self._get_conn()
        if params:
            return conn.execute(sql, params).df()
        return conn.execute(sql).df()
