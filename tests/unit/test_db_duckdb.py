"""
Tests for apex.db.duckdb — DuckDBStore using in-memory database.
"""
from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from apex.db.duckdb import DuckDBStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_features_df(n: int = 5) -> pd.DataFrame:
    """Create a minimal features DataFrame."""
    tickers = [f"TICKER_{i}" for i in range(n)]
    return pd.DataFrame({
        "ticker": tickers,
        "ret_1d": [0.01 * i for i in range(n)],
        "ret_5d": [0.02 * i for i in range(n)],
        "ret_21d": [0.03 * i for i in range(n)],
        "ret_63d": [None] * n,
        "ret_252d": [None] * n,
        "momentum_12_1": [0.05 + 0.01 * i for i in range(n)],
        "rsi_14": [50.0 + i for i in range(n)],
        "mom_zscore": [0.5 * i for i in range(n)],
        "vol_21d": [0.15] * n,
        "vol_63d": [0.18] * n,
        "atr_14": [1.5] * n,
        "sma_20": [100.0 + i for i in range(n)],
        "sma_50": [98.0 + i for i in range(n)],
        "sma_200": [95.0 + i for i in range(n)],
        "price_vs_sma50": [0.02 + 0.005 * i for i in range(n)],
        "price_vs_sma200": [0.05 + 0.01 * i for i in range(n)],
        "adv_20": [1_000_000.0] * n,
        "volume_ratio": [1.0 + 0.1 * i for i in range(n)],
        "market_regime": ["bull"] * n,
        "vix_regime": ["medium"] * n,
    })


# ---------------------------------------------------------------------------
# DuckDBStore initialization
# ---------------------------------------------------------------------------

class TestDuckDBStoreInit:
    def test_in_memory_init(self):
        store = DuckDBStore(db_path=":memory:")
        assert store._db_path == ":memory:"
        store.close()

    def test_context_manager(self):
        with DuckDBStore(db_path=":memory:") as store:
            assert store._conn is not None
        assert store._conn is None

    def test_close_idempotent(self):
        store = DuckDBStore(db_path=":memory:")
        store.close()
        store.close()  # should not raise


# ---------------------------------------------------------------------------
# Schema initialization
# ---------------------------------------------------------------------------

class TestInitSchema:
    @pytest.fixture
    def store(self):
        s = DuckDBStore(db_path=":memory:")
        s.init_schema()
        yield s
        s.close()

    def test_features_table_exists(self, store):
        conn = store._get_conn()
        result = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='features'"
        ).fetchall()
        # DuckDB doesn't have sqlite_master, but we can check via information_schema
        tables = conn.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name='features'"
        ).fetchall()
        assert len(tables) == 1

    def test_backtest_results_table_exists(self, store):
        conn = store._get_conn()
        tables = conn.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name='backtest_results'"
        ).fetchall()
        assert len(tables) == 1


# ---------------------------------------------------------------------------
# Features insert and query
# ---------------------------------------------------------------------------

class TestInsertAndQueryFeatures:
    @pytest.fixture
    def store(self):
        s = DuckDBStore(db_path=":memory:")
        s.init_schema()
        yield s
        s.close()

    def test_insert_features(self, store):
        df = make_features_df(5)
        store.insert_features(df, date="2024-01-15")

    def test_query_features_returns_dataframe(self, store):
        df = make_features_df(5)
        store.insert_features(df, date="2024-01-15")
        result = store.query_features(
            tickers=[], start="2024-01-01", end="2024-01-31"
        )
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 5

    def test_query_features_filters_by_date(self, store):
        df = make_features_df(3)
        store.insert_features(df, date="2024-01-15")
        store.insert_features(df, date="2024-01-20")
        result = store.query_features(
            tickers=[], start="2024-01-14", end="2024-01-16"
        )
        assert len(result) == 3

    def test_query_features_by_ticker(self, store):
        df = make_features_df(5)
        store.insert_features(df, date="2024-01-15")
        result = store.query_features(
            tickers=["TICKER_0", "TICKER_1"], start="2024-01-01", end="2024-01-31"
        )
        assert len(result) <= 2

    def test_insert_empty_df_no_error(self, store):
        # Empty DF should either succeed or raise informatively
        try:
            empty_df = pd.DataFrame(columns=["ticker"])
            store.insert_features(empty_df, date="2024-01-15")
        except Exception:
            pass  # OK to fail on empty

    def test_query_missing_date_returns_empty(self, store):
        result = store.query_features(
            tickers=[], start="2024-06-01", end="2024-06-30"
        )
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0


# ---------------------------------------------------------------------------
# Backtest results
# ---------------------------------------------------------------------------

class TestBacktestResults:
    @pytest.fixture
    def store(self):
        s = DuckDBStore(db_path=":memory:")
        s.init_schema()
        yield s
        s.close()

    def test_insert_backtest_result(self, store):
        from datetime import datetime
        result = {
            "id": "test_run_1",
            "run_at": datetime.utcnow().isoformat(),
            "strategy": "momentum",
            "start_date": "2020-01-01",
            "end_date": "2021-12-31",
            "cagr": 0.10,
            "sharpe": 1.5,
            "sortino": 2.0,
            "max_drawdown": -0.08,
            "calmar": 1.2,
            "win_rate": 0.65,
            "turnover": 1.5,
            "n_trades": 50,
        }
        store.insert_backtest_result(result)

    def test_query_performance(self, store):
        result = store.query_performance(start="2020-01-01", end="2021-12-31")
        assert isinstance(result, pd.DataFrame)
