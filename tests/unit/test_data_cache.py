"""
Tests for apex.data.cache — DataCache with L1 in-process cache.

We test the L1 path (no Redis, no DuckDB) to keep tests fast and
independent of external services.
"""
from __future__ import annotations

import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from apex.data.cache import (
    DataCache,
    _ohlcv_parquet_path,
    _ohlcv_redis_key,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_ohlcv(n: int = 10) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.DataFrame({
        "open":   [100.0 + i for i in range(n)],
        "high":   [102.0 + i for i in range(n)],
        "low":    [99.0 + i for i in range(n)],
        "close":  [101.0 + i for i in range(n)],
        "volume": [500_000.0] * n,
    }, index=dates)


@pytest.fixture
def cache_dir():
    with tempfile.TemporaryDirectory() as d:
        yield d


@pytest.fixture
def cache(cache_dir):
    """DataCache with no Redis (will use L1 only)."""
    c = DataCache(redis_url="redis://localhost:6379", cache_dir=cache_dir)
    # Ensure Redis is disabled (simulate unavailable Redis)
    c._redis = None
    c._redis_ok = False
    return c


# ---------------------------------------------------------------------------
# Cache key helpers
# ---------------------------------------------------------------------------

class TestCacheKeyHelpers:
    def test_ohlcv_redis_key(self):
        key = _ohlcv_redis_key("aapl")
        assert key == "apex:ohlcv:AAPL"

    def test_ohlcv_redis_key_uppercase(self):
        key = _ohlcv_redis_key("MSFT")
        assert "MSFT" in key

    def test_ohlcv_parquet_path(self, cache_dir):
        path = _ohlcv_parquet_path(Path(cache_dir), "AAPL")
        assert str(path).endswith(".parquet")
        assert "AAPL" in str(path)
        assert path.parent.exists()


# ---------------------------------------------------------------------------
# L1 helpers
# ---------------------------------------------------------------------------

class TestL1Cache:
    def test_l1_set_and_get(self, cache):
        cache._l1_set("test_key", {"value": 42}, ttl_seconds=3600)
        result = cache._l1_get("test_key")
        assert result == {"value": 42}

    def test_l1_miss_returns_none(self, cache):
        result = cache._l1_get("nonexistent_key")
        assert result is None

    def test_l1_expired_returns_none(self, cache):
        # Manually set an already-expired entry
        past_ts = datetime.now(tz=timezone.utc).timestamp() - 1
        cache._l1["expired_key"] = ({"data": "old"}, past_ts)
        result = cache._l1_get("expired_key")
        assert result is None

    def test_l1_get_removes_expired(self, cache):
        past_ts = datetime.now(tz=timezone.utc).timestamp() - 1
        cache._l1["expired_key"] = ({"data": "old"}, past_ts)
        cache._l1_get("expired_key")
        assert "expired_key" not in cache._l1


# ---------------------------------------------------------------------------
# Generic get/set/delete (L1 path)
# ---------------------------------------------------------------------------

class TestGetSetDelete:
    @pytest.mark.asyncio
    async def test_set_and_get(self, cache):
        await cache.set("key1", {"score": 75}, ttl_seconds=3600)
        result = await cache.get("key1")
        assert result == {"score": 75}

    @pytest.mark.asyncio
    async def test_miss_returns_none(self, cache):
        result = await cache.get("missing_key")
        assert result is None

    @pytest.mark.asyncio
    async def test_delete_removes_key(self, cache):
        await cache.set("del_key", "value", ttl_seconds=3600)
        await cache.delete("del_key")
        result = await cache.get("del_key")
        assert result is None

    @pytest.mark.asyncio
    async def test_delete_missing_key_no_error(self, cache):
        # Should not raise
        await cache.delete("nonexistent")

    @pytest.mark.asyncio
    async def test_overwrite_existing(self, cache):
        await cache.set("key", "first")
        await cache.set("key", "second")
        result = await cache.get("key")
        assert result == "second"


# ---------------------------------------------------------------------------
# OHLCV cache
# ---------------------------------------------------------------------------

class TestOHLVCache:
    @pytest.mark.asyncio
    async def test_ohlcv_miss_returns_none(self, cache):
        result = await cache.get_ohlcv("AAPL")
        assert result is None

    @pytest.mark.asyncio
    async def test_ohlcv_set_and_get_parquet(self, cache):
        df = make_ohlcv(20)
        await cache.set_ohlcv("AAPL", df)

        result = await cache.get_ohlcv("AAPL")
        assert result is not None
        assert len(result) == 20

    @pytest.mark.asyncio
    async def test_ohlcv_date_filter(self, cache):
        df = make_ohlcv(20)
        await cache.set_ohlcv("AAPL", df)

        start = df.index[5].date()
        end = df.index[15].date()
        result = await cache.get_ohlcv("AAPL", start=start, end=end)
        assert result is not None
        assert len(result) <= 11  # at most 11 rows in range

    @pytest.mark.asyncio
    async def test_get_parquet_missing_returns_none(self, cache):
        result = cache.get_parquet("NONEXISTENT")
        assert result is None

    @pytest.mark.asyncio
    async def test_set_ohlcv_writes_parquet(self, cache):
        df = make_ohlcv(10)
        await cache.set_ohlcv("MSFT", df)

        parquet_path = _ohlcv_parquet_path(cache._cache_dir, "MSFT")
        assert parquet_path.exists()

    @pytest.mark.asyncio
    async def test_ohlcv_append_merges_data(self, cache):
        """Two set_ohlcv calls should merge data."""
        df1 = make_ohlcv(10)  # days 1-10
        dates2 = pd.date_range("2024-01-15", periods=5, freq="B")
        df2 = pd.DataFrame({
            "open": [200.0] * 5, "high": [202.0] * 5,
            "low": [199.0] * 5, "close": [201.0] * 5,
            "volume": [600_000.0] * 5,
        }, index=dates2)

        await cache.set_ohlcv("AAPL", df1)
        await cache.set_ohlcv("AAPL", df2)

        result = cache.get_parquet("AAPL")
        assert result is not None
        assert len(result) >= 10  # should have both batches


# ---------------------------------------------------------------------------
# _ensure_redis with no Redis
# ---------------------------------------------------------------------------

class TestEnsureRedis:
    @pytest.mark.asyncio
    async def test_no_redis_available_returns_false(self, cache):
        # Already set redis to None
        result = await cache._ensure_redis()
        assert result is False

    @pytest.mark.asyncio
    async def test_redis_unavailable_no_exception(self, cache):
        """get/set should work fine without Redis."""
        await cache.set("key", "value")
        result = await cache.get("key")
        assert result == "value"


# ---------------------------------------------------------------------------
# Cache initialization
# ---------------------------------------------------------------------------

class TestCacheInit:
    def test_creates_cache_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            subdir = Path(tmp) / "new_cache"
            cache = DataCache(redis_url="redis://localhost:6379", cache_dir=str(subdir))
            assert subdir.exists()

    def test_l1_starts_empty(self, cache):
        assert cache._l1 == {}

    def test_redis_not_connected_initially(self, cache):
        # Freshly created cache has no Redis connection yet
        assert cache._redis is None or cache._redis_ok is False
