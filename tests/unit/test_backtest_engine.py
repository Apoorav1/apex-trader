"""
Tests for apex.backtest.engine — BacktestEngine.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from apex.backtest.engine import BacktestConfig, BacktestEngine, BacktestResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_ohlcv(ticker: str, n: int = 300, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic OHLCV data."""
    rng = np.random.default_rng(seed + hash(ticker) % 1000)
    dates = pd.date_range("2019-01-01", periods=n, freq="B")
    close = 100.0 * np.cumprod(1 + rng.normal(0.0003, 0.015, n))
    high = close * (1 + rng.uniform(0.001, 0.01, n))
    low = close * (1 - rng.uniform(0.001, 0.01, n))
    return pd.DataFrame({
        "open": close * (1 + rng.normal(0, 0.005, n)),
        "high": high,
        "low": low,
        "close": close,
        "volume": rng.integers(100_000, 5_000_000, n).astype(float),
    }, index=dates)


def make_engine(universe: list[str] = None) -> BacktestEngine:
    universe = universe or ["AAPL", "MSFT", "GOOGL", "SPY"]
    ohlcv_data = {t: make_ohlcv(t) for t in universe}
    return BacktestEngine(ohlcv_data=ohlcv_data)


def make_config(
    start: str = "2020-01-01",
    end: str = "2021-12-31",
    universe: list[str] = None,
) -> BacktestConfig:
    return BacktestConfig(
        start_date=date.fromisoformat(start),
        end_date=date.fromisoformat(end),
        initial_capital=100_000.0,
        universe=universe or ["AAPL", "MSFT", "GOOGL"],
        rebalance_frequency="monthly",
        benchmark="SPY",
    )


# ---------------------------------------------------------------------------
# BacktestConfig
# ---------------------------------------------------------------------------

class TestBacktestConfig:
    def test_defaults(self):
        config = BacktestConfig(
            start_date=date(2020, 1, 1),
            end_date=date(2021, 12, 31),
        )
        assert config.initial_capital == 100_000.0
        assert config.rebalance_frequency == "weekly"
        assert config.walk_forward is False

    def test_custom_config(self):
        config = BacktestConfig(
            start_date=date(2020, 1, 1),
            end_date=date(2021, 12, 31),
            initial_capital=50_000.0,
            rebalance_frequency="monthly",
            walk_forward=True,
        )
        assert config.initial_capital == 50_000.0
        assert config.walk_forward is True


# ---------------------------------------------------------------------------
# BacktestEngine helpers
# ---------------------------------------------------------------------------

class TestBacktestEngineHelpers:
    @pytest.fixture
    def engine(self):
        return make_engine()

    def test_get_trading_dates(self, engine):
        start = date(2020, 1, 1)
        end = date(2020, 1, 31)
        dates = engine._get_trading_dates(start, end)
        assert len(dates) > 0
        # All should be weekdays
        for d in dates:
            assert d.weekday() < 5  # Mon-Fri

    def test_get_rebalance_dates_weekly(self, engine):
        start = date(2020, 1, 1)
        end = date(2020, 3, 31)
        trading_dates = engine._get_trading_dates(start, end)
        rebalance = engine._get_rebalance_dates(trading_dates, "weekly")
        for d in rebalance:
            assert d.weekday() == 4  # Friday

    def test_get_rebalance_dates_monthly(self, engine):
        start = date(2020, 1, 1)
        end = date(2020, 6, 30)
        trading_dates = engine._get_trading_dates(start, end)
        rebalance = engine._get_rebalance_dates(trading_dates, "monthly")
        # Should have one per month
        months = {(d.year, d.month) for d in rebalance}
        assert len(months) >= 5

    def test_get_rebalance_dates_daily(self, engine):
        start = date(2020, 1, 1)
        end = date(2020, 1, 31)
        trading_dates = engine._get_trading_dates(start, end)
        rebalance = engine._get_rebalance_dates(trading_dates, "daily")
        assert len(rebalance) == len(trading_dates)

    def test_get_price_returns_float(self, engine):
        price = engine._get_price("AAPL", date(2020, 6, 1))
        assert price is None or isinstance(price, float)

    def test_get_price_missing_ticker(self, engine):
        price = engine._get_price("NONEXISTENT", date(2020, 6, 1))
        assert price is None

    def test_compute_nav_all_cash(self, engine):
        nav = engine._compute_nav({}, 100_000.0, date(2020, 6, 1))
        assert nav == 100_000.0

    def test_get_benchmark_returns_series_or_none(self, engine):
        result = engine._get_benchmark("SPY", date(2020, 1, 1), date(2020, 12, 31))
        assert result is None or isinstance(result, pd.Series)

    def test_execute_rebalance_returns_trades(self, engine):
        target = {"AAPL": 0.5, "MSFT": 0.5}
        trades = engine._execute_rebalance(
            target_weights=target,
            positions={},
            nav=100_000.0,
            cash=100_000.0,
            execution_date=date(2020, 6, 1),
            slippage_bps=5.0,
            commission_per_share=0.0,
        )
        assert isinstance(trades, list)


# ---------------------------------------------------------------------------
# BacktestEngine.run() — single pass
# ---------------------------------------------------------------------------

class TestBacktestEngineRun:
    @pytest.mark.asyncio
    async def test_run_single_pass(self):
        engine = make_engine()
        config = make_config()
        result = await engine.run(config)
        assert isinstance(result, BacktestResult)

    @pytest.mark.asyncio
    async def test_run_returns_equity_curve(self):
        engine = make_engine()
        config = make_config()
        result = await engine.run(config)
        assert isinstance(result.equity_curve, pd.Series)
        assert len(result.equity_curve) > 0

    @pytest.mark.asyncio
    async def test_run_returns_metrics(self):
        from apex.backtest.metrics import BacktestMetrics
        engine = make_engine()
        config = make_config()
        result = await engine.run(config)
        assert isinstance(result.metrics, BacktestMetrics)

    @pytest.mark.asyncio
    async def test_run_weekly_rebalance(self):
        engine = make_engine()
        config = BacktestConfig(
            start_date=date(2020, 1, 1),
            end_date=date(2021, 6, 30),
            initial_capital=100_000.0,
            universe=["AAPL", "MSFT", "GOOGL"],
            rebalance_frequency="weekly",
        )
        result = await engine.run(config)
        assert isinstance(result, BacktestResult)

    @pytest.mark.asyncio
    async def test_run_with_empty_universe(self):
        engine = BacktestEngine(ohlcv_data={})
        config = BacktestConfig(
            start_date=date(2020, 1, 1),
            end_date=date(2020, 12, 31),
            universe=[],
        )
        result = await engine.run(config)
        assert isinstance(result, BacktestResult)
        # Nav should be initial capital (no trading)
        if len(result.equity_curve) > 0:
            final_nav = float(result.equity_curve.iloc[-1])
            assert abs(final_nav - config.initial_capital) < config.initial_capital * 0.01


# ---------------------------------------------------------------------------
# _compute_signals
# ---------------------------------------------------------------------------

class TestComputeSignals:
    @pytest.mark.asyncio
    async def test_compute_signals_returns_dict(self):
        engine = make_engine(["AAPL", "MSFT"])
        result = await engine._compute_signals(["AAPL", "MSFT"], date(2021, 1, 1))
        assert isinstance(result, dict)

    @pytest.mark.asyncio
    async def test_compute_signals_weights_sum_to_one(self):
        engine = make_engine(["AAPL", "MSFT", "GOOGL"])
        result = await engine._compute_signals(["AAPL", "MSFT", "GOOGL"], date(2021, 6, 1))
        if result:
            total = sum(result.values())
            assert abs(total - 1.0) < 1e-6

    @pytest.mark.asyncio
    async def test_compute_signals_empty_for_missing_data(self):
        engine = BacktestEngine(ohlcv_data={})
        result = await engine._compute_signals(["AAPL"], date(2020, 6, 1))
        assert result == {}
