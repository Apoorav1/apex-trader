"""
Tests for apex.backtest.metrics — compute_metrics and helper functions.

NOTE: test_backtest_metrics.py already exists and covers some cases.
This file focuses on additional coverage of the pure helper functions and edge cases.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from apex.backtest.metrics import (
    BacktestMetrics,
    compute_metrics,
    _compute_beta_alpha,
    _compute_information_ratio,
    _compute_max_dd_duration,
    _compute_trade_stats,
    _compute_turnover,
    _empty_metrics,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_equity_curve(n: int = 252, initial: float = 100_000.0, growth: float = 0.0005) -> pd.Series:
    """Create a simple upward-trending equity curve."""
    dates = pd.date_range("2023-01-01", periods=n, freq="B")
    values = initial * np.cumprod(1 + growth + np.random.default_rng(42).normal(0, 0.01, n))
    return pd.Series(values, index=dates)


def make_volatile_curve(n: int = 252) -> pd.Series:
    """Curve with drawdowns."""
    dates = pd.date_range("2023-01-01", periods=n, freq="B")
    rng = np.random.default_rng(99)
    returns = rng.normal(0.0003, 0.020, n)
    nav = 100_000.0 * np.cumprod(1 + returns)
    return pd.Series(nav, index=dates)


def make_trades(n_buys: int = 20, n_sells: int = 20) -> list[dict]:
    trades = []
    for i in range(n_buys):
        trades.append({
            "side": "buy", "ticker": f"STOCK_{i}", "shares": 10, "fill_price": 100.0
        })
    for i in range(n_sells):
        return_pct = 0.05 if i % 3 != 0 else -0.02  # mostly wins
        trades.append({
            "side": "sell", "ticker": f"STOCK_{i}", "shares": 10,
            "fill_price": 105.0, "return_pct": return_pct
        })
    return trades


# ---------------------------------------------------------------------------
# BacktestMetrics.to_dict
# ---------------------------------------------------------------------------

class TestBacktestMetrics:
    def make_metrics(self) -> BacktestMetrics:
        return BacktestMetrics(
            period_start=date(2023, 1, 1),
            period_end=date(2023, 12, 31),
            initial_capital=100_000.0,
            final_capital=115_000.0,
            total_return=0.15,
            cagr=0.15,
            sharpe_ratio=1.5,
            sortino_ratio=2.0,
            calmar_ratio=1.2,
            max_drawdown=-0.08,
            max_drawdown_duration_days=30,
            volatility=0.12,
            beta=0.85,
            alpha=0.05,
            information_ratio=0.7,
            win_rate=0.65,
            avg_win=0.04,
            avg_loss=-0.02,
            profit_factor=2.0,
            turnover=1.2,
            n_trades=40,
        )

    def test_to_dict_has_expected_keys(self):
        m = self.make_metrics()
        d = m.to_dict()
        assert "total_return" in d
        assert "cagr" in d
        assert "sharpe" in d
        assert "max_drawdown" in d
        assert "n_trades" in d

    def test_passes_minimum_bar_good(self):
        m = self.make_metrics()
        assert m.passes_minimum_bar() is True

    def test_passes_minimum_bar_bad_sharpe(self):
        m = self.make_metrics()
        m.sharpe_ratio = 0.5
        assert m.passes_minimum_bar() is False

    def test_passes_minimum_bar_bad_drawdown(self):
        m = self.make_metrics()
        m.max_drawdown = -0.30
        assert m.passes_minimum_bar() is False

    def test_passes_minimum_bar_bad_cagr(self):
        m = self.make_metrics()
        m.cagr = 0.05
        assert m.passes_minimum_bar() is False


# ---------------------------------------------------------------------------
# compute_metrics
# ---------------------------------------------------------------------------

class TestComputeMetrics:
    def test_basic_computation(self):
        curve = make_equity_curve()
        trades = make_trades()
        result = compute_metrics(curve, 100_000.0, trades)
        assert isinstance(result, BacktestMetrics)

    def test_empty_curve_returns_empty_metrics(self):
        result = compute_metrics(pd.Series([], dtype=float), 100_000.0, [])
        assert result.total_return == 0.0
        assert result.n_trades == 0

    def test_total_return_calculation(self):
        dates = pd.date_range("2023-01-01", periods=252, freq="B")
        # Exactly 10% gain
        nav = pd.Series([100_000.0] * 126 + [110_000.0] * 126, index=dates)
        result = compute_metrics(nav, 100_000.0, [])
        assert abs(result.total_return - 0.10) < 0.01

    def test_sharpe_positive_for_good_returns(self):
        curve = make_equity_curve(252, growth=0.001)  # strong uptrend
        result = compute_metrics(curve, 100_000.0, [])
        assert result.sharpe_ratio > 0

    def test_max_drawdown_non_positive(self):
        curve = make_volatile_curve()
        result = compute_metrics(curve, 100_000.0, [])
        assert result.max_drawdown <= 0.0

    def test_with_benchmark(self):
        curve = make_equity_curve()
        benchmark = make_equity_curve(seed=77)
        result = compute_metrics(curve, 100_000.0, [], benchmark=benchmark)
        assert isinstance(result.beta, float)
        assert isinstance(result.alpha, float)

    def test_win_rate_between_0_and_1(self):
        curve = make_equity_curve()
        trades = make_trades()
        result = compute_metrics(curve, 100_000.0, trades)
        assert 0.0 <= result.win_rate <= 1.0

    def test_volatility_positive(self):
        curve = make_volatile_curve()
        result = compute_metrics(curve, 100_000.0, [])
        assert result.volatility > 0.0

    def test_n_trades_counted(self):
        curve = make_equity_curve()
        trades = make_trades(5, 5)
        result = compute_metrics(curve, 100_000.0, trades)
        assert result.n_trades == 10


def make_equity_curve(n: int = 252, initial: float = 100_000.0, growth: float = 0.0005, seed: int = 42) -> pd.Series:
    dates = pd.date_range("2023-01-01", periods=n, freq="B")
    rng = np.random.default_rng(seed)
    values = initial * np.cumprod(1 + growth + rng.normal(0, 0.01, n))
    return pd.Series(values, index=dates)


# ---------------------------------------------------------------------------
# _compute_max_dd_duration
# ---------------------------------------------------------------------------

class TestComputeMaxDdDuration:
    def test_no_drawdown(self):
        dd = pd.Series([0.0, 0.0, 0.0])
        assert _compute_max_dd_duration(dd) == 0

    def test_constant_drawdown(self):
        dd = pd.Series([-0.01] * 5)
        assert _compute_max_dd_duration(dd) == 5

    def test_interrupted_drawdown(self):
        dd = pd.Series([-0.01, -0.02, 0.0, -0.01, -0.02, -0.03])
        assert _compute_max_dd_duration(dd) == 3


# ---------------------------------------------------------------------------
# _compute_beta_alpha
# ---------------------------------------------------------------------------

class TestComputeBetaAlpha:
    def test_no_benchmark_defaults(self):
        port_returns = pd.Series([0.01, -0.005, 0.008])
        beta, alpha = _compute_beta_alpha(port_returns, None, 0.05)
        assert beta == 1.0
        assert alpha == 0.0

    def test_empty_benchmark_defaults(self):
        port_returns = pd.Series([0.01, -0.005, 0.008])
        beta, alpha = _compute_beta_alpha(port_returns, pd.Series([], dtype=float), 0.05)
        assert beta == 1.0

    def test_computes_reasonable_beta(self):
        """Beta should be a finite float when sufficient data is provided."""
        rng = np.random.default_rng(7)
        bench_values = pd.Series(100.0 * np.cumprod(1 + rng.normal(0, 0.01, 200)))
        bench_rets = bench_values.pct_change().dropna()
        # port_rets aligned with bench_rets (both 199 values)
        port_rets = pd.Series(bench_rets.values + rng.normal(0, 0.003, len(bench_rets)))
        beta, alpha = _compute_beta_alpha(port_rets, bench_values, 0.05)
        assert np.isfinite(beta)
        assert np.isfinite(alpha)

    def test_insufficient_data_defaults(self):
        port = pd.Series([0.01, -0.005])
        bench = pd.Series([100.0, 101.0])
        beta, alpha = _compute_beta_alpha(port, bench, 0.05)
        assert beta == 1.0


# ---------------------------------------------------------------------------
# _compute_information_ratio
# ---------------------------------------------------------------------------

class TestComputeInformationRatio:
    def test_no_benchmark(self):
        port = pd.Series([0.01] * 50)
        result = _compute_information_ratio(port, None)
        assert result == 0.0

    def test_empty_benchmark(self):
        port = pd.Series([0.01] * 50)
        result = _compute_information_ratio(port, pd.Series([], dtype=float))
        assert result == 0.0

    def test_outperforming_gives_positive_ir(self):
        rng = np.random.default_rng(5)
        bench_values = pd.Series(100.0 * np.cumprod(1 + rng.normal(0.0003, 0.01, 200)))
        bench_rets = bench_values.pct_change().dropna()
        port_rets = bench_rets + 0.001  # outperform by 25bps/day
        port_rets = pd.Series(port_rets.values)
        ir = _compute_information_ratio(port_rets, bench_values)
        assert ir > 0


# ---------------------------------------------------------------------------
# _compute_trade_stats
# ---------------------------------------------------------------------------

class TestComputeTradeStats:
    def test_empty_trades(self):
        win_rate, avg_win, avg_loss, pf = _compute_trade_stats([])
        assert win_rate == 0.5
        assert avg_win == 0.0
        assert avg_loss == 0.0
        assert pf == 1.0

    def test_only_buys_no_sell_pnl(self):
        trades = [{"side": "buy", "shares": 10, "fill_price": 100.0}]
        win_rate, avg_win, avg_loss, pf = _compute_trade_stats(trades)
        assert win_rate == 0.5  # default

    def test_all_wins(self):
        trades = [
            {"side": "sell", "return_pct": 0.05},
            {"side": "sell", "return_pct": 0.10},
        ]
        win_rate, avg_win, avg_loss, pf = _compute_trade_stats(trades)
        assert win_rate == 1.0
        assert avg_win > 0

    def test_mixed_wins_losses(self):
        trades = [
            {"side": "sell", "return_pct": 0.05},
            {"side": "sell", "return_pct": 0.08},
            {"side": "sell", "return_pct": -0.03},
        ]
        win_rate, avg_win, avg_loss, pf = _compute_trade_stats(trades)
        assert abs(win_rate - 2/3) < 0.01
        assert avg_win > 0
        assert avg_loss < 0


# ---------------------------------------------------------------------------
# _compute_turnover
# ---------------------------------------------------------------------------

class TestComputeTurnover:
    def test_no_trades(self):
        assert _compute_turnover([], 100_000.0, 1.0) == 0.0

    def test_zero_years(self):
        trades = [{"side": "buy", "shares": 10, "fill_price": 100.0}]
        assert _compute_turnover(trades, 100_000.0, 0.0) == 0.0

    def test_basic_turnover(self):
        # Bought 10 shares at $100 = $1000 in a $10,000 portfolio over 1 year = 10% turnover
        trades = [{"side": "buy", "shares": 10, "fill_price": 100.0}]
        result = _compute_turnover(trades, 10_000.0, 1.0)
        assert abs(result - 0.10) < 1e-9


# ---------------------------------------------------------------------------
# _empty_metrics
# ---------------------------------------------------------------------------

class TestEmptyMetrics:
    def test_returns_backtest_metrics(self):
        result = _empty_metrics(100_000.0)
        assert isinstance(result, BacktestMetrics)
        assert result.initial_capital == 100_000.0
        assert result.total_return == 0.0
        assert result.n_trades == 0
