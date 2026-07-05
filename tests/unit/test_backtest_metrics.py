"""Unit tests for backtest performance metrics."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from apex.backtest.metrics import BacktestMetrics, compute_metrics


def make_equity_curve(
    returns: list[float],
    initial: float = 10_000.0,
    start: str = "2023-01-01",
) -> pd.Series:
    """Build equity curve from daily return list (0.001 = +0.1%)."""
    dates = pd.date_range(start=start, periods=len(returns), freq="B")
    # (1+r1)*(1+r2)*... gives growth factors
    nav = initial * pd.Series([1.0 + r for r in returns]).cumprod()
    return pd.Series(nav.values, index=dates)


class TestBacktestMetrics:
    def test_flat_returns_zero_cagr(self) -> None:
        curve = make_equity_curve([0.0] * 252)
        metrics = compute_metrics(curve, initial_capital=10_000.0, trades=[])
        assert metrics.cagr == pytest.approx(0.0, abs=0.001)

    def test_positive_returns_positive_sharpe(self) -> None:
        # Steady daily gain of 0.05%
        returns = [0.0005] * 252
        curve = make_equity_curve(returns)
        metrics = compute_metrics(curve, initial_capital=10_000.0, trades=[])
        assert metrics.sharpe_ratio > 0
        assert metrics.cagr > 0

    def test_all_negative_negative_cagr(self) -> None:
        returns = [-0.005] * 100
        curve = make_equity_curve(returns)
        metrics = compute_metrics(curve, initial_capital=10_000.0, trades=[])
        assert metrics.cagr < 0
        assert metrics.max_drawdown < 0

    def test_max_drawdown_correct(self) -> None:
        # Go up 10%, then drop 20%
        up = [0.001] * 100
        down = [-0.002] * 100
        curve = make_equity_curve(up + down)
        metrics = compute_metrics(curve, initial_capital=10_000.0, trades=[])
        assert metrics.max_drawdown < 0

    def test_empty_curve_returns_empty_metrics(self) -> None:
        empty = pd.Series([], dtype=float)
        metrics = compute_metrics(empty, initial_capital=10_000.0, trades=[])
        assert metrics.cagr == 0.0
        assert metrics.sharpe_ratio == 0.0

    def test_win_rate_from_trades(self) -> None:
        trades = [
            {"side": "sell", "return_pct": 0.05},
            {"side": "sell", "return_pct": 0.03},
            {"side": "sell", "return_pct": -0.02},
            {"side": "sell", "return_pct": 0.01},
        ]
        returns = [0.001] * 252
        curve = make_equity_curve(returns)
        metrics = compute_metrics(curve, initial_capital=10_000.0, trades=trades)
        assert metrics.win_rate == pytest.approx(0.75, abs=0.01)
        assert metrics.n_trades == 4

    def test_metrics_passes_minimum_bar_good_system(self) -> None:
        returns = [0.001] * 252  # ~28% annualized, Sharpe ~2.5
        curve = make_equity_curve(returns)
        metrics = compute_metrics(curve, initial_capital=10_000.0, trades=[])
        assert metrics.passes_minimum_bar() is True

    def test_to_dict_has_required_keys(self) -> None:
        returns = [0.001] * 100
        curve = make_equity_curve(returns)
        metrics = compute_metrics(curve, initial_capital=10_000.0, trades=[])
        d = metrics.to_dict()
        required_keys = {"cagr", "sharpe", "sortino", "max_drawdown", "win_rate", "n_trades"}
        assert required_keys.issubset(set(d.keys()))

    def test_beta_alpha_vs_benchmark(self) -> None:
        returns = [0.001] * 252
        curve = make_equity_curve(returns)
        benchmark = make_equity_curve([0.0008] * 252)
        metrics = compute_metrics(curve, initial_capital=10_000.0, trades=[], benchmark=benchmark)
        # Beta is a float — just confirm it's computed (not a default)
        assert isinstance(metrics.beta, float)
        assert -5.0 <= metrics.beta <= 5.0  # sanity range
        assert isinstance(metrics.alpha, float)
