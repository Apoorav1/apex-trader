"""
Backtest performance metrics — all metrics in one typed dataclass.

No dependencies on broker or agent code.
All functions are pure: same inputs → same outputs.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class BacktestMetrics:
    period_start: date
    period_end: date
    initial_capital: float
    final_capital: float
    total_return: float
    cagr: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown: float
    max_drawdown_duration_days: int
    volatility: float
    beta: float
    alpha: float
    information_ratio: float
    win_rate: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    turnover: float
    n_trades: int
    benchmark: str = "SPY"

    def to_dict(self) -> dict[str, Any]:
        return {
            "period": f"{self.period_start} → {self.period_end}",
            "total_return": f"{self.total_return*100:.2f}%",
            "cagr": f"{self.cagr*100:.2f}%",
            "sharpe": round(self.sharpe_ratio, 3),
            "sortino": round(self.sortino_ratio, 3),
            "calmar": round(self.calmar_ratio, 3),
            "max_drawdown": f"{self.max_drawdown*100:.2f}%",
            "max_dd_days": self.max_drawdown_duration_days,
            "volatility": f"{self.volatility*100:.2f}%",
            "beta": round(self.beta, 3),
            "alpha": f"{self.alpha*100:.2f}%",
            "information_ratio": round(self.information_ratio, 3),
            "win_rate": f"{self.win_rate*100:.1f}%",
            "profit_factor": round(self.profit_factor, 2),
            "n_trades": self.n_trades,
            "turnover": f"{self.turnover*100:.0f}%",
        }

    def passes_minimum_bar(self) -> bool:
        """Returns True if result meets minimum quality bar."""
        return (
            self.sharpe_ratio >= 0.8
            and self.max_drawdown >= -0.25
            and self.cagr >= 0.10
        )


def compute_metrics(
    equity_curve: pd.Series,
    initial_capital: float,
    trades: list[dict],
    benchmark: pd.Series | None = None,
    risk_free_rate: float = 0.05,
) -> BacktestMetrics:
    """
    Compute all performance metrics from an equity curve.

    Args:
        equity_curve: DatetimeIndex → NAV series
        initial_capital: Starting capital
        trades: List of trade dicts with 'side', 'fill_price', 'shares', 'ticker'
        benchmark: Optional benchmark equity curve (same index)
        risk_free_rate: Annual risk-free rate (default 5%)
    """
    if equity_curve.empty:
        return _empty_metrics(initial_capital)

    equity_curve = equity_curve.sort_index().dropna()

    # Basic returns
    daily_returns = equity_curve.pct_change().dropna()
    final_nav = float(equity_curve.iloc[-1])
    total_return = (final_nav - initial_capital) / initial_capital

    # CAGR
    n_years = len(equity_curve) / 252
    cagr = (final_nav / initial_capital) ** (1 / max(n_years, 1/252)) - 1 if final_nav > 0 else -1.0

    # Volatility (annualized)
    volatility = float(daily_returns.std() * np.sqrt(252))

    # Sharpe Ratio
    daily_rfr = (1 + risk_free_rate) ** (1 / 252) - 1
    excess_returns = daily_returns - daily_rfr
    sharpe = float(
        excess_returns.mean() / excess_returns.std() * np.sqrt(252)
        if excess_returns.std() > 0
        else 0.0
    )

    # Sortino Ratio (downside deviation only)
    downside_returns = daily_returns[daily_returns < daily_rfr] - daily_rfr
    downside_std = float(downside_returns.std() * np.sqrt(252))
    sortino = float(
        (daily_returns.mean() - daily_rfr) * np.sqrt(252) / downside_std
        if downside_std > 0
        else 0.0
    )

    # Maximum Drawdown
    rolling_max = equity_curve.cummax()
    drawdowns = (equity_curve - rolling_max) / rolling_max
    max_dd = float(drawdowns.min())

    # Max drawdown duration
    dd_duration = _compute_max_dd_duration(drawdowns)

    # Calmar Ratio
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0

    # Beta and Alpha vs benchmark
    beta, alpha = _compute_beta_alpha(daily_returns, benchmark, risk_free_rate)

    # Information Ratio (vs benchmark)
    info_ratio = _compute_information_ratio(daily_returns, benchmark)

    # Trade statistics
    win_rate, avg_win, avg_loss, profit_factor = _compute_trade_stats(trades)

    # Turnover (annualized)
    turnover = _compute_turnover(trades, initial_capital, n_years)

    return BacktestMetrics(
        period_start=equity_curve.index[0].date() if hasattr(equity_curve.index[0], "date") else equity_curve.index[0],
        period_end=equity_curve.index[-1].date() if hasattr(equity_curve.index[-1], "date") else equity_curve.index[-1],
        initial_capital=initial_capital,
        final_capital=final_nav,
        total_return=total_return,
        cagr=cagr,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        calmar_ratio=calmar,
        max_drawdown=max_dd,
        max_drawdown_duration_days=dd_duration,
        volatility=volatility,
        beta=beta,
        alpha=alpha,
        information_ratio=info_ratio,
        win_rate=win_rate,
        avg_win=avg_win,
        avg_loss=avg_loss,
        profit_factor=profit_factor,
        turnover=turnover,
        n_trades=len(trades),
    )


def _compute_max_dd_duration(drawdowns: pd.Series) -> int:
    """Compute maximum drawdown duration in trading days."""
    in_drawdown = drawdowns < 0
    max_duration = 0
    current_duration = 0
    for is_dd in in_drawdown:
        if is_dd:
            current_duration += 1
            max_duration = max(max_duration, current_duration)
        else:
            current_duration = 0
    return max_duration


def _compute_beta_alpha(
    portfolio_returns: pd.Series,
    benchmark: pd.Series | None,
    risk_free_rate: float,
) -> tuple[float, float]:
    if benchmark is None or benchmark.empty:
        return 1.0, 0.0

    bench_returns = benchmark.pct_change().dropna()
    aligned = pd.concat(
        [portfolio_returns, bench_returns], axis=1, join="inner"
    ).dropna()

    if len(aligned) < 30:
        return 1.0, 0.0

    port = aligned.iloc[:, 0]
    bench = aligned.iloc[:, 1]

    covariance = np.cov(port, bench)[0][1]
    bench_var = np.var(bench)
    beta = float(covariance / bench_var) if bench_var > 0 else 1.0

    daily_rfr = (1 + risk_free_rate) ** (1 / 252) - 1
    alpha = float(
        (port.mean() - daily_rfr) - beta * (bench.mean() - daily_rfr)
    ) * 252  # annualize

    return beta, alpha


def _compute_information_ratio(
    portfolio_returns: pd.Series,
    benchmark: pd.Series | None,
) -> float:
    if benchmark is None or benchmark.empty:
        return 0.0

    bench_returns = benchmark.pct_change().dropna()
    aligned = pd.concat(
        [portfolio_returns, bench_returns], axis=1, join="inner"
    ).dropna()

    if len(aligned) < 30:
        return 0.0

    active_returns = aligned.iloc[:, 0] - aligned.iloc[:, 1]
    tracking_error = float(active_returns.std() * np.sqrt(252))

    return float(
        active_returns.mean() * 252 / tracking_error
        if tracking_error > 0
        else 0.0
    )


def _compute_trade_stats(
    trades: list[dict],
) -> tuple[float, float, float, float]:
    """Returns (win_rate, avg_win, avg_loss, profit_factor)."""
    if not trades:
        return 0.5, 0.0, 0.0, 1.0

    pnls: list[float] = []
    for t in trades:
        if t.get("side") == "sell" and "return_pct" in t:
            pnls.append(t["return_pct"])

    if not pnls:
        return 0.5, 0.0, 0.0, 1.0

    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]

    win_rate = len(wins) / len(pnls)
    avg_win = float(np.mean(wins)) if wins else 0.0
    avg_loss = float(np.mean(losses)) if losses else 0.0

    gross_profit = sum(wins) if wins else 0.0
    gross_loss = abs(sum(losses)) if losses else 0.001
    profit_factor = gross_profit / gross_loss

    return win_rate, avg_win, avg_loss, profit_factor


def _compute_turnover(
    trades: list[dict], initial_capital: float, n_years: float
) -> float:
    """Annualized portfolio turnover."""
    if not trades or n_years == 0:
        return 0.0

    total_traded = sum(
        t.get("shares", 0) * t.get("fill_price", 0)
        for t in trades
        if t.get("side") == "buy"
    )
    return total_traded / initial_capital / n_years


def _empty_metrics(initial_capital: float) -> BacktestMetrics:
    from datetime import date
    today = date.today()
    return BacktestMetrics(
        period_start=today, period_end=today,
        initial_capital=initial_capital, final_capital=initial_capital,
        total_return=0.0, cagr=0.0, sharpe_ratio=0.0, sortino_ratio=0.0,
        calmar_ratio=0.0, max_drawdown=0.0, max_drawdown_duration_days=0,
        volatility=0.0, beta=1.0, alpha=0.0, information_ratio=0.0,
        win_rate=0.5, avg_win=0.0, avg_loss=0.0, profit_factor=1.0,
        turnover=0.0, n_trades=0,
    )
