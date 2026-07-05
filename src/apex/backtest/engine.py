"""
APEX Backtest Engine — event-driven historical simulation.

Uses the same agent pipeline as live trading, but with:
- Historical data instead of real-time
- BacktestBroker instead of Alpaca (next-bar fill model)
- No human approval gate
- Performance metrics computed at end

Supports:
- Simple backtest (start to end)
- Walk-forward validation (multiple in/out-of-sample periods)
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import structlog

from apex.backtest.metrics import BacktestMetrics, compute_metrics

log = structlog.get_logger(__name__)


@dataclass
class BacktestConfig:
    start_date: date
    end_date: date
    initial_capital: float = 100_000.0
    universe: list[str] = field(default_factory=list)
    rebalance_frequency: str = "weekly"  # daily | weekly | monthly
    benchmark: str = "SPY"
    commission_per_share: float = 0.0
    slippage_bps: float = 5.0           # 5 bps assumed slippage
    walk_forward: bool = False
    walk_forward_periods: int = 4


@dataclass
class BacktestResult:
    config: BacktestConfig
    metrics: BacktestMetrics
    equity_curve: pd.Series                # date → NAV
    positions_history: list[dict]
    trades: list[dict]
    benchmark_curve: pd.Series | None = None
    walk_forward_results: list["BacktestResult"] = field(default_factory=list)
    run_id: str = ""
    run_at: datetime = field(default_factory=datetime.utcnow)


class BacktestEngine:
    """
    Vectorized backtest engine with look-ahead-bias prevention.

    Pipeline per rebalance date:
    1. Compute features from data available through T-1
    2. Score all universe members
    3. Optimize target weights
    4. Compute orders (delta from current)
    5. Simulate fills at T+1 open + slippage
    6. Update positions and NAV

    All data used for decisions on date T must be from date T-1 or earlier.
    """

    def __init__(self, ohlcv_data: dict[str, pd.DataFrame]) -> None:
        """
        Args:
            ohlcv_data: ticker → OHLCV DataFrame with DatetimeIndex
        """
        self._ohlcv = ohlcv_data
        self._feature_cache: dict[str, pd.DataFrame] = {}

    async def run(self, config: BacktestConfig) -> BacktestResult:
        """Run a full backtest. Returns BacktestResult."""
        log.info(
            "backtest.start",
            start=config.start_date.isoformat(),
            end=config.end_date.isoformat(),
            universe_size=len(config.universe),
        )

        if config.walk_forward:
            return await self._run_walk_forward(config)
        return await self._run_single(config)

    async def _run_single(self, config: BacktestConfig) -> BacktestResult:
        """Single-pass backtest."""
        # Get all trading dates
        trading_dates = self._get_trading_dates(config.start_date, config.end_date)

        # Get rebalance dates
        rebalance_dates = self._get_rebalance_dates(
            trading_dates, config.rebalance_frequency
        )

        nav = config.initial_capital
        cash = config.initial_capital
        positions: dict[str, dict] = {}   # ticker → {shares, avg_price}

        equity_curve: dict[date, float] = {}
        all_trades: list[dict] = []
        positions_history: list[dict] = []

        prev_date = trading_dates[0] if trading_dates else config.start_date

        for i, current_date in enumerate(trading_dates):
            # Update positions with current prices
            nav = self._compute_nav(positions, cash, current_date)
            equity_curve[current_date] = nav

            # Rebalance on rebalance dates
            if current_date in rebalance_dates and i > 0:
                # Compute signals using data through previous date (T-1)
                target_weights = await self._compute_signals(
                    config.universe,
                    prev_date,  # strictly T-1
                )

                if target_weights:
                    # Execute rebalance
                    trades = self._execute_rebalance(
                        target_weights=target_weights,
                        positions=positions,
                        nav=nav,
                        cash=cash,
                        execution_date=current_date,
                        slippage_bps=config.slippage_bps,
                        commission_per_share=config.commission_per_share,
                    )
                    all_trades.extend(trades)

                    # Update cash
                    for trade in trades:
                        if trade["side"] == "sell":
                            cash += trade["shares"] * trade["fill_price"] * (1 - trade["slippage"])
                        else:
                            cash -= trade["shares"] * trade["fill_price"] * (1 + trade["slippage"])
                        cash -= trade["commission"]

                    # Update positions
                    for trade in trades:
                        ticker = trade["ticker"]
                        if trade["side"] == "buy":
                            if ticker in positions:
                                old = positions[ticker]
                                total_shares = old["shares"] + trade["shares"]
                                positions[ticker] = {
                                    "shares": total_shares,
                                    "avg_price": (
                                        old["avg_price"] * old["shares"]
                                        + trade["fill_price"] * trade["shares"]
                                    ) / total_shares,
                                }
                            else:
                                positions[ticker] = {
                                    "shares": trade["shares"],
                                    "avg_price": trade["fill_price"],
                                }
                        else:  # sell
                            if ticker in positions:
                                positions[ticker]["shares"] -= trade["shares"]
                                if positions[ticker]["shares"] <= 0:
                                    del positions[ticker]

            prev_date = current_date

        # Compute metrics
        equity_series = pd.Series(equity_curve, name="nav")
        equity_series.index = pd.to_datetime(equity_series.index)

        # Benchmark
        benchmark_series = self._get_benchmark(
            config.benchmark, config.start_date, config.end_date
        )

        metrics = compute_metrics(
            equity_curve=equity_series,
            initial_capital=config.initial_capital,
            trades=all_trades,
            benchmark=benchmark_series,
        )

        run_id = f"backtest_{config.start_date}_{config.end_date}_{int(datetime.utcnow().timestamp())}"

        log.info(
            "backtest.complete",
            cagr=round(metrics.cagr * 100, 2),
            sharpe=round(metrics.sharpe_ratio, 3),
            max_dd=round(metrics.max_drawdown * 100, 2),
            n_trades=len(all_trades),
        )

        return BacktestResult(
            config=config,
            metrics=metrics,
            equity_curve=equity_series,
            positions_history=positions_history,
            trades=all_trades,
            benchmark_curve=benchmark_series,
            run_id=run_id,
        )

    async def _run_walk_forward(self, config: BacktestConfig) -> BacktestResult:
        """
        Walk-forward validation: split period into N in-sample + 1 out-of-sample slices.
        Returns aggregate result with sub-results for each period.
        """
        total_days = (config.end_date - config.start_date).days
        period_days = total_days // (config.walk_forward_periods + 1)

        sub_results = []
        current_start = config.start_date

        for i in range(config.walk_forward_periods):
            in_sample_end = current_start + timedelta(days=period_days)
            oos_end = in_sample_end + timedelta(days=period_days // config.walk_forward_periods)

            oos_config = BacktestConfig(
                start_date=in_sample_end,
                end_date=min(oos_end, config.end_date),
                initial_capital=config.initial_capital,
                universe=config.universe,
                rebalance_frequency=config.rebalance_frequency,
                benchmark=config.benchmark,
                walk_forward=False,
            )

            log.info(
                "backtest.walk_forward_period",
                period=i + 1,
                oos_start=oos_config.start_date.isoformat(),
                oos_end=oos_config.end_date.isoformat(),
            )

            result = await self._run_single(oos_config)
            sub_results.append(result)
            current_start = oos_end

        # Aggregate equity curves
        combined_curves = pd.concat([r.equity_curve for r in sub_results])
        combined_trades = []
        for r in sub_results:
            combined_trades.extend(r.trades)

        agg_metrics = compute_metrics(
            equity_curve=combined_curves,
            initial_capital=config.initial_capital,
            trades=combined_trades,
            benchmark=None,
        )

        return BacktestResult(
            config=config,
            metrics=agg_metrics,
            equity_curve=combined_curves,
            positions_history=[],
            trades=combined_trades,
            walk_forward_results=sub_results,
        )

    async def _compute_signals(
        self, universe: list[str], as_of_date: date
    ) -> dict[str, float]:
        """
        Compute target weights using data available through as_of_date.
        Simple implementation: inverse-vol weighting of top momentum tickers.

        Production: would use full ScoringAgent + PortfolioOptimizer pipeline.
        """
        signals: dict[str, float] = {}

        for ticker in universe:
            df = self._ohlcv.get(ticker)
            if df is None or df.empty:
                continue

            # Use data through as_of_date only (no look-ahead)
            hist = df[df.index.date <= as_of_date]  # type: ignore
            if len(hist) < 63:
                continue

            close = hist["close"]

            # 12-1 month momentum (shift(1) enforced by using T-1 data)
            ret_12m = close.iloc[-252] if len(close) >= 252 else close.iloc[0]
            ret_1m = close.iloc[-21] if len(close) >= 21 else close.iloc[0]
            current = close.iloc[-1]

            momentum = (ret_1m / ret_12m) - 1 if ret_12m > 0 else 0.0
            signals[ticker] = momentum

        if not signals:
            return {}

        # Keep top tercile
        sorted_sigs = sorted(signals.items(), key=lambda x: x[1], reverse=True)
        top_n = max(10, len(sorted_sigs) // 3)
        top_tickers = [t for t, _ in sorted_sigs[:top_n]]

        # Inverse-vol weighting
        vol_map: dict[str, float] = {}
        for ticker in top_tickers:
            df = self._ohlcv.get(ticker)
            if df is None:
                continue
            hist = df[df.index.date <= as_of_date]  # type: ignore
            if len(hist) < 21:
                continue
            rets = hist["close"].pct_change().dropna()
            vol = rets.tail(21).std() * (252 ** 0.5)
            vol_map[ticker] = max(vol, 0.01)

        if not vol_map:
            return {}

        inv_vol_sum = sum(1 / v for v in vol_map.values())
        weights = {t: (1 / v) / inv_vol_sum for t, v in vol_map.items()}
        return weights

    def _execute_rebalance(
        self,
        target_weights: dict[str, float],
        positions: dict[str, dict],
        nav: float,
        cash: float,
        execution_date: date,
        slippage_bps: float,
        commission_per_share: float,
    ) -> list[dict]:
        """Compute and simulate trades to reach target weights."""
        trades = []
        slippage_fraction = slippage_bps / 10_000

        # Current weights
        current_values: dict[str, float] = {}
        for ticker, pos in positions.items():
            price = self._get_price(ticker, execution_date)
            if price:
                current_values[ticker] = pos["shares"] * price

        all_tickers = set(target_weights.keys()) | set(current_values.keys())

        for ticker in all_tickers:
            target_w = target_weights.get(ticker, 0.0)
            current_v = current_values.get(ticker, 0.0)
            current_w = current_v / nav if nav > 0 else 0.0

            delta_w = target_w - current_w
            if abs(delta_w) < 0.005:  # skip tiny trades
                continue

            price = self._get_price(ticker, execution_date)
            if not price or price <= 0:
                continue

            delta_value = delta_w * nav
            shares = int(abs(delta_value) / price)
            if shares == 0:
                continue

            side = "buy" if delta_w > 0 else "sell"
            fill = price * (1 + slippage_fraction) if side == "buy" else price * (1 - slippage_fraction)
            commission = shares * commission_per_share

            trades.append({
                "date": execution_date.isoformat(),
                "ticker": ticker,
                "side": side,
                "shares": shares,
                "price": price,
                "fill_price": round(fill, 4),
                "slippage": slippage_fraction,
                "commission": commission,
                "target_weight": target_w,
            })

        return trades

    def _compute_nav(
        self, positions: dict[str, dict], cash: float, as_of: date
    ) -> float:
        invested = sum(
            pos["shares"] * (self._get_price(ticker, as_of) or pos["avg_price"])
            for ticker, pos in positions.items()
        )
        return cash + invested

    def _get_price(self, ticker: str, as_of: date) -> float | None:
        df = self._ohlcv.get(ticker)
        if df is None or df.empty:
            return None
        hist = df[df.index.date <= as_of]  # type: ignore
        if hist.empty:
            return None
        return float(hist["close"].iloc[-1])

    def _get_trading_dates(self, start: date, end: date) -> list[date]:
        dr = pd.date_range(start=start, end=end, freq="B")  # business days
        return [d.date() for d in dr]

    def _get_rebalance_dates(self, trading_dates: list[date], frequency: str) -> set[date]:
        if frequency == "daily":
            return set(trading_dates)
        if frequency == "weekly":
            return {d for d in trading_dates if d.weekday() == 4}  # Fridays
        if frequency == "monthly":
            seen: set[tuple] = set()
            result: set[date] = set()
            for d in trading_dates:
                key = (d.year, d.month)
                if key not in seen:
                    seen.add(key)
                    # Last trading day of month
                    month_dates = [dd for dd in trading_dates if dd.year == d.year and dd.month == d.month]
                    result.add(month_dates[-1])
            return result
        return set(trading_dates)

    def _get_benchmark(
        self, ticker: str, start: date, end: date
    ) -> pd.Series | None:
        df = self._ohlcv.get(ticker)
        if df is None:
            return None
        hist = df[(df.index.date >= start) & (df.index.date <= end)]  # type: ignore
        if hist.empty:
            return None
        return (hist["close"] / hist["close"].iloc[0]) * 100
