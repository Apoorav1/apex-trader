"""Backtest routes — run backtests and retrieve results."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field

router = APIRouter()

_backtest_results: dict[str, Any] = {}
_running_backtests: set[str] = set()


class BacktestRequest(BaseModel):
    start_date: str = Field(default="2019-01-01", description="YYYY-MM-DD")
    end_date: str = Field(default="2024-12-31", description="YYYY-MM-DD")
    initial_capital: float = Field(default=100_000.0, gt=0)
    universe: list[str] = Field(default_factory=list, description="Tickers; empty = SP500 top 100")
    rebalance_frequency: str = Field(default="weekly", description="daily | weekly | monthly")
    walk_forward: bool = Field(default=False)
    walk_forward_periods: int = Field(default=4, ge=2, le=10)


@router.post("/run")
async def run_backtest(
    request: BacktestRequest,
    background_tasks: BackgroundTasks,
) -> dict[str, Any]:
    """Queue a backtest run. Returns immediately with a run_id."""
    run_id = f"bt_{int(datetime.utcnow().timestamp())}"
    _running_backtests.add(run_id)

    # In production: run in background task using actual BacktestEngine
    background_tasks.add_task(_run_backtest_task, run_id, request)

    return {
        "run_id": run_id,
        "status": "queued",
        "message": f"Backtest queued. Check /api/v1/backtest/{run_id} for results.",
        "estimated_time_seconds": 30,
    }


@router.get("")
async def list_backtests() -> list[dict]:
    """List all completed backtest runs."""
    return [
        {"run_id": rid, "status": "running" if rid in _running_backtests else "complete", **result}
        for rid, result in _backtest_results.items()
    ]


@router.get("/{run_id}")
async def get_backtest(run_id: str) -> dict[str, Any]:
    """Get results for a specific backtest run."""
    if run_id in _running_backtests:
        return {"run_id": run_id, "status": "running"}
    result = _backtest_results.get(run_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Backtest {run_id} not found.")
    return result


async def _run_backtest_task(run_id: str, request: BacktestRequest) -> None:
    """Background task: actually run the backtest."""
    try:
        from datetime import date
        from apex.data.universe import UniverseManager
        from apex.backtest.engine import BacktestEngine, BacktestConfig

        universe = request.universe or UniverseManager.SP500_TOP100[:30]

        # Fetch data (simplified: use yfinance)
        import asyncio
        ohlcv_data = await _fetch_backtest_data(universe, request.start_date, request.end_date)

        config = BacktestConfig(
            start_date=date.fromisoformat(request.start_date),
            end_date=date.fromisoformat(request.end_date),
            initial_capital=request.initial_capital,
            universe=list(ohlcv_data.keys()),
            rebalance_frequency=request.rebalance_frequency,
            walk_forward=request.walk_forward,
            walk_forward_periods=request.walk_forward_periods,
        )

        engine = BacktestEngine(ohlcv_data)
        result = await engine.run(config)

        _backtest_results[run_id] = {
            "run_id": run_id,
            "status": "complete",
            "metrics": result.metrics.to_dict(),
            "n_trades": len(result.trades),
            "config": {
                "start": request.start_date,
                "end": request.end_date,
                "universe_size": len(config.universe),
                "rebalance_frequency": request.rebalance_frequency,
            },
            "equity_curve": result.equity_curve.tail(252).to_dict(),
        }
    except Exception as exc:
        _backtest_results[run_id] = {"run_id": run_id, "status": "error", "error": str(exc)}
    finally:
        _running_backtests.discard(run_id)


async def _fetch_backtest_data(
    universe: list[str], start: str, end: str
) -> dict[str, Any]:
    """Fetch historical data for backtest."""
    import asyncio
    from datetime import date
    import yfinance as yf

    data = {}
    for ticker in universe:
        try:
            df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
            if not df.empty:
                df.columns = [c.lower() for c in df.columns]
                data[ticker] = df
        except Exception:
            pass
    return data
