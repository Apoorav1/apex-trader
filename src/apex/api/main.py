"""
APEX FastAPI Application — REST + WebSocket backend.

All agent state is served through this API.
The dashboard connects here for real-time updates.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from apex.api.routes import (
    backtest,
    performance,
    portfolio,
    research,
    risk,
    scores,
    system,
    trades,
)
from apex.api.websocket import router as ws_router

log = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle."""
    log.info("apex_api.starting")
    # Initialize global state holders (populated when orchestrator runs)
    app.state.last_cycle_time = None
    app.state.current_nav = 0.0
    app.state.pending_orders = []
    yield
    log.info("apex_api.shutdown")


def create_app() -> FastAPI:
    app = FastAPI(
        title="APEX — Autonomous Portfolio EXecution",
        description="Institutional-grade AI investment manager API",
        version="1.0.0",
        lifespan=lifespan,
    )

    # CORS — allow dashboard dev server
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",   # Vite dev server
            "http://localhost:3000",
            "http://localhost:8000",
            os.environ.get("DASHBOARD_URL", ""),
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register routers
    app.include_router(portfolio.router, prefix="/api/v1/portfolio", tags=["Portfolio"])
    app.include_router(trades.router,    prefix="/api/v1/trades",    tags=["Trades"])
    app.include_router(scores.router,    prefix="/api/v1/scores",    tags=["Scores"])
    app.include_router(research.router,  prefix="/api/v1/research",  tags=["Research"])
    app.include_router(performance.router, prefix="/api/v1/performance", tags=["Performance"])
    app.include_router(risk.router,      prefix="/api/v1/risk",      tags=["Risk"])
    app.include_router(backtest.router,  prefix="/api/v1/backtest",  tags=["Backtest"])
    app.include_router(system.router,    prefix="/api/v1/system",    tags=["System"])
    app.include_router(ws_router,        prefix="/ws",               tags=["WebSocket"])

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "1.0.0",
            "timestamp": datetime.utcnow().isoformat(),
            "environment": os.environ.get("APEX_ENV", "paper"),
        }

    @app.get("/")
    async def root() -> dict[str, str]:
        return {"message": "APEX API — see /docs for API documentation"}

    return app


app = create_app()
