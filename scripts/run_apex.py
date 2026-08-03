#!/usr/bin/env python3
"""
APEX — Main Entry Point

Runs the daily trading cycle on a schedule (or once if --once flag is given).
Can be run directly or via systemd/cron.

Usage:
    python scripts/run_apex.py              # run on schedule
    python scripts/run_apex.py --once       # run once and exit
    python scripts/run_apex.py --dry-run    # run without submitting orders
"""
from __future__ import annotations

import argparse
import asyncio
import os
import signal
import sys
from datetime import datetime, time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import structlog
from dotenv import load_dotenv

load_dotenv()

log = structlog.get_logger(__name__)

# Market hours (Eastern Time)
MARKET_OPEN = time(9, 35)    # 5 min after open
MARKET_CLOSE = time(15, 45)  # 15 min before close
DAILY_CYCLE_TIME = time(9, 40)   # Main daily run
DAILY_SUMMARY_TIME = time(16, 30)  # End-of-day summary + expiry (Bug 3)

_shutdown = asyncio.Event()


def handle_signal(signum: int, frame: object) -> None:
    log.info("apex.signal_received", signal=signum)
    _shutdown.set()


async def build_system() -> object:
    """Assemble all agents and return the orchestrator."""
    from apex.agents.market_data.agent import MarketDataAgent
    from apex.agents.research.agent import ResearchAgent
    from apex.agents.scoring.agent import ScoringAgent
    from apex.agents.explanation.agent import ExplanationAgent
    from apex.agents.learning.agent import LearningAgent
    from apex.agents.trading.agent import TradingAgent
    from apex.agents.trading.adapters.alpaca_paper import PaperAlpacaAdapter
    from apex.core.config import load_config
    from apex.core.orchestrator import APEXOrchestrator
    from apex.data.universe import UniverseManager

    config = load_config()

    # Universe
    universe_mgr = UniverseManager()
    universe = universe_mgr.get_universe(config.universe.type)
    log.info("apex.universe_loaded", size=len(universe))

    # Data router (yfinance as default for now)
    try:
        from apex.data.providers.yfinance import YFinanceProvider
        from apex.data.cache import DataCache
        from apex.data.router import DataRouter
        cache = DataCache(
            redis_url=os.environ.get("REDIS_URL", "redis://localhost:6379"),
            cache_dir=config.data.cache_dir,
        )
        router = DataRouter(
            providers=[YFinanceProvider()],
            cache=cache,
        )
    except Exception as exc:
        log.warning("apex.data_router_failed", error=str(exc), fallback="mock")
        router = None

    # Broker
    try:
        broker = PaperAlpacaAdapter(
            max_order_size_usd=config.risk.max_order_size_usd,
        )
        log.info("apex.broker_connected", broker="alpaca_paper")
    except Exception as exc:
        log.warning("apex.broker_failed", error=str(exc), fallback="mock")
        from apex.agents.trading.adapters.mock import MockBroker
        broker = MockBroker(initial_cash=config.portfolio.initial_capital)

    # Build agents
    market_data = MarketDataAgent(router=router, universe=universe, config=config)
    research = ResearchAgent(config=config)
    scoring = ScoringAgent(config=config)
    
    # Lazy imports for agents built by subagents
    try:
        from apex.agents.portfolio.agent import PortfolioManagerAgent
        portfolio = PortfolioManagerAgent(config=config)
    except ImportError:
        from apex.core.agent import BaseAgent, AgentState
        class _StubPortfolio(BaseAgent):
            name = "portfolio_manager"
            async def setup(self): pass
            async def run(self, state: AgentState) -> AgentState:
                log.warning("portfolio_agent.stub_mode")
                return state
        portfolio = _StubPortfolio(config=config)

    try:
        from apex.agents.risk.agent import RiskAgent
        risk = RiskAgent(config=config)
    except ImportError:
        from apex.core.agent import BaseAgent, AgentState
        from apex.core.types import RiskCheckResult, RiskDecision
        class _StubRisk(BaseAgent):
            name = "risk_agent"
            async def setup(self): pass
            async def run(self, state: AgentState) -> AgentState:
                log.warning("risk_agent.stub_mode_approving_all")
                state.risk_result = RiskCheckResult(decision=RiskDecision.APPROVED)
                return state
        risk = _StubRisk(config=config)

    trading = TradingAgent(broker=broker, config=config)
    explanation = ExplanationAgent(config=config)
    learning = LearningAgent(config=config)

    # Persona layer — optional, gracefully skipped if import fails
    persona = None
    try:
        from apex.agents.personas import PersonaLayerAgent
        persona = PersonaLayerAgent(config=config)
        log.info("persona_layer.enabled", personas=5)
    except Exception as exc:
        log.warning("persona_layer.disabled", reason=str(exc))

    orchestrator = APEXOrchestrator(
        market_data_agent=market_data,
        research_agent=research,
        scoring_agent=scoring,
        portfolio_agent=portfolio,
        risk_agent=risk,
        trading_agent=trading,
        explanation_agent=explanation,
        learning_agent=learning,
        persona_agent=persona,
        config=config,
    )

    await orchestrator.initialize_all_agents()
    # --- DB INIT ---
    from apex.db.engine import init_db
    await init_db()
    log.info("apex.db_ready")

    # --- POSITION RECONCILIATION ---
    from apex.agents.trading.reconciler import PositionReconciler
    from apex.db.store import get_position_store, get_trade_store, get_nav_tracker
    reconciler = PositionReconciler(
        broker=broker,
        position_store=get_position_store(),
        trade_store=get_trade_store(),
    )
    result = await reconciler.reconcile()
    if result.success:
        log.info(
            "apex.reconciliation_complete",
            broker_nav=round(result.broker_nav, 2),
            n_positions=len(result.broker_positions),
            clean=result.is_clean,
            discrepancies=len(result.missing_in_db) + len(result.extra_in_db) + len(result.quantity_mismatches),
        )
    else:
        log.error("apex.reconciliation_failed", errors=result.errors)

    # --- INJECT DB STORES INTO API ROUTES ---
    from apex.api.routes import portfolio as portfolio_route
    from apex.api.routes import trades as trades_route
    portfolio_route.set_trading_agent(trading)
    trades_route.set_trading_agent(trading)

    log.info("apex.system_ready")
    return orchestrator


async def run_once(dry_run: bool = False) -> None:
    """Run one full cycle and exit."""
    log.info("apex.run_once_start", dry_run=dry_run)
    orchestrator = await build_system()
    state = await orchestrator.run_cycle(trigger="manual", dry_run=dry_run)

    # Record NAV after cycle — Bug 6 fix: fetch SPY return for benchmark
    try:
        from apex.db.store import get_nav_tracker, get_position_store
        account = await orchestrator.agents["trading"].broker.get_account()
        nav_tracker = get_nav_tracker()
        pos_store = get_position_store()
        await pos_store.upsert_positions(
            positions=account.positions, cash=account.cash, nav=account.nav
        )

        # Fetch SPY daily return for alpha computation
        spy_return = None
        try:
            import yfinance as yf
            from datetime import date, timedelta
            yesterday = (date.today() - timedelta(days=1)).isoformat()
            spy = yf.download("SPY", start=yesterday, end=date.today().isoformat(),
                              progress=False, auto_adjust=True)
            if not spy.empty and len(spy) >= 1:
                closes = spy["Close"].dropna().values
                if len(closes) >= 2:
                    spy_return = float((closes[-1] - closes[-2]) / closes[-2])
                elif len(closes) == 1:
                    # Only today's bar — use weekly change as proxy
                    spy_return = None
        except Exception as spy_exc:
            log.debug("apex.spy_fetch_failed", error=str(spy_exc))

        await nav_tracker.record(
            nav=account.nav,
            cash=account.cash,
            n_positions=len(account.positions),
            benchmark_return=spy_return,
            regime=getattr(state, "regime", None),
        )
        log.info("apex.nav_recorded", nav=round(account.nav, 2), spy_return=spy_return)
    except Exception as exc:
        log.warning("apex.nav_record_failed", error=str(exc))

    print("\n" + "="*60)
    print("APEX Cycle Complete")
    print("="*60)
    print(f"Trades executed:    {len(state.executed_orders)}")
    print(f"Pending approval:   {len(state.pending_approval)}")
    print(f"Errors:             {len(state.errors)}")
    print(f"Regime:             {state.regime}")
    if state.errors:
        print("\nErrors:")
        for e in state.errors:
            print(f"  - {e}")
    if state.pending_approval:
        print(f"\n{len(state.pending_approval)} orders awaiting approval:")
        for order in state.pending_approval:
            print(f"  {order.side.value.upper()} {order.shares}x {order.ticker} @ ${order.limit_price or 'market'}")
        print("\nApprove via: POST /api/v1/trades/{id}/approve")
    print("="*60)


async def run_scheduled() -> None:
    """Run on a schedule — daily at DAILY_CYCLE_TIME."""
    log.info("apex.scheduled_mode_start")
    orchestrator = await build_system()

    while not _shutdown.is_set():
        now = datetime.now()
        current_time = now.time()
        is_weekday = now.weekday() < 5  # Mon-Fri

        if is_weekday and current_time >= DAILY_CYCLE_TIME and current_time <= MARKET_CLOSE:
            # Check if we already ran today
            last_run_day = getattr(run_scheduled, "_last_run_day", None)
            if last_run_day != now.date():
                log.info("apex.daily_cycle_trigger", time=now.isoformat())
                try:
                    await orchestrator.run_cycle(trigger="scheduled")
                except Exception as exc:
                    log.error("apex.cycle_failed", error=str(exc))
                run_scheduled._last_run_day = now.date()

        # Bug 3 fix: daily summary + expire stale approvals at 4:30 PM ET
        if is_weekday and current_time >= DAILY_SUMMARY_TIME:
            last_summary_day = getattr(run_scheduled, "_last_summary_day", None)
            if last_summary_day != now.date():
                log.info("apex.daily_summary_trigger")
                try:
                    await orchestrator.run_daily_summary()
                except Exception as exc:
                    log.error("apex.daily_summary_failed", error=str(exc))
                run_scheduled._last_summary_day = now.date()

        # Sleep 60 seconds between checks
        try:
            await asyncio.wait_for(_shutdown.wait(), timeout=60.0)
        except asyncio.TimeoutError:
            pass

    log.info("apex.shutdown_complete")


def main() -> None:
    parser = argparse.ArgumentParser(description="APEX Autonomous Trading System")
    parser.add_argument("--once", action="store_true", help="Run one cycle and exit")
    parser.add_argument("--dry-run", action="store_true", help="Run without submitting orders")
    parser.add_argument("--skip-research", action="store_true", help="Skip AI thesis generation (faster, no LLM needed)")
    parser.add_argument("--log-level", default="INFO", help="Log level")
    args = parser.parse_args()

    # Setup logging
    import logging
    logging.basicConfig(level=args.log_level)
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, args.log_level, logging.INFO)
        ),
    )

    # Signal handlers
    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    if args.skip_research:
        os.environ["APEX_SKIP_RESEARCH"] = "true"

    if args.once or args.dry_run:
        asyncio.run(run_once(dry_run=args.dry_run))
    else:
        asyncio.run(run_scheduled())


if __name__ == "__main__":
    main()
