"""
APEX Orchestrator — LangGraph StateGraph that sequences all agents.

Daily cycle:
  MarketData → Research → Scoring → Portfolio → Risk → Trading → Explanation → Learning

The graph supports conditional branching:
- If data quality too low → skip to Explanation (log error)
- If risk vetoes → skip Trading → go to Explanation
- If circuit breaker → halt immediately

The state object (AgentState) flows through all nodes.
Each agent reads from and writes to it.
"""
from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any
from uuid import uuid4

import structlog
from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from apex.core.agent import AgentState
from apex.core.bus import EventBus, get_bus
from apex.core.config import SystemConfig, get_config
from apex.core.events import CycleCompleteEvent, CycleStartEvent, SystemHaltEvent
from apex.core.types import RiskDecision
from apex.db.store import get_trade_store

log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Node names (constants for edge routing)
# ---------------------------------------------------------------------------

NODE_MARKET_DATA = "market_data"
NODE_RESEARCH = "research"
NODE_SCORING = "scoring"
NODE_PERSONA = "persona_layer"
NODE_PORTFOLIO = "portfolio"
NODE_RISK = "risk"
NODE_TRADING = "trading"
NODE_EXPLANATION = "explanation"
NODE_LEARNING = "learning"
NODE_HALT = "halt"


def _should_continue_after_data(state: AgentState) -> str:
    """After data fetch: continue if we have valid data, halt if not."""
    if state.halted:
        return NODE_HALT
    if state.market_snapshot is None or not state.market_snapshot.universe:
        log.warning("orchestrator.no_data", errors=state.errors)
        return NODE_HALT
    return NODE_RESEARCH


def _should_continue_after_risk(state: AgentState) -> str:
    """After risk check: go to trading if approved, skip to explanation if vetoed."""
    if state.halted:
        return NODE_HALT
    if state.risk_result and state.risk_result.decision == RiskDecision.VETOED:
        log.info("orchestrator.risk_vetoed", reasons=state.risk_result.reasons)
        return NODE_EXPLANATION
    return NODE_TRADING


def _check_halt(state: AgentState) -> str:
    """Generic halt check after any node."""
    if state.halted:
        return NODE_HALT
    return END


class APEXOrchestrator:
    """
    Builds and runs the APEX daily cycle as a LangGraph StateGraph.

    Usage:
        orchestrator = APEXOrchestrator(agents)
        await orchestrator.run_cycle()
    """

    def __init__(
        self,
        market_data_agent: Any,
        research_agent: Any,
        scoring_agent: Any,
        portfolio_agent: Any,
        risk_agent: Any,
        trading_agent: Any,
        explanation_agent: Any,
        learning_agent: Any,
        persona_agent: Any | None = None,
        config: SystemConfig | None = None,
        bus: EventBus | None = None,
    ) -> None:
        self.agents = {
            NODE_MARKET_DATA: market_data_agent,
            NODE_RESEARCH: research_agent,
            NODE_SCORING: scoring_agent,
            NODE_PORTFOLIO: portfolio_agent,
            NODE_RISK: risk_agent,
            NODE_TRADING: trading_agent,
            NODE_EXPLANATION: explanation_agent,
            NODE_LEARNING: learning_agent,
        }
        self._persona_agent = persona_agent  # optional; None = skip persona layer
        self.config = config or get_config()
        self.bus = bus or get_bus()
        self._graph: CompiledStateGraph | None = None
        self._build_graph()

    def _build_graph(self) -> None:
        """Assemble the LangGraph StateGraph."""

        # Wrap each agent's run() into a node function
        async def run_market_data(state: AgentState) -> AgentState:
            return await self.agents[NODE_MARKET_DATA].run(state)

        async def run_research(state: AgentState) -> AgentState:
            return await self.agents[NODE_RESEARCH].run(state)

        async def run_scoring(state: AgentState) -> AgentState:
            return await self.agents[NODE_SCORING].run(state)

        async def run_persona(state: AgentState) -> AgentState:
            if self._persona_agent is None:
                return state
            try:
                return await self._persona_agent.run(state)
            except Exception as exc:  # never let persona failures kill the cycle
                log.warning("orchestrator.persona_error", error=str(exc))
                return state

        async def run_portfolio(state: AgentState) -> AgentState:
            return await self.agents[NODE_PORTFOLIO].run(state)

        async def run_risk(state: AgentState) -> AgentState:
            return await self.agents[NODE_RISK].run(state)

        async def run_trading(state: AgentState) -> AgentState:
            return await self.agents[NODE_TRADING].run(state)

        async def run_explanation(state: AgentState) -> AgentState:
            return await self.agents[NODE_EXPLANATION].run(state)

        async def run_learning(state: AgentState) -> AgentState:
            return await self.agents[NODE_LEARNING].run(state)

        async def halt_node(state: AgentState) -> AgentState:
            log.warning(
                "orchestrator.halt",
                reason=state.halt_reason,
                errors=state.errors,
            )
            await self.bus.publish(
                SystemHaltEvent(
                    source_agent="orchestrator",
                    reason=state.halt_reason or "Unknown halt condition",
                    triggered_by="orchestrator",
                )
            )
            return state

        # Build the graph
        builder = StateGraph(AgentState)

        # Add nodes
        builder.add_node(NODE_MARKET_DATA, run_market_data)
        builder.add_node(NODE_RESEARCH, run_research)
        builder.add_node(NODE_SCORING, run_scoring)
        builder.add_node(NODE_PERSONA, run_persona)
        builder.add_node(NODE_PORTFOLIO, run_portfolio)
        builder.add_node(NODE_RISK, run_risk)
        builder.add_node(NODE_TRADING, run_trading)
        builder.add_node(NODE_EXPLANATION, run_explanation)
        builder.add_node(NODE_LEARNING, run_learning)
        builder.add_node(NODE_HALT, halt_node)

        # Entry point
        builder.set_entry_point(NODE_MARKET_DATA)

        # Conditional edge after market data
        builder.add_conditional_edges(
            NODE_MARKET_DATA,
            _should_continue_after_data,
            {
                NODE_RESEARCH: NODE_RESEARCH,
                NODE_HALT: NODE_HALT,
            },
        )

        # Linear edges: research → scoring → persona → portfolio
        builder.add_edge(NODE_RESEARCH, NODE_SCORING)
        builder.add_edge(NODE_SCORING, NODE_PERSONA)
        builder.add_edge(NODE_PERSONA, NODE_PORTFOLIO)

        # Conditional edge after risk check
        builder.add_conditional_edges(
            NODE_RISK,
            _should_continue_after_risk,
            {
                NODE_TRADING: NODE_TRADING,
                NODE_EXPLANATION: NODE_EXPLANATION,
                NODE_HALT: NODE_HALT,
            },
        )
        builder.add_edge(NODE_PORTFOLIO, NODE_RISK)

        # Trading → Explanation → Learning → END
        builder.add_edge(NODE_TRADING, NODE_EXPLANATION)
        builder.add_edge(NODE_EXPLANATION, NODE_LEARNING)
        builder.add_edge(NODE_LEARNING, END)

        # Halt always goes to END
        builder.add_edge(NODE_HALT, END)

        self._graph = builder.compile()
        log.info("orchestrator.graph_built")

    async def run_cycle(
        self,
        trigger: str = "scheduled",
        dry_run: bool = False,
    ) -> AgentState:
        """
        Execute one full trading cycle.

        Args:
            trigger: What triggered this cycle ("scheduled", "manual", "event_driven")
            dry_run: If True, run all agents but skip actual order submission

        Returns:
            Final AgentState after all agents have run.
        """
        correlation_id = uuid4()
        cycle_start = datetime.utcnow()

        # Initialize cycle state
        state = AgentState(
            correlation_id=correlation_id,
            cycle_date=cycle_start,
            cycle_start=cycle_start,
        )

        log.info(
            "orchestrator.cycle_start",
            correlation_id=str(correlation_id),
            trigger=trigger,
            dry_run=dry_run,
        )

        await self.bus.publish(
            CycleStartEvent(
                source_agent="orchestrator",
                correlation_id=correlation_id,
                cycle_date=cycle_start,
                trigger=trigger,
            )
        )

        # Bug 1 fix: poll for fills on any open submitted orders BEFORE running the cycle.
        # This ensures position state is fresh before we compute new target weights.
        if not dry_run:
            trading_agent = self.agents.get(NODE_TRADING)
            if trading_agent is not None and hasattr(trading_agent, "poll_open_fills"):
                try:
                    fills = await trading_agent.poll_open_fills()
                    if fills:
                        log.info("orchestrator.pre_cycle_fills", fills_found=fills)
                except Exception as exc:
                    log.warning("orchestrator.fill_poll_failed", error=str(exc))

        # Run the graph
        try:
            if self._graph is None:
                raise RuntimeError("Graph not built — call _build_graph() first.")

            final_state = await self._graph.ainvoke(state)

        except Exception as exc:
            log.exception("orchestrator.cycle_failed", error=str(exc))
            state.add_error("orchestrator", str(exc))
            final_state = state

        # Record cycle end
        cycle_end = datetime.utcnow()
        if isinstance(final_state, dict):
            # LangGraph may return dict — convert back
            final_state = state

        final_state.cycle_end = cycle_end
        duration = (cycle_end - cycle_start).total_seconds()

        n_executed = len(final_state.executed_orders)
        n_pending = len(final_state.pending_approval)

        await self.bus.publish(
            CycleCompleteEvent(
                source_agent="orchestrator",
                correlation_id=correlation_id,
                cycle_date=cycle_start,
                trades_executed=n_executed,
                trades_pending_approval=n_pending,
                errors=final_state.errors,
                duration_seconds=duration,
            )
        )

        log.info(
            "orchestrator.cycle_complete",
            correlation_id=str(correlation_id),
            duration_seconds=round(duration, 1),
            trades_executed=n_executed,
            trades_pending_approval=n_pending,
            errors=len(final_state.errors),
        )

        # Bug 3 fix: alert on pending approvals after each cycle (best-effort)
        if not dry_run and n_pending > 0:
            try:
                from apex.utils.telegram import send_pending_approval_alert
                from apex.db.store import get_trade_store
                trade_store = get_trade_store()
                pending = await trade_store.get_pending_orders()
                await send_pending_approval_alert(
                    orders=pending,
                    expiring_soon=0,
                )
            except Exception as exc:
                log.warning("orchestrator.approval_alert_failed", error=str(exc))

        return final_state

    async def run_daily_summary(self) -> None:
        """
        Bug 3 fix: send end-of-day summary and expire stale pending approvals.
        Called at 4:30 PM ET by the APEX daily cron.
        """
        from apex.utils.telegram import send_daily_summary
        from apex.db.store import get_trade_store, get_position_store, get_nav_tracker
        from apex.db.engine import get_session
        from apex.db.models import Trade
        from sqlalchemy import select, func

        try:
            # 1. Expire yesterday's un-approved orders
            trade_store = get_trade_store()
            expired = await trade_store.expire_stale_pending_approvals(max_age_hours=20.0)
            if expired:
                log.info("orchestrator.expired_orders", count=len(expired))

            # 2. Gather portfolio snapshot for summary
            pos_store = get_position_store()
            snapshot = await pos_store.get_latest()
            nav = snapshot.nav if snapshot else 0.0
            cash = snapshot.cash if snapshot else 0.0
            n_positions = len(snapshot.positions) if snapshot else 0

            # 3. Daily return from DB
            from apex.db.engine import get_session
            from apex.db.models import DailyPerformance
            daily_return_pct = 0.0
            regime = "unknown"
            fills_today = 0
            try:
                async with get_session() as session:
                    from datetime import date
                    today = date.today().isoformat()
                    stmt = select(DailyPerformance).where(DailyPerformance.date == today)
                    result = await session.execute(stmt)
                    row = result.scalar_one_or_none()
                    if row:
                        daily_return_pct = float(row.daily_return or 0) * 100
                        regime = row.regime or "unknown"
                        fills_today = row.trade_count or 0
            except Exception:
                pass

            # 4. Pending approvals count
            pending_count = await trade_store.get_pending_approval_count()

            # 5. Top movers from positions
            top_movers = []
            if snapshot and snapshot.positions:
                movers = [
                    {"ticker": p.ticker, "pnl": p.unrealized_pnl}
                    for p in snapshot.positions
                ]
                top_movers = sorted(movers, key=lambda x: abs(x["pnl"]), reverse=True)[:5]

            # 6. Send
            await send_daily_summary(
                nav=nav,
                daily_return_pct=daily_return_pct,
                n_positions=n_positions,
                cash=cash,
                pending_approvals=pending_count,
                fills_today=fills_today,
                regime=regime,
                top_movers=top_movers,
            )

        except Exception as exc:
            log.exception("orchestrator.daily_summary_failed", error=str(exc))

    async def initialize_all_agents(self) -> None:
        """Initialize all agents (subscribe to events, open connections)."""
        for name, agent in self.agents.items():
            try:
                await agent.initialize()
                log.info("orchestrator.agent_initialized", agent=name)
            except Exception as exc:
                log.error("orchestrator.agent_init_failed", agent=name, error=str(exc))

        # Persona agent is stored separately — must be initialized explicitly
        if self._persona_agent is not None:
            try:
                await self._persona_agent.initialize()
                log.info("orchestrator.agent_initialized", agent="persona_layer")
            except Exception as exc:
                log.error("orchestrator.agent_init_failed", agent="persona_layer", error=str(exc))

    async def health_check(self) -> dict[str, Any]:
        """Return health status of all agents."""
        health: dict[str, Any] = {}
        for name, agent in self.agents.items():
            h = await agent.health_check()
            health[name] = {
                "status": h.status.value,
                "last_run": h.last_run.isoformat() if h.last_run else None,
                "error_count": h.error_count,
                "last_error": h.last_error,
            }
        return health
