"""
TradingAgent — translates approved target weights into broker orders.

Phase 1: Paper trading with human approval required for every trade.
Phase 2: Autonomous mode (require_human_approval=False).

Safety gates:
1. RiskAgent must have approved (state.risk_result.decision == APPROVED)
2. Circuit breaker must not be triggered
3. Per-order size limit enforced
4. Daily order count limit enforced
"""
from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any
from uuid import uuid4

import structlog

from apex.agents.trading.adapters.base import BrokerAdapter
from apex.agents.trading.adapters.mock import MockBroker
from apex.agents.trading.order_manager import OrderManager
from apex.db.store import get_trade_store, get_nav_tracker, get_position_store
from apex.core.agent import AgentState, BaseAgent
from apex.core.config import SystemConfig
from apex.core.events import (
    OrderProposedEvent,
    OrderRejectedEvent,
    TradeExecutedEvent,
    TradeFailedEvent,
)
from apex.core.types import (
    AccountInfo,
    Fill,
    MarketDataSnapshot,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
    RiskDecision,
    TargetPortfolio,
)

log = structlog.get_logger(__name__)


class TradingAgent(BaseAgent):
    """
    Executes approved trades against the broker.

    In human_approval mode (Phase 1):
    - Computes order set
    - Publishes OrderProposedEvent for each order
    - Waits for human approval (via API endpoint) before submitting
    - In this session: adds to state.pending_approval list

    In autonomous mode (Phase 2):
    - Submits immediately after risk approval
    """

    name = "trading_agent"
    description = "Translates approved portfolio weights into broker orders."

    def __init__(
        self,
        broker: BrokerAdapter | None = None,
        config: SystemConfig | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(config=config, **kwargs)
        self.broker = broker or MockBroker()
        self.order_manager = OrderManager()
        self._daily_order_count = 0
        self._halted = False

    async def setup(self) -> None:
        """No event subscriptions needed — called directly by orchestrator."""
        pass

    async def run(self, state: AgentState) -> AgentState:
        """
        Main execution logic.

        1. Verify risk approval
        2. Get current positions from broker
        3. Compute delta orders (current → target)
        4. Filter out tiny trades
        5. If human approval mode: queue for approval and return
        6. If autonomous: submit orders, monitor fills
        """
        start = self._begin_run(state.correlation_id)

        try:
            # 1. Verify risk approved
            if state.risk_result is None:
                state.add_error(self.name, "No risk result in state — cannot trade.")
                self._end_run(start, state.correlation_id)
                return state

            if state.risk_result.decision == RiskDecision.VETOED:
                log.warning(
                    "trading_agent.risk_vetoed",
                    reasons=state.risk_result.reasons,
                )
                self._end_run(start, state.correlation_id)
                return state

            if self._halted:
                state.add_error(self.name, "Trading agent halted — kill switch active.")
                self._end_run(start, state.correlation_id)
                return state

            # Use modified weights if RiskAgent modified them
            target = state.risk_result.modified_weights or {}
            if not target and state.target_portfolio:
                target = state.target_portfolio.weights

            if not target:
                state.add_warning(self.name, "Empty target portfolio — no trades to execute.")
                self._end_run(start, state.correlation_id)
                return state

            # 2. Get current positions
            account = await self.broker.get_account()
            current_weights = {
                p.ticker: p.weight for p in account.positions
            }
            nav = account.nav

            # 3. Compute orders
            orders = self._compute_orders(target, current_weights, account, nav, state.market_snapshot)

            if not orders:
                log.info("trading_agent.no_orders_needed", nav=nav)
                self._end_run(start, state.correlation_id)
                return state

            log.info("trading_agent.orders_computed", count=len(orders), nav=nav)

            # 4. Check daily order limit
            remaining_capacity = self.config.risk.daily_order_limit - self.order_manager.daily_order_count()
            if len(orders) > remaining_capacity:
                log.warning(
                    "trading_agent.order_limit",
                    orders_requested=len(orders),
                    remaining_capacity=remaining_capacity,
                )
                orders = orders[:remaining_capacity]

            # 5. Register orders
            valid_orders = []
            for order in orders:
                if self.order_manager.register(order):
                    valid_orders.append(order)

            if not valid_orders:
                self._end_run(start, state.correlation_id)
                return state

            # 6. Human approval mode (Phase 1) or autonomous
            if self.config.execution.require_human_approval:
                state.pending_approval = valid_orders
                trade_store = get_trade_store()
                for order in valid_orders:
                    order.status = OrderStatus.PENDING_APPROVAL
                    # Persist to DB immediately — survives restarts
                    try:
                        await trade_store.save_proposed_order(order)
                    except Exception as exc:
                        log.warning("trading_agent.db_save_failed", error=str(exc))
                    await self.bus.publish(
                        OrderProposedEvent(
                            source_agent=self.name,
                            correlation_id=state.correlation_id,
                            order=order,
                        )
                    )
                log.info(
                    "trading_agent.pending_approval",
                    count=len(valid_orders),
                    tickers=[o.ticker for o in valid_orders],
                )
            else:
                # Autonomous mode: submit immediately
                executed = await self._execute_orders(valid_orders, state)
                state.executed_orders = executed

        except Exception as exc:
            self._record_error(str(exc))
            state.add_error(self.name, str(exc))
            log.exception("trading_agent.unexpected_error")

        self._end_run(start, state.correlation_id)
        return state

    async def approve_order(self, order_id: str, approved_by: str = "human") -> bool:
        """
        Approve a pending order. Called via API endpoint in Phase 1.
        Submits the order to the broker immediately.
        """
        from uuid import UUID
        uid = UUID(order_id)
        order = self.order_manager.get_order(uid)
        if order is None:
            log.warning("trading_agent.approve_unknown_order", order_id=order_id)
            return False
        if order.status != OrderStatus.PENDING_APPROVAL:
            log.warning(
                "trading_agent.approve_wrong_status",
                order_id=order_id,
                status=order.status.value,
            )
            return False

        order.approved_by = approved_by
        order.status = OrderStatus.APPROVED

        await self.bus.publish(
            OrderProposedEvent(source_agent=self.name, order=order)
        )

        # Submit to broker
        updated = await self.broker.submit_order(order)
        self.order_manager.update_status(
            uid,
            updated.status,
            fill_price=updated.fill_price,
            filled_at=updated.filled_at,
            broker_order_id=updated.broker_order_id,
        )

        if updated.status == OrderStatus.FILLED:
            # Persist fill to DB
            try:
                trade_store = get_trade_store()
                await trade_store.update_order_status(
                    order_id=uid,
                    status=OrderStatus.FILLED,
                    fill_price=updated.fill_price,
                    broker_order_id=updated.broker_order_id,
                    approved_by=approved_by,
                )
                # Refresh and persist positions
                account = await self.broker.get_account()
                pos_store = get_position_store()
                await pos_store.upsert_positions(
                    positions=account.positions,
                    cash=account.cash,
                    nav=account.nav,
                )
                # Record NAV
                nav_tracker = get_nav_tracker()
                await nav_tracker.record(
                    nav=account.nav,
                    cash=account.cash,
                    n_positions=len(account.positions),
                )
            except Exception as exc:
                log.warning("trading_agent.db_post_fill_failed", error=str(exc))

            await self.bus.publish(
                TradeExecutedEvent(
                    source_agent=self.name,
                    order=updated,
                    fill_price=updated.fill_price or 0.0,
                    shares_filled=updated.shares,
                )
            )
            log.info(
                "trading_agent.order_executed",
                ticker=updated.ticker,
                side=updated.side.value,
                shares=updated.shares,
                fill_price=updated.fill_price,
            )
            return True

        return False

    async def reject_order(self, order_id: str, reason: str = "") -> None:
        """Reject a pending order."""
        from uuid import UUID
        uid = UUID(order_id)
        order = self.order_manager.get_order(uid)
        if order:
            order.status = OrderStatus.REJECTED
            await self.bus.publish(
                OrderRejectedEvent(source_agent=self.name, order_id=uid, reason=reason)
            )

    def _compute_orders(
        self,
        target_weights: dict[str, float],
        current_weights: dict[str, float],
        account: AccountInfo,
        nav: float,
        market_snapshot: MarketDataSnapshot | None = None,
    ) -> list[Order]:
        """
        Compute the minimal set of orders to move from current to target weights.

        Sells first (free up cash), then buys.
        Filter out trades below 0.5% NAV (dust trades).
        """
        MIN_TRADE_FRACTION = 0.005  # 0.5% of NAV minimum

        # Build price map from current positions
        price_map: dict[str, float] = {
            p.ticker: p.current_price for p in account.positions
        }

        # Supplement with latest close prices from market snapshot (needed for new buys)
        if market_snapshot is not None:
            for ticker, ohlcv_df in market_snapshot.ohlcv.items():
                if ticker not in price_map and not ohlcv_df.empty and "close" in ohlcv_df.columns:
                    price_map[ticker] = float(ohlcv_df["close"].iloc[-1])

        orders: list[Order] = []

        # All tickers involved
        all_tickers = set(target_weights.keys()) | set(current_weights.keys())

        for ticker in all_tickers:
            current_w = current_weights.get(ticker, 0.0)
            target_w = target_weights.get(ticker, 0.0)
            delta_w = target_w - current_w

            # Skip tiny trades
            if abs(delta_w) < MIN_TRADE_FRACTION:
                continue

            # Get current price
            price = price_map.get(ticker)
            if price is None or price <= 0:
                continue

            # Compute share delta
            delta_value = delta_w * nav
            shares = int(abs(delta_value) / price)
            if shares == 0:
                continue

            # Enforce per-order size limit
            order_value = shares * price
            if order_value > self.config.risk.max_order_size_usd:
                shares = int(self.config.risk.max_order_size_usd / price)
                if shares == 0:
                    continue

            side = OrderSide.BUY if delta_w > 0 else OrderSide.SELL

            # Select order type
            order_type, limit_price = self._select_order_type(
                order_value=shares * price,
                price=price,
            )

            order = Order(
                ticker=ticker,
                side=side,
                shares=shares,
                order_type=order_type,
                limit_price=limit_price,
                status=OrderStatus.PROPOSED,
            )
            orders.append(order)

        # Sort: sells first (free cash for buys), then buys sorted by delta
        sells = sorted([o for o in orders if o.side == OrderSide.SELL], key=lambda o: -o.shares)
        buys = sorted([o for o in orders if o.side == OrderSide.BUY], key=lambda o: -o.shares)
        return sells + buys

    def _select_order_type(
        self, order_value: float, price: float
    ) -> tuple[OrderType, float | None]:
        """
        Select order type based on order size.
        Small: market | medium: limit | large: VWAP
        """
        if order_value < 1_000:
            return OrderType.MARKET, None
        elif order_value < self.config.execution.large_order_threshold_usd:
            tolerance = self.config.execution.limit_order_tolerance_bps / 10_000
            return OrderType.LIMIT, round(price * (1 + tolerance), 2)
        else:
            return OrderType.VWAP, None

    async def _execute_orders(
        self, orders: list[Order], state: AgentState
    ) -> list[Order]:
        """Submit orders to broker (autonomous mode)."""
        executed = []
        for order in orders:
            try:
                updated = await self.broker.submit_order(order)
                self.order_manager.update_status(
                    order.id,
                    updated.status,
                    fill_price=updated.fill_price,
                    filled_at=updated.filled_at,
                    broker_order_id=updated.broker_order_id,
                )
                if updated.status == OrderStatus.FILLED:
                    executed.append(updated)
                    await self.bus.publish(
                        TradeExecutedEvent(
                            source_agent=self.name,
                            correlation_id=state.correlation_id,
                            order=updated,
                            fill_price=updated.fill_price or 0.0,
                            shares_filled=updated.shares,
                        )
                    )
                elif updated.status in (OrderStatus.ERROR, OrderStatus.REJECTED):
                    await self.bus.publish(
                        TradeFailedEvent(
                            source_agent=self.name,
                            order=updated,
                            failure_reason=str(updated.metadata.get("error", "")),
                        )
                    )
            except Exception as exc:
                log.error(
                    "trading_agent.submit_error",
                    ticker=order.ticker,
                    error=str(exc),
                )
                state.add_error(self.name, f"Submit error for {order.ticker}: {exc}")

        return executed
