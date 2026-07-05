"""
PositionReconciler — broker vs local DB diff on every startup.

On startup, APEX:
1. Fetches actual positions from broker (source of truth)
2. Compares with what's stored in the local DB
3. Logs all discrepancies
4. Updates DB to match broker (broker wins)
5. Flags any orders that were pending but now show as filled/cancelled

This ensures the system is always in sync even if it crashed mid-cycle.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import structlog

from apex.agents.trading.adapters.base import BrokerAdapter
from apex.core.types import Position
from apex.db.position_store import PositionStore
from apex.db.trade_store import TradeStore
from apex.core.types import OrderStatus

log = structlog.get_logger(__name__)


@dataclass
class ReconciliationResult:
    success: bool
    broker_nav: float
    broker_cash: float
    broker_positions: list[Position]

    # Discrepancies found
    missing_in_db: list[str] = field(default_factory=list)    # broker has, DB doesn't
    extra_in_db: list[str] = field(default_factory=list)      # DB has, broker doesn't
    quantity_mismatches: list[dict] = field(default_factory=list)
    pending_fills_found: list[str] = field(default_factory=list)  # orders now filled

    errors: list[str] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        return (
            not self.missing_in_db
            and not self.extra_in_db
            and not self.quantity_mismatches
        )


class PositionReconciler:
    """
    Reconcile local DB positions against broker on startup.
    Broker is always the source of truth.
    """

    def __init__(
        self,
        broker: BrokerAdapter,
        position_store: PositionStore,
        trade_store: TradeStore,
    ) -> None:
        self._broker = broker
        self._position_store = position_store
        self._trade_store = trade_store

    async def reconcile(self) -> ReconciliationResult:
        """
        Full reconciliation. Call once on startup before any trading.
        Returns ReconciliationResult with details of what was found and fixed.
        """
        log.info("reconciler.start")

        try:
            # 1. Fetch broker state
            account = await self._broker.get_account()
            broker_positions = {p.ticker: p for p in account.positions}
            broker_nav = account.nav
            broker_cash = account.cash

            log.info(
                "reconciler.broker_state",
                nav=round(broker_nav, 2),
                cash=round(broker_cash, 2),
                n_positions=len(broker_positions),
            )

            # 2. Fetch local DB state
            db_positions, db_cash, db_nav = await self._position_store.get_latest_positions()
            db_position_map = {p.ticker: p for p in db_positions}

            result = ReconciliationResult(
                success=True,
                broker_nav=broker_nav,
                broker_cash=broker_cash,
                broker_positions=list(broker_positions.values()),
            )

            # 3. Find discrepancies
            broker_tickers = set(broker_positions.keys())
            db_tickers = set(db_position_map.keys())

            # In broker but not in DB
            for ticker in broker_tickers - db_tickers:
                result.missing_in_db.append(ticker)
                log.warning("reconciler.missing_in_db", ticker=ticker,
                            broker_shares=broker_positions[ticker].shares)

            # In DB but not in broker (position closed externally?)
            for ticker in db_tickers - broker_tickers:
                result.extra_in_db.append(ticker)
                log.warning("reconciler.extra_in_db", ticker=ticker,
                            db_shares=db_position_map[ticker].shares)

            # Quantity mismatches
            for ticker in broker_tickers & db_tickers:
                b_shares = broker_positions[ticker].shares
                d_shares = db_position_map[ticker].shares
                if abs(b_shares - d_shares) > 0:
                    result.quantity_mismatches.append({
                        "ticker": ticker,
                        "broker_shares": b_shares,
                        "db_shares": d_shares,
                        "diff": b_shares - d_shares,
                    })
                    log.warning(
                        "reconciler.quantity_mismatch",
                        ticker=ticker,
                        broker=b_shares,
                        db=d_shares,
                    )

            # 4. Broker wins — update DB to match
            await self._position_store.upsert_positions(
                positions=list(broker_positions.values()),
                cash=broker_cash,
                nav=broker_nav,
            )

            # 5. Check pending orders — did any fill while we were offline?
            pending = await self._trade_store.get_pending_orders()
            for order_dict in pending:
                order_id = order_dict["id"]
                broker_order_id = order_dict.get("broker_order_id")
                if broker_order_id:
                    try:
                        status = await self._broker.get_order_status(broker_order_id)
                        if status == OrderStatus.FILLED:
                            await self._trade_store.update_order_status(
                                order_id=order_id,
                                status=OrderStatus.FILLED,
                            )
                            result.pending_fills_found.append(order_dict["ticker"])
                            log.info("reconciler.pending_now_filled",
                                     ticker=order_dict["ticker"],
                                     broker_order_id=broker_order_id)
                    except Exception as exc:
                        log.warning("reconciler.order_check_failed",
                                    order_id=order_id, error=str(exc))

            # 6. Log summary
            if result.is_clean:
                log.info("reconciler.clean", nav=round(broker_nav, 2),
                         n_positions=len(broker_positions))
            else:
                log.warning(
                    "reconciler.discrepancies_fixed",
                    missing_in_db=result.missing_in_db,
                    extra_in_db=result.extra_in_db,
                    quantity_mismatches=len(result.quantity_mismatches),
                    db_nav=round(db_nav, 2),
                    broker_nav=round(broker_nav, 2),
                )

        except Exception as exc:
            log.error("reconciler.failed", error=str(exc))
            result = ReconciliationResult(
                success=False,
                broker_nav=0.0,
                broker_cash=0.0,
                broker_positions=[],
                errors=[str(exc)],
            )

        return result
