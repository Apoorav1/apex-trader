"""
Abstract broker adapter interface.
All broker implementations must implement this interface.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from apex.core.types import AccountInfo, Fill, Order, OrderStatus, Position


class BrokerAdapter(ABC):
    """
    Abstract interface for all broker implementations.

    Implementations:
    - MockBroker: deterministic in-memory (tests)
    - PaperAlpacaAdapter: Alpaca paper trading
    - LiveAlpacaAdapter: Alpaca live (requires two-flag enable)
    """

    name: str = "abstract"
    is_paper: bool = True

    @abstractmethod
    async def submit_order(self, order: Order) -> Order:
        """Submit order to broker. Returns updated Order with broker_order_id and status."""
        ...

    @abstractmethod
    async def cancel_order(self, order: Order) -> bool:
        """Cancel a pending order. Returns True if successfully cancelled."""
        ...

    @abstractmethod
    async def get_order_status(self, broker_order_id: str) -> OrderStatus:
        """Poll order status from broker."""
        ...

    @abstractmethod
    async def get_positions(self) -> list[Position]:
        """Return current open positions."""
        ...

    @abstractmethod
    async def get_account(self) -> AccountInfo:
        """Return current account state (NAV, cash, positions)."""
        ...

    @abstractmethod
    async def get_fills(self, broker_order_id: str) -> list[Fill]:
        """Return fills for a submitted order."""
        ...

    @abstractmethod
    async def health_check(self) -> bool:
        """Return True if broker API is reachable and operational."""
        ...

    async def close(self) -> None:
        """Cleanup connections. Called on shutdown."""
        pass
