"""
Central store accessor — single import point for all DB stores.
Singletons created lazily on first access.
"""
from __future__ import annotations

from apex.db.nav_tracker import NAVTracker
from apex.db.position_store import PositionStore
from apex.db.trade_store import TradeStore

_position_store: PositionStore | None = None
_trade_store: TradeStore | None = None
_nav_tracker: NAVTracker | None = None


def get_position_store() -> PositionStore:
    global _position_store
    if _position_store is None:
        _position_store = PositionStore()
    return _position_store


def get_trade_store() -> TradeStore:
    global _trade_store
    if _trade_store is None:
        _trade_store = TradeStore()
    return _trade_store


def get_nav_tracker() -> NAVTracker:
    global _nav_tracker
    if _nav_tracker is None:
        _nav_tracker = NAVTracker()
    return _nav_tracker
