"""
Tests for Telegram notifier (Bug 3) and trade_store expiry methods.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Telegram notifier
# ---------------------------------------------------------------------------

class TestTelegramNotifier:

    @pytest.mark.asyncio
    async def test_send_message_success(self):
        """send_message returns True when Telegram API succeeds."""
        from apex.utils.telegram import send_message

        mock_resp = MagicMock()
        mock_resp.status_code = 200

        with patch("apex.utils.telegram._get_credentials", return_value=("TOKEN", "123")):
            with patch("httpx.AsyncClient") as mock_client_cls:
                mock_client = AsyncMock()
                mock_client.__aenter__ = AsyncMock(return_value=mock_client)
                mock_client.__aexit__ = AsyncMock(return_value=False)
                mock_client.post = AsyncMock(return_value=mock_resp)
                mock_client_cls.return_value = mock_client

                result = await send_message("Hello APEX")

        assert result is True

    @pytest.mark.asyncio
    async def test_send_message_no_credentials(self):
        """send_message returns False silently when not configured."""
        from apex.utils.telegram import send_message

        with patch("apex.utils.telegram._get_credentials", return_value=("", "")):
            result = await send_message("test")

        assert result is False

    @pytest.mark.asyncio
    async def test_send_message_api_failure(self):
        """send_message returns False on non-200 response without raising."""
        from apex.utils.telegram import send_message

        mock_resp = MagicMock()
        mock_resp.status_code = 400
        mock_resp.text = "Bad Request"

        with patch("apex.utils.telegram._get_credentials", return_value=("TOKEN", "123")):
            with patch("httpx.AsyncClient") as mock_client_cls:
                mock_client = AsyncMock()
                mock_client.__aenter__ = AsyncMock(return_value=mock_client)
                mock_client.__aexit__ = AsyncMock(return_value=False)
                mock_client.post = AsyncMock(return_value=mock_resp)
                mock_client_cls.return_value = mock_client

                result = await send_message("test")

        assert result is False

    @pytest.mark.asyncio
    async def test_send_message_network_error(self):
        """send_message returns False on network exception without raising."""
        from apex.utils.telegram import send_message

        with patch("apex.utils.telegram._get_credentials", return_value=("TOKEN", "123")):
            with patch("httpx.AsyncClient") as mock_client_cls:
                mock_client = AsyncMock()
                mock_client.__aenter__ = AsyncMock(return_value=mock_client)
                mock_client.__aexit__ = AsyncMock(return_value=False)
                mock_client.post = AsyncMock(side_effect=Exception("Connection timeout"))
                mock_client_cls.return_value = mock_client

                result = await send_message("test")

        assert result is False

    @pytest.mark.asyncio
    async def test_send_daily_summary_format(self):
        """send_daily_summary builds a non-empty message and calls send_message."""
        from apex.utils import telegram

        with patch.object(telegram, "send_message", AsyncMock(return_value=True)) as mock_send:
            await telegram.send_daily_summary(
                nav=120000.0,
                daily_return_pct=-0.5,
                n_positions=34,
                cash=-18000.0,
                pending_approvals=5,
                fills_today=2,
                regime="risk_on_bull",
                top_movers=[{"ticker": "AMD", "pnl": 5097.0}],
            )

        mock_send.assert_called_once()
        msg = mock_send.call_args[0][0]
        assert "APEX Daily Summary" in msg
        assert "120,000" in msg
        assert "34" in msg

    @pytest.mark.asyncio
    async def test_send_pending_approval_alert(self):
        """send_pending_approval_alert builds correct message."""
        from apex.utils import telegram

        orders = [
            {"ticker": "AAPL", "side": "buy", "shares": 10, "limit_price": 150.0},
            {"ticker": "MSFT", "side": "sell", "shares": 5, "limit_price": 400.0},
        ]

        with patch.object(telegram, "send_message", AsyncMock(return_value=True)) as mock_send:
            await telegram.send_pending_approval_alert(orders=orders, expiring_soon=1)

        mock_send.assert_called_once()
        msg = mock_send.call_args[0][0]
        assert "AAPL" in msg
        assert "MSFT" in msg

    @pytest.mark.asyncio
    async def test_send_pending_approval_empty_list(self):
        """send_pending_approval_alert returns False for empty list."""
        from apex.utils import telegram

        with patch.object(telegram, "send_message", AsyncMock()) as mock_send:
            result = await telegram.send_pending_approval_alert(orders=[])

        assert result is False
        mock_send.assert_not_called()


# ---------------------------------------------------------------------------
# TradeStore expiry methods (Bug 3)
# ---------------------------------------------------------------------------

class TestTradeStoreExpiry:

    @pytest.mark.asyncio
    async def test_expire_stale_pending_returns_list(self):
        """expire_stale_pending_approvals returns list of expired orders."""
        from apex.db.trade_store import TradeStore

        store = TradeStore()

        # Mock get_session to return a fake session with fake rows
        stale_time = datetime.utcnow() - timedelta(hours=25)

        fake_trade = MagicMock()
        fake_trade.id = "abc123"
        fake_trade.ticker = "AAPL"
        fake_trade.action = "buy"
        fake_trade.shares = 10
        fake_trade.order_type = "limit"
        fake_trade.limit_price = 150.0
        fake_trade.fill_price = None
        fake_trade.status = "pending_approval"
        fake_trade.broker_order_id = None
        fake_trade.approved_by = "pending"
        fake_trade.composite_score_at_trade = None
        fake_trade.created_at = stale_time
        fake_trade.filled_at = None

        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = [fake_trade]

        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_session.execute = AsyncMock(return_value=mock_result)

        with patch("apex.db.trade_store.get_session", return_value=mock_session):
            expired = await store.expire_stale_pending_approvals(max_age_hours=20.0)

        assert len(expired) == 1
        assert expired[0]["ticker"] == "AAPL"

    @pytest.mark.asyncio
    async def test_expire_nothing_when_no_stale_orders(self):
        """expire_stale_pending_approvals returns empty list when nothing to expire."""
        from apex.db.trade_store import TradeStore

        store = TradeStore()

        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = []

        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_session.execute = AsyncMock(return_value=mock_result)

        with patch("apex.db.trade_store.get_session", return_value=mock_session):
            expired = await store.expire_stale_pending_approvals(max_age_hours=20.0)

        assert expired == []

    @pytest.mark.asyncio
    async def test_get_pending_approval_count(self):
        """get_pending_approval_count returns correct count."""
        from apex.db.trade_store import TradeStore

        store = TradeStore()

        # 3 pending orders
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = [MagicMock(), MagicMock(), MagicMock()]

        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_session.execute = AsyncMock(return_value=mock_result)

        with patch("apex.db.trade_store.get_session", return_value=mock_session):
            count = await store.get_pending_approval_count()

        assert count == 3
