"""
Telegram notifier for APEX.

Sends messages to Apoorav's Telegram chat via the existing bot.
Used for:
  - Daily trade summary (4:30 PM ET)
  - Pending approval alerts
  - Risk/circuit-breaker alerts

Uses httpx async client; never raises on failure (best-effort delivery).
"""
from __future__ import annotations

import os
from typing import Any

import httpx
import structlog

log = structlog.get_logger(__name__)

_TELEGRAM_API = "https://api.telegram.org/bot{token}/sendMessage"


def _get_credentials() -> tuple[str, str]:
    """Return (bot_token, chat_id) from env."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    return token, chat_id


async def send_message(text: str, parse_mode: str = "HTML") -> bool:
    """
    Send a Telegram message. Returns True on success, False on failure.
    Never raises — failures are logged and swallowed.
    """
    token, chat_id = _get_credentials()
    if not token or not chat_id:
        log.debug("telegram.not_configured")
        return False

    url = _TELEGRAM_API.format(token=token)
    payload: dict[str, Any] = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": parse_mode,
    }

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(url, json=payload)
            if resp.status_code == 200:
                log.info("telegram.sent", chars=len(text))
                return True
            else:
                log.warning("telegram.send_failed", status=resp.status_code, body=resp.text[:200])
                return False
    except Exception as exc:
        log.warning("telegram.send_error", error=str(exc))
        return False


async def send_daily_summary(
    nav: float,
    daily_return_pct: float,
    n_positions: int,
    cash: float,
    pending_approvals: int,
    fills_today: int,
    regime: str = "unknown",
    top_movers: list[dict] | None = None,
) -> bool:
    """
    Format and send the end-of-day portfolio summary.
    Called at 4:30 PM ET by the daily cron job.
    """
    sign = "📈" if daily_return_pct >= 0 else "📉"
    ret_str = f"{daily_return_pct:+.2f}%"

    lines = [
        f"<b>🤖 APEX Daily Summary</b>",
        f"",
        f"{sign} <b>Return:</b> {ret_str}",
        f"💰 <b>NAV:</b> ${nav:,.0f}",
        f"🏦 <b>Cash:</b> ${cash:,.0f}",
        f"📊 <b>Positions:</b> {n_positions}",
        f"🌍 <b>Regime:</b> {regime}",
    ]

    if fills_today > 0:
        lines.append(f"✅ <b>Fills today:</b> {fills_today}")

    if pending_approvals > 0:
        lines.append(
            f"⏳ <b>Pending approval:</b> {pending_approvals} orders "
            f"— use /approve_all or review at localhost:8000"
        )

    if top_movers:
        lines.append("")
        lines.append("<b>Top movers (unrealized P&amp;L):</b>")
        for m in top_movers[:5]:
            pnl_str = f"{m['pnl']:+.0f}"
            lines.append(f"  {m['ticker']}: ${pnl_str}")

    return await send_message("\n".join(lines))


async def send_pending_approval_alert(
    orders: list[dict],
    expiring_soon: int = 0,
) -> bool:
    """
    Alert about pending approval orders.
    Sent at cycle end when there are pending orders, and daily at 3 PM.
    """
    if not orders:
        return False

    lines = [
        f"<b>⏳ APEX: {len(orders)} Orders Awaiting Approval</b>",
        "",
    ]
    for o in orders[:10]:  # cap at 10 to avoid spam
        side_emoji = "🟢" if o.get("side") == "buy" else "🔴"
        lines.append(
            f"{side_emoji} <b>{o.get('ticker')}</b> "
            f"{o.get('side','').upper()} {o.get('shares',0)} shares"
            f" @ ${o.get('limit_price') or 'mkt'}"
        )

    if len(orders) > 10:
        lines.append(f"  ... and {len(orders) - 10} more")

    if expiring_soon > 0:
        lines.append(f"")
        lines.append(f"⚠️ {expiring_soon} orders will expire at market close (4 PM ET)")

    lines += [
        "",
        "Approve at: <code>localhost:8000/api/trades/pending</code>",
    ]

    return await send_message("\n".join(lines))
