#!/usr/bin/env python3
"""
Approve today's pending_approval trades → submit to Alpaca paper.
Expire stale pending_approval trades from previous days.
"""
from __future__ import annotations

import asyncio
import os
import sqlite3
import sys
from datetime import date, datetime
from pathlib import Path
from uuid import UUID

# Load .env
env_file = Path(__file__).parent.parent / ".env"
if env_file.exists():
    for line in env_file.read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip())

os.environ.setdefault("PAPER_TRADING_ONLY", "true")

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide as AlpacaOrderSide, TimeInForce
from alpaca.trading.requests import LimitOrderRequest, MarketOrderRequest

DB_PATH = Path(__file__).parent.parent / "apex.db"
TODAY = date.today().isoformat()


def get_pending_trades(conn: sqlite3.Connection) -> tuple[list[dict], list[dict]]:
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute(
        "SELECT * FROM trades WHERE status = 'pending_approval' ORDER BY created_at DESC"
    )
    all_pending = [dict(r) for r in cur.fetchall()]
    today_trades = [t for t in all_pending if t["created_at"].startswith(TODAY)]
    stale_trades = [t for t in all_pending if not t["created_at"].startswith(TODAY)]
    return today_trades, stale_trades


def expire_stale(conn: sqlite3.Connection, stale: list[dict]) -> int:
    cur = conn.cursor()
    ids = [t["id"] for t in stale]
    if not ids:
        return 0
    placeholders = ",".join("?" * len(ids))
    cur.execute(
        f"UPDATE trades SET status='expired', rejection_reason='stale - expired by admin' WHERE id IN ({placeholders})",
        ids,
    )
    conn.commit()
    return len(ids)


def submit_to_alpaca(trade: dict, client: TradingClient) -> tuple[str, str | None]:
    """Submit one trade to Alpaca. Returns (status, broker_order_id|error)."""
    try:
        side = AlpacaOrderSide.BUY if trade["side"] == "buy" else AlpacaOrderSide.SELL
        qty = int(trade["shares"])
        symbol = trade["ticker"]

        if trade["order_type"] == "market" or not trade["limit_price"]:
            req = MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=side,
                time_in_force=TimeInForce.DAY,
            )
        else:
            req = LimitOrderRequest(
                symbol=symbol,
                qty=qty,
                side=side,
                time_in_force=TimeInForce.DAY,
                limit_price=round(float(trade["limit_price"]), 2),
            )

        order = client.submit_order(req)
        broker_id = str(order.id)
        status = str(order.status.value)
        return status, broker_id
    except Exception as exc:
        return "error", str(exc)


def update_trade_status(
    conn: sqlite3.Connection,
    trade_id: str,
    status: str,
    broker_order_id: str | None,
    approved_by: str = "human",
    rejection_reason: str | None = None,
) -> None:
    cur = conn.cursor()
    # Map Alpaca statuses → our DB statuses
    status_map = {
        "new": "submitted",
        "accepted": "submitted",
        "pending_new": "submitted",
        "accepted_for_bidding": "submitted",
        "partially_filled": "submitted",
        "filled": "filled",
        "canceled": "expired",
        "expired": "expired",
        "rejected": "rejected",
        "error": "rejected",
    }
    db_status = status_map.get(status, "submitted")
    cur.execute(
        """UPDATE trades SET status=?, broker_order_id=?, approved_by=?, rejection_reason=?, submitted_at=?
           WHERE id=?""",
        (
            db_status,
            broker_order_id,
            approved_by,
            rejection_reason,
            datetime.utcnow().isoformat(),
            trade_id,
        ),
    )
    conn.commit()


def main():
    conn = sqlite3.connect(str(DB_PATH))
    today_trades, stale_trades = get_pending_trades(conn)

    print(f"Today ({TODAY}): {len(today_trades)} pending trades to approve")
    print(f"Stale (previous days): {len(stale_trades)} trades to expire\n")

    # --- Expire stale ---
    if stale_trades:
        print(f"Expiring {len(stale_trades)} stale trades...")
        n = expire_stale(conn, stale_trades)
        for t in stale_trades:
            print(f"  ❌ EXPIRED  {t['ticker']:6s} {t['side']:4s} x{t['shares']} (created {t['created_at'][:10]})")
        print(f"  → {n} records marked expired\n")
    else:
        print("No stale trades to expire.\n")

    # --- Approve today's trades ---
    if not today_trades:
        print("No today's trades to approve.")
        conn.close()
        return

    api_key = os.environ["ALPACA_API_KEY"]
    secret_key = os.environ["ALPACA_SECRET_KEY"]
    client = TradingClient(api_key=api_key, secret_key=secret_key, paper=True)

    buys = [t for t in today_trades if t["side"] == "buy"]
    sells = [t for t in today_trades if t["side"] == "sell"]

    print(f"Submitting {len(today_trades)} trades to Alpaca paper ({len(sells)} sells first, then {len(buys)} buys)...\n")

    results = {"submitted": 0, "filled": 0, "error": 0, "rejected": 0}

    # Process sells first (free up cash/positions before buys)
    for trade in sells + buys:
        alpaca_status, broker_id_or_err = submit_to_alpaca(trade, client)
        if alpaca_status == "error":
            print(f"  ❌ ERROR  {trade['ticker']:6s} {trade['side']:4s} x{trade['shares']:3d} → {broker_id_or_err[:80]}")
            update_trade_status(conn, trade["id"], "error", None, rejection_reason=broker_id_or_err)
            results["error"] += 1
        elif alpaca_status in ("filled",):
            print(f"  ✅ FILLED  {trade['ticker']:6s} {trade['side']:4s} x{trade['shares']:3d} → {broker_id_or_err}")
            update_trade_status(conn, trade["id"], alpaca_status, broker_id_or_err)
            results["filled"] += 1
        else:
            limit_str = f"@{trade['limit_price']}" if trade["limit_price"] else "@mkt"
            print(f"  📤 {alpaca_status.upper():12s} {trade['ticker']:6s} {trade['side']:4s} x{trade['shares']:3d} {limit_str:10s} → {broker_id_or_err}")
            update_trade_status(conn, trade["id"], alpaca_status, broker_id_or_err)
            results["submitted"] += 1

    print(f"\n{'─'*60}")
    print(f"Summary: {results['submitted']+results['filled']} submitted ({results['filled']} filled), {results['error']} errors")
    conn.close()


if __name__ == "__main__":
    main()
