#!/usr/bin/env python3
"""
Approve and submit all pending_approval trades from DB to Alpaca paper.
Approved by: Apoorav (via Telegram, 2026-07-09)
"""

import os
import sqlite3
import sys
from datetime import datetime

# Load env
env_path = os.path.join(os.path.dirname(__file__), '..', '.env')
with open(env_path) as f:
    for line in f:
        line = line.strip()
        if line and not line.startswith('#') and '=' in line:
            k, v = line.split('=', 1)
            os.environ.setdefault(k.strip(), v.strip())

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

API_KEY = os.environ['ALPACA_API_KEY']
SECRET_KEY = os.environ['ALPACA_SECRET_KEY']
DB_PATH = os.path.join(os.path.dirname(__file__), '..', 'apex.db')

client = TradingClient(API_KEY, SECRET_KEY, paper=True)

conn = sqlite3.connect(DB_PATH)
conn.row_factory = sqlite3.Row
c = conn.cursor()

c.execute("SELECT * FROM trades WHERE status='pending_approval' ORDER BY created_at")
trades = c.fetchall()

print(f"Found {len(trades)} pending trades to approve and submit")
print(f"Approved by: Apoorav | Time: {datetime.utcnow().isoformat()}Z\n")

approved = 0
failed = 0
skipped = 0
errors = []

for trade in trades:
    trade_id = trade['id']
    ticker = trade['ticker']
    action = trade['action']
    shares = trade['shares']
    limit_price = trade['limit_price']

    if shares is None or shares <= 0:
        print(f"  SKIP  {ticker} — invalid shares ({shares})")
        skipped += 1
        continue

    side = OrderSide.BUY if action == 'buy' else OrderSide.SELL

    try:
        # Use market order (limit prices are stale from Jul 6)
        req = MarketOrderRequest(
            symbol=ticker,
            qty=shares,
            side=side,
            time_in_force=TimeInForce.DAY,
        )
        order = client.submit_order(req)
        broker_id = str(order.id)
        fill_price = float(order.filled_avg_price) if order.filled_avg_price else None
        status = order.status.value if hasattr(order.status, 'value') else str(order.status)

        # Update DB
        db_status = 'filled' if 'fill' in status else 'submitted'
        c.execute("""
            UPDATE trades SET
                status=?,
                approved_by='apoorav',
                broker_order_id=?,
                fill_price=?,
                filled_at=?
            WHERE id=?
        """, (db_status, broker_id, fill_price, datetime.utcnow().isoformat(), trade_id))

        print(f"  ✅  {action.upper():4} {shares:3}x {ticker:6} → broker_id={broker_id[:8]}... status={status}")
        approved += 1

    except Exception as e:
        err = str(e)
        errors.append(f"{ticker}: {err}")
        # Mark as rejected in DB if it's a hard error
        c.execute("""
            UPDATE trades SET status='rejected', approved_by='apoorav'
            WHERE id=?
        """, (trade_id,))
        print(f"  ❌  {action.upper():4} {shares:3}x {ticker:6} → ERROR: {err[:80]}")
        failed += 1

conn.commit()
conn.close()

print(f"\n{'='*50}")
print(f"RESULTS: {approved} submitted | {skipped} skipped | {failed} failed")
if errors:
    print("\nErrors:")
    for e in errors[:10]:
        print(f"  {e}")
