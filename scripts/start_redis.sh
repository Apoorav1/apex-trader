#!/bin/bash
# Start Redis for APEX (requires sudo — run once at system boot or before APEX)
# Add to /etc/rc.local or run manually before starting APEX
#
# Quick start: sudo bash scripts/start_redis.sh

if redis-cli ping 2>/dev/null | grep -q PONG; then
    echo "Redis already running."
    exit 0
fi

echo "Starting Redis..."
sudo systemctl start redis-server
sudo systemctl enable redis-server

sleep 1
if redis-cli ping | grep -q PONG; then
    echo "Redis started successfully."
else
    echo "Redis failed to start — APEX will use in-memory L1 cache only (functional but no persistence)."
fi
