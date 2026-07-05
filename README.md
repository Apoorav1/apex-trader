# APEX — Autonomous Portfolio EXecution

> Institutional-grade AI investment manager. Starts with $10,000 and manages it autonomously over time.

## Status

| Phase | Status |
|-------|--------|
| Phase 1: Paper trading + Dashboard + Research | 🟡 In Progress |
| Phase 2: Autonomous mode + Learning | ⚪ Planned |
| Phase 3: Live trading + IBKR | ⚪ Planned |

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for the complete system design (1,962 lines).

**7 autonomous agents:**

```
MarketData → Research → Scoring → Portfolio → Risk → Trading → Explanation → Learning
```

- **MarketDataAgent** — fetches OHLCV, fundamentals, macro, news, filings
- **ResearchAgent** — AI-powered investment thesis generation (Claude / Llama3)
- **ScoringAgent** — 8-dimension composite scoring (0–100 per ticker)
- **PortfolioManagerAgent** — Black-Litterman optimizer + constraints
- **RiskAgent** — VaR, stress tests, circuit breaker (safety-critical)
- **TradingAgent** — Alpaca paper trading, human approval mode (Phase 1)
- **ExplanationAgent** — AI rationale for every trade (no silent trades)
- **LearningAgent** — P&L attribution, dimension IC tracking, regime classification

## Quick Start

```bash
# 1. Copy and fill in environment variables
cp .env.example .env
# Fill in ALPACA_API_KEY, ANTHROPIC_API_KEY, etc.

# 2. Start database services
make db-up

# 3. Install dependencies
make install

# 4. Run migrations
make db-migrate

# 5. Run one cycle (with human approval mode)
python scripts/run_apex.py --once

# 6. Start the API server
make run-api

# 7. Start the dashboard (in another terminal)
make run-dashboard
```

## Configuration

All config lives in `configs/system.yaml`. Override any value via environment variable:

```bash
APEX__PORTFOLIO__MAX_POSITIONS=25
APEX__RISK__DAILY_LOSS_LIMIT=-0.03
```

## Phase 1 Approval Workflow

In Phase 1, all trades require human approval before execution:

1. System runs daily cycle, proposes orders
2. Orders appear in the dashboard at `/trades` (Pending Approval tab)
3. Also visible at `GET /api/v1/trades/pending`
4. Approve: `POST /api/v1/trades/{id}/approve`
5. Reject: `POST /api/v1/trades/{id}/reject`
6. Telegram notification sent for each proposed trade

## Testing

```bash
make test              # full suite with coverage
make test-unit         # unit tests only (fast, no external calls)
make test-integration  # integration tests (requires running services)
make backtest          # quick 1-year smoke backtest
```

## Directory Structure

```
apex-trader/
├── ARCHITECTURE.md          # Complete system design
├── configs/system.yaml      # System configuration
├── src/apex/
│   ├── core/                # Types, events, config, event bus, orchestrator
│   ├── agents/              # All 7 agents + learning
│   ├── data/                # Provider abstraction + 5 data sources
│   ├── features/            # Feature pipeline (no look-ahead bias)
│   ├── backtest/            # Backtest engine + metrics
│   ├── knowledge/           # ChromaDB + semantic search
│   ├── api/                 # FastAPI REST + WebSocket
│   └── db/                  # PostgreSQL + DuckDB models
├── dashboard/               # React + Vite dashboard
├── scripts/
│   ├── run_apex.py          # Main entry point
│   └── run_backtest.py      # Backtest runner
└── tests/
    ├── unit/                # 45 unit tests
    └── integration/         # Integration tests
```

## Safety

- **Paper trading only** by default (`PAPER_TRADING_ONLY=true`)
- **Human approval required** for every trade in Phase 1
- **Kill switch** is irreversible within the process
- **Circuit breakers** halt on: daily loss > 2%, drawdown > 20%, 5 consecutive API errors
- **RiskAgent** independently validates every proposed portfolio before execution
- **Audit log** is append-only — every decision recorded with git SHA

## Data Sources (Phase 1)

| Provider | Data | API Key |
|----------|------|---------|
| Alpaca | OHLCV (real-time + historical) | Required |
| yfinance | OHLCV + fundamentals | Free |
| Finnhub | News, earnings, estimates | Free tier |
| SEC EDGAR | Filings (8-K, 10-K, 10-Q) | None |
| FRED | Macro data (VIX, rates, CPI) | Free |

## Performance Targets

| Metric | Target |
|--------|--------|
| CAGR | > 15% |
| Sharpe Ratio | > 1.2 |
| Max Drawdown | < -20% |
| Alpha vs SPY | > 3% |
| Explanation Coverage | 100% |
