# APEX — Autonomous Portfolio EXecution
## Institutional-Grade AI Investment Manager — Architecture Document

**Version:** 1.0  
**Date:** 2026-07-04  
**Status:** Design Complete / Pre-Implementation  
**Author:** SparkyBot (Principal AI Engineer)

---

## Table of Contents

1. [Vision & Goals](#1-vision--goals)
2. [System Overview](#2-system-overview)
3. [Design Principles](#3-design-principles)
4. [Agent Architecture](#4-agent-architecture)
5. [Data Architecture](#5-data-architecture)
6. [Knowledge Base](#6-knowledge-base)
7. [Decision Framework](#7-decision-framework)
8. [Portfolio Optimization](#8-portfolio-optimization)
9. [Risk Management](#9-risk-management)
10. [Execution Layer](#10-execution-layer)
11. [Learning System](#11-learning-system)
12. [Technology Stack](#12-technology-stack)
13. [Database Schema](#13-database-schema)
14. [API Design](#14-api-design)
15. [Dashboard](#15-dashboard)
16. [Security & Compliance](#16-security--compliance)
17. [Engineering Standards](#17-engineering-standards)
18. [Phased Roadmap](#18-phased-roadmap)
19. [Migration from v1](#19-migration-from-v1)
20. [Risk & Mitigations](#20-risks--mitigations)

---

## 1. Vision & Goals

### 1.1 Mission

APEX is an AI investment manager that autonomously constructs, manages, and optimizes
a U.S. equity portfolio starting from $10,000, compounding capital over many years while
maximizing long-term risk-adjusted returns.

It is not a backtest engine or a demo. It is designed as a production system that operates
continuously, explains every decision, learns from outcomes, and can eventually manage
real capital with institutional-grade risk controls.

### 1.2 Investment Objective

- **Starting Capital:** $10,000 (paper) → $10,000 (live)
- **Benchmark:** S&P 500 (SPY)
- **Target:** Annualized alpha > 3% over rolling 3-year periods
- **Max Acceptable Drawdown:** -25% (portfolio level)
- **Universe:** U.S. listed equities (NYSE, NASDAQ, AMEX) initially

### 1.3 Success Metrics

| Metric | Target | Minimum |
|--------|--------|---------|
| Annualized Return | > 15% | > 10% |
| Sharpe Ratio | > 1.2 | > 0.8 |
| Sortino Ratio | > 1.8 | > 1.2 |
| Maximum Drawdown | < -20% | < -25% |
| Alpha (vs SPY) | > 3% | > 0% |
| Beta | 0.6 – 1.0 | 0.4 – 1.2 |
| Information Ratio | > 0.5 | > 0.2 |
| Win Rate | > 55% | > 48% |
| Annualized Turnover | < 200% | < 400% |
| Explanation Coverage | 100% | 100% |

### 1.4 Non-Goals (Phase 1)

- High-frequency trading
- Options, futures, crypto, bonds
- Multi-account management
- Tax-loss harvesting (Phase 3)
- Margin / leverage (Phase 3)

---

## 2. System Overview

### 2.1 High-Level Architecture

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                              APEX SYSTEM                                     │
│                                                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                        AGENT ORCHESTRATOR                           │    │
│  │                    (LangGraph StateGraph)                           │    │
│  │                                                                     │    │
│  │   MarketData → Research → Scoring → Portfolio → Risk → Trading     │    │
│  │       ↑           ↑          ↑          ↑        ↑       ↑        │    │
│  │       └───────────┴──────────┴──────────┴────────┴───────┘        │    │
│  │                          EVENT BUS                                  │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│           │                  │                   │                          │
│           ▼                  ▼                   ▼                          │
│  ┌──────────────┐  ┌──────────────────┐  ┌──────────────┐                 │
│  │  DATA LAYER  │  │  KNOWLEDGE BASE  │  │  AUDIT STORE │                 │
│  │              │  │                  │  │              │                 │
│  │ Multi-source │  │ ChromaDB vectors │  │ DuckDB OLAP  │                 │
│  │ abstraction  │  │ PostgreSQL ops   │  │ Immutable    │                 │
│  │ caching      │  │ Graph (Neo4j-    │  │ JSONL audit  │                 │
│  │              │  │  compatible)     │  │              │                 │
│  └──────────────┘  └──────────────────┘  └──────────────┘                 │
│           │                                      │                          │
│           ▼                                      ▼                          │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │                           API LAYER (FastAPI)                        │  │
│  │          REST  ·  WebSocket  ·  MCP endpoints                        │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
│           │                                                                  │
│           ▼                                                                  │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │                      DASHBOARD (React + Vite)                        │  │
│  │    Portfolio · P&L · Risk · Research · Trades · Explanations         │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 2.2 Data Flow

```
1. TRIGGER
   Market open (9:30 AM ET) or scheduled cron
   → Orchestrator starts daily cycle

2. DATA FETCH
   MarketDataAgent collects:
   - OHLCV for all universe members
   - Fundamentals (quarterly, cached)
   - Macro indicators (daily)
   - News + sentiment (hourly)
   - SEC filings (on-publish)
   Publishes: DataReadyEvent

3. RESEARCH
   ResearchAgent reacts to DataReadyEvent:
   - Updates investment theses (AI-generated)
   - Re-scores sentiment, fundamentals, momentum
   - Flags any material events (earnings, filings)
   Publishes: ThesesUpdatedEvent

4. SCORING
   ScoringFramework computes composite 0–100 scores:
   - Valuation / Growth / Momentum / Quality
   - Macro / Sentiment / Technical / Risk
   Publishes: ScoresReadyEvent

5. PORTFOLIO CONSTRUCTION
   PortfolioManagerAgent:
   - Reads current positions + target scores
   - Runs optimizer (Black-Litterman default)
   - Generates target weight vector
   Publishes: TargetPortfolioEvent

6. RISK VALIDATION
   RiskAgent reviews target portfolio:
   - VaR, drawdown, concentration, correlation
   - Can VETO individual positions or entire rebalance
   - Issues RiskApprovedEvent or RiskVetoEvent

7. EXECUTION
   TradingAgent (only if RiskApprovedEvent):
   - Computes order set (delta from current)
   - Applies order sizing (VWAP / limit for large, market for small)
   - Submits to broker (Alpaca paper)
   - Monitors fills
   Publishes: TradeExecutedEvent

8. EXPLANATION
   ExplanationAgent reacts to TradeExecutedEvent:
   - Generates human-readable rationale per trade
   - Stores to knowledge base
   - Optionally notifies user

9. LEARNING
   LearningAgent (end of day / weekly):
   - Attributes P&L to decisions
   - Updates model performance tracking
   - Identifies patterns in winners vs losers
   - Flags strategy drift
```

---

## 3. Design Principles

### 3.1 Auditability First

Every decision must be reproducible from stored state. The system logs:
- All inputs that informed each decision
- The decision logic version (git SHA)
- The output (weights, orders, explanations)
- The outcome (actual fills, P&L impact)

No black boxes. Every AI model call is logged with prompt + response.

### 3.2 Defense in Depth for Risk

Risk controls exist at three independent layers:
1. **Agent level** — RiskAgent can veto any trade
2. **Execution level** — TradingAgent enforces per-order limits before submission
3. **Broker level** — Alpaca's own margin / buying-power checks

A bug in one layer cannot cause an unchecked trade.

### 3.3 Human-in-the-Loop (Phase 1)

In Phase 1, all trades require explicit human approval before execution.
The system proposes; the human decides.

Phase 2 introduces autonomous mode with configurable approval thresholds.
Phase 3 is fully autonomous with circuit-breaker overrides.

### 3.4 Stateless Agents, Stateful World

Each agent is stateless in its logic — given the same inputs it produces the same outputs.
World state (positions, prices, knowledge base) lives in persistent stores, not in memory.
This enables:
- Crash recovery without state loss
- Deterministic replay for debugging
- Easy horizontal scaling

### 3.5 Provider Abstraction

Every external service (data, AI model, broker) is accessed through a typed abstract
interface. The implementation is swappable without changing business logic. This means:
- Switching from yfinance to Polygon requires changing one line in config
- Switching from Claude to GPT-5 requires changing one line in config
- Switching from Alpaca to IBKR requires implementing one interface

### 3.6 No Look-Ahead Bias by Construction

All features computed for time T use only data available at T-1.
The `FeaturePipeline` enforces this structurally via `.shift(1)` and validates
at runtime. Violations cause hard errors, not warnings.

---

## 4. Agent Architecture

### 4.1 Agent Framework

All agents extend a common `BaseAgent` class built on LangGraph.

```python
class BaseAgent(ABC):
    name: str
    description: str
    tools: list[BaseTool]

    async def run(self, state: AgentState) -> AgentState: ...
    async def on_event(self, event: BaseEvent) -> None: ...
    def health_check(self) -> HealthStatus: ...
```

The orchestrator is a LangGraph `StateGraph` where agents are nodes and
events are edges. The state machine enforces the correct execution order
and allows conditional branching (e.g., skip execution if risk vetoes).

```
MarketDataAgent
    │
    ▼
ResearchAgent ──── KnowledgeBase
    │
    ▼
ScoringAgent
    │
    ▼
PortfolioManagerAgent ──── Optimizer
    │
    ▼
RiskAgent ──── [VETO branch → ExplanationAgent → END]
    │
    ▼ (approved)
TradingAgent ──── BrokerAdapter
    │
    ▼
ExplanationAgent ──── KnowledgeBase
    │
    ▼
LearningAgent
    │
    ▼
END (publish DailyCycleCompleteEvent)
```

### 4.2 Agent: MarketDataAgent

**Purpose:** Single source of truth for all market data. No other agent
calls data providers directly.

**Responsibilities:**
- Fetch OHLCV for entire universe (daily, pre-market)
- Fetch fundamentals (P/E, P/B, EV/EBITDA, ROE, ROIC, FCF yield, etc.)
- Fetch macro indicators (VIX, Fed Funds Rate, 10Y yield, CPI, PMI, etc.)
- Fetch news headlines + compute sentiment scores
- Fetch SEC filings (8-K, 10-K, 10-Q) via EDGAR API
- Fetch analyst estimates (consensus EPS, revenue, price targets)
- Fetch insider transactions
- Cache all data with TTL; serve from cache when valid
- Validate data quality (stale, missing, outliers)

**Outputs:**
```python
@dataclass
class MarketDataSnapshot:
    as_of: datetime
    universe: list[str]              # active tickers
    ohlcv: dict[str, pd.DataFrame]   # ticker → OHLCV
    fundamentals: dict[str, FundamentalsData]
    macro: MacroData
    news: dict[str, list[NewsItem]]
    filings: dict[str, list[Filing]]
    analyst_estimates: dict[str, AnalystEstimates]
    insider_activity: dict[str, list[InsiderTransaction]]
    sentiment_scores: dict[str, float]  # -1.0 to 1.0
```

**Data Provider Hierarchy (fallback chain):**
```
Primary:   Alpaca Market Data (real-time, historical)
Secondary: yfinance (historical, fundamentals)
Tertiary:  Finnhub (news, earnings, estimates)
Quaternary: SEC EDGAR (filings, direct API)
Macro:      FRED (Federal Reserve Economic Data)
```

**Caching Strategy:**
- OHLCV (daily bars): Cache 24h, invalidate at market open
- Fundamentals: Cache 7 days (quarterly data changes slowly)
- Macro: Cache 1h for VIX/rates, 24h for CPI/PMI
- News: Cache 15min
- Filings: Cache until new filing detected (RSS polling)

### 4.3 Agent: ResearchAgent

**Purpose:** Generate and maintain investment theses for every universe member.
Acts as a financial analyst powered by AI.

**Responsibilities:**
- For each ticker, maintain a living investment thesis document
- Re-evaluate theses when material events occur (earnings, filings, news)
- Assess: quality, growth, value, momentum, management, moat, macro impact
- Generate buy/hold/sell recommendations with supporting evidence
- Research new potential additions to the universe
- Track thesis accuracy over time (was the thesis correct?)

**Thesis Structure:**
```python
@dataclass
class InvestmentThesis:
    ticker: str
    company_name: str
    sector: str
    as_of: datetime
    version: int

    # Qualitative assessment (AI-generated)
    summary: str                    # 2-3 sentence summary
    bull_case: str                  # key upside drivers
    bear_case: str                  # key risks
    moat_assessment: str            # competitive advantage analysis
    management_quality: str         # capital allocation, track record
    industry_dynamics: str          # tailwinds / headwinds

    # Quantitative scores (0-10 each)
    quality_score: float
    growth_score: float
    value_score: float
    momentum_score: float
    profitability_score: float
    capital_efficiency_score: float
    sentiment_score: float
    macro_sensitivity_score: float  # 0 = insensitive, 10 = highly macro-driven

    # Valuation
    intrinsic_value_estimate: float | None   # DCF or comparable
    current_price: float
    margin_of_safety: float | None           # (IV - price) / price

    # Recommendation
    recommendation: Literal["strong_buy", "buy", "hold", "sell", "strong_sell"]
    confidence: float               # 0.0 – 1.0
    target_price_12m: float | None
    expected_return_12m: float | None

    # Evidence
    supporting_data: dict[str, Any]
    key_risks: list[str]
    catalysts: list[str]            # expected near-term catalysts

    # Provenance
    model_used: str
    prompt_hash: str                # hash of prompt for reproducibility
    sources: list[str]
```

**AI Model Usage:**
- Primary: Claude Sonnet 4 (Anthropic) — reasoning + synthesis
- Fallback: Local Llama3 on Orin (cost-free, lower quality)
- Embeddings: Voyage AI (or OpenAI) for thesis storage in ChromaDB

**Trigger Conditions:**
- Daily: Re-score momentum + sentiment for all tickers
- Weekly: Full thesis refresh for all portfolio holdings
- On-event: Earnings release, 8-K filing, major news headline

### 4.4 Agent: ScoringAgent

**Purpose:** Translate raw data + theses into a single normalized composite
score (0–100) for every ticker. This score drives portfolio weighting.

**Composite Score Components:**

| Dimension | Weight | Source |
|-----------|--------|--------|
| Valuation | 15% | P/E, P/B, EV/EBITDA vs sector median; FCF yield |
| Growth | 15% | Revenue/EPS growth rate, guidance, estimate revisions |
| Quality | 15% | ROE, ROIC, debt/equity, FCF margin, earnings stability |
| Momentum | 15% | 12-1m price momentum, RSI, earnings momentum, estimate revisions |
| Profitability | 10% | Gross margin, operating margin, net margin vs peers |
| Sentiment | 10% | News sentiment, social sentiment, analyst sentiment |
| Macro Fit | 10% | Alignment with current macro regime |
| Technical | 5% | Price vs SMA 50/200, volume trend, breakout signals |
| Capital Efficiency | 5% | Asset turnover, capital allocation history |
| AI/Supply Chain Trend | 0%* | Exposure to AI infrastructure / supply chain themes |

*Weight given to thematic overlays is configurable and evolves with the Learning Agent.

**Score Formula:**

```
composite_score = Σ(dimension_score_i × weight_i) × confidence_multiplier

Where:
- dimension_score_i ∈ [0, 100]
- Σ weights = 1.0
- confidence_multiplier ∈ [0.5, 1.0] based on data quality + recency
```

**Score Output:**
```python
@dataclass
class CompositeScore:
    ticker: str
    as_of: datetime
    composite: float           # 0–100
    percentile_rank: float     # vs current universe
    dimension_scores: dict[str, float]
    confidence: float
    data_quality_flags: list[str]
    score_delta_7d: float      # change vs 7 days ago
    score_delta_30d: float
```

### 4.5 Agent: PortfolioManagerAgent

**Purpose:** Translate composite scores into a target portfolio weight vector
that maximizes risk-adjusted expected returns subject to constraints.

**Optimization Methods (configurable):**

1. **Black-Litterman (default)**
   - Market equilibrium weights as prior
   - Views expressed as deviations from equilibrium, scaled by composite scores
   - Confidence of views proportional to score confidence
   - Produces posterior expected returns → feed to MVO optimizer

2. **Risk Parity**
   - Each position contributes equal risk (volatility-weighted)
   - Works well in low-signal environments
   - Use as fallback when Black-Litterman confidence is low

3. **Kelly Criterion (fractional)**
   - Fractional Kelly (0.25×) to limit position sizes
   - Uses expected return + variance from scoring model
   - Maximum position size capped at 2× Kelly recommendation

4. **Equal Weight**
   - Fallback for high-uncertainty regimes
   - Used during market stress events

**Portfolio Constraints:**
```python
constraints = PortfolioConstraints(
    max_position_size=0.10,      # max 10% in any single name
    min_position_size=0.005,     # min 0.5% (avoid dust positions)
    max_sector_exposure=0.30,    # max 30% in any GICS sector
    max_single_factor_exposure=0.40,  # max 40% in any factor
    min_positions=10,            # minimum 10 holdings
    max_positions=40,            # maximum 40 holdings
    max_cash=0.20,               # max 20% cash
    min_cash=0.02,               # always keep 2% cash buffer
    max_turnover_per_cycle=0.30, # max 30% portfolio turnover per rebalance
    long_only=True,              # Phase 1: no shorting
)
```

**Rebalance Triggers:**
- Daily: Check for signal-driven opportunities (top/bottom decile movers)
- Weekly: Full portfolio rebalance on Friday close
- Event-driven: Material position-specific event (earnings beat/miss)
- Threshold: Any position drifts >50% from target weight

**Tax-Awareness (Phase 3):**
- Track holding period (short-term vs long-term gains)
- Prefer selling long-term lots when liquidating
- Harvest losses against gains during rebalance

### 4.6 Agent: RiskAgent

**Purpose:** Independent risk monitor that can veto any trade. Operates
as a final gate before execution.

**Real-Time Monitoring:**

```python
@dataclass
class RiskMetrics:
    # Portfolio level
    portfolio_var_95: float        # 1-day VaR at 95% confidence
    portfolio_var_99: float        # 1-day VaR at 99% confidence
    expected_shortfall_95: float   # CVaR / Expected Shortfall
    max_drawdown_ytd: float
    max_drawdown_rolling_90d: float
    current_drawdown_from_hwm: float

    # Factor exposures
    portfolio_beta: float          # vs SPY
    correlation_to_spy: float
    factor_loadings: dict[str, float]  # size, value, momentum, quality, vol

    # Concentration
    herfindahl_index: float        # position concentration (0=diverse, 1=concentrated)
    top5_weight: float
    top10_weight: float
    sector_weights: dict[str, float]

    # Liquidity
    portfolio_adv_coverage_days: float  # days to liquidate at 10% ADV
    illiquid_position_count: int        # positions with < $500k ADV

    # Stress
    spy_down_20_impact: float      # estimated portfolio loss if SPY -20%
    vol_spike_impact: float        # estimated loss if VIX doubles
```

**Veto Conditions (automatic block):**
```python
VETO_CONDITIONS = {
    "portfolio_var_99_pct":   0.03,   # 1-day VaR > 3% of NAV
    "current_drawdown":       -0.15,  # already down >15% from HWM
    "single_position":        0.12,   # any position would exceed 12% (incl. proposed)
    "sector_concentration":   0.35,   # any sector would exceed 35%
    "new_position_illiquid":  True,   # proposed new position < $100k ADV
    "daily_loss_limit":       -0.02,  # already lost 2% today
    "correlation_spike":      0.95,   # portfolio correlation > 95% (crowded)
}
```

**Stress Tests (run weekly + before any large rebalance):**
- 2008 Financial Crisis scenario (SPY -57%)
- 2020 COVID crash (SPY -34% in 4 weeks)
- 2022 Rate hike bear market (SPY -25%)
- 2000 Dot-com bust (SPY -49%)
- 1987 Black Monday (+/- single day shock)
- Custom: user-defined scenario

**VaR Methodology:**
- Historical simulation (252-day rolling window) — primary
- Parametric (Delta-normal) — secondary, for comparison
- Monte Carlo (1,000 paths) — weekly, for tail risk

### 4.7 Agent: TradingAgent

**Purpose:** Translate approved target weights into actual broker orders.
Handles order type selection, sizing, timing, and fill monitoring.

**Order Type Selection Logic:**
```
position_size_usd < $1,000:   → Market order (small enough to not move price)
$1,000 ≤ size < $10,000:      → Limit order (mid + 5bps tolerance)
size ≥ $10,000:               → VWAP algo over trading session
size ≥ $50,000:               → TWAP split over 2-hour window
urgent rebalance:              → Market order regardless of size
```

**Broker Adapter Interface:**
```python
class BrokerAdapter(ABC):
    async def submit_order(self, order: Order) -> OrderReceipt: ...
    async def cancel_order(self, order_id: str) -> bool: ...
    async def get_positions(self) -> list[Position]: ...
    async def get_account(self) -> AccountInfo: ...
    async def get_order_status(self, order_id: str) -> OrderStatus: ...
    async def get_fills(self, order_id: str) -> list[Fill]: ...
```

**Implementations:**
- `MockBroker` — deterministic in-memory (tests)
- `PaperAlpacaAdapter` — Alpaca paper trading (Phase 1)
- `LiveAlpacaAdapter` — Alpaca live (Phase 3, requires two-flag enable)
- `IBKRAdapter` — Interactive Brokers (Phase 3)

**Safety Gates (cannot be bypassed):**
1. `PAPER_TRADING_ONLY=true` env var locks out live adapters
2. Maximum single-order size: $2,000 (Phase 1), configurable
3. Daily order count limit: 50 orders/day
4. Kill switch: single `trigger()` call blocks all orders for process lifetime

### 4.8 Agent: ExplanationAgent

**Purpose:** Every trade must have a stored, human-readable explanation.
No trade is silent.

**Explanation Schema:**
```python
@dataclass
class TradeExplanation:
    trade_id: str
    ticker: str
    action: Literal["buy", "sell", "hold"]
    shares: int
    price: float
    timestamp: datetime

    # Core narrative
    why_now: str               # timing rationale
    bull_case: str             # upside thesis
    bear_case: str             # key risks acknowledged
    expected_upside_pct: float
    expected_downside_pct: float
    confidence: float          # 0.0–1.0

    # Supporting scores
    composite_score: float
    score_vs_universe_percentile: float
    dimension_breakdown: dict[str, float]

    # Evidence
    key_factors: list[str]     # top 3-5 reasons
    supporting_data_points: list[DataPoint]  # cited facts
    contrarian_view: str | None  # what bears would say

    # Historical context
    similar_historical_trades: list[str]  # trade_ids of comparable decisions
    historical_win_rate_of_pattern: float | None

    # Risk acknowledgment
    known_risks: list[str]
    risk_mitigants: list[str]
    stop_loss_rationale: str

    # Provenance
    model_used: str
    generated_at: datetime
```

**Storage:** Written to PostgreSQL + indexed in ChromaDB for semantic search.

**User-facing delivery:** Formatted summary pushed to Telegram on each trade.

### 4.9 Agent: LearningAgent

**Purpose:** Close the feedback loop. Track what worked, what didn't, and
improve the system's decision-making over time.

**Responsibilities:**

1. **Trade Attribution**
   - For each closed position: what drove the decision? (which dimension scores)
   - Did the thesis play out? (were the catalysts correct?)
   - Compare predicted return vs actual return

2. **Strategy Performance Tracking**
   - Track which scoring dimensions have highest predictive power
   - Identify which sectors/regimes favor which strategies
   - Detect when a strategy is underperforming its own historical distribution

3. **Dimension Weight Optimization**
   - Maintain a rolling Sharpe ratio per dimension
   - Propose weight adjustments to PortfolioManagerAgent
   - Human approval required before any weight change takes effect

4. **Market Regime Classification**
   - Classify current regime: bull/bear/choppy/high-vol/low-vol/risk-on/risk-off
   - Tag each trade with regime label
   - Track performance by regime

5. **Investment Journal**
   - Auto-generate weekly performance commentary
   - Surface lessons learned
   - Flag persistent underperformers for review

**Learning Data Model:**
```python
@dataclass
class ClosedTrade:
    trade_id: str
    ticker: str
    entry_date: date
    exit_date: date
    entry_price: float
    exit_price: float
    shares: int
    realized_pnl: float
    holding_days: int
    return_pct: float
    alpha_vs_spy: float         # return - SPY return over same period
    regime_at_entry: str
    composite_score_at_entry: float
    dimension_scores_at_entry: dict[str, float]
    thesis_summary: str
    exit_reason: str            # "target_reached", "stop_loss", "rebalance", "thesis_broken"
    thesis_accuracy: float | None  # 0.0–1.0 (graded by LearningAgent)
    lessons: list[str]
```

---

## 5. Data Architecture

### 5.1 Data Provider Abstraction

```python
class DataProvider(ABC):
    name: str
    supported_data_types: list[DataType]
    rate_limit_per_minute: int
    requires_api_key: bool

    async def fetch_ohlcv(
        self,
        ticker: str,
        start: date,
        end: date,
        interval: Interval = Interval.DAILY,
    ) -> pd.DataFrame: ...

    async def fetch_fundamentals(
        self, ticker: str
    ) -> FundamentalsData: ...

    async def fetch_news(
        self, ticker: str, days_back: int = 7
    ) -> list[NewsItem]: ...

    async def fetch_macro(
        self, series_ids: list[str]
    ) -> dict[str, pd.Series]: ...

    async def fetch_earnings(
        self, ticker: str
    ) -> list[EarningsReport]: ...

    async def fetch_analyst_estimates(
        self, ticker: str
    ) -> AnalystEstimates: ...

    async def health_check(self) -> bool: ...
```

### 5.2 Provider Implementations (Phase 1)

| Provider | Data Types | API Key Required | Cost |
|----------|-----------|-----------------|------|
| **AlpacaMarketData** | OHLCV (real-time + historical) | Yes (existing) | Free tier |
| **YFinanceProvider** | OHLCV, fundamentals, news | No | Free |
| **FinnhubProvider** | News, earnings, estimates, insider | Yes (free tier) | Free |
| **SECEdgarProvider** | 8-K, 10-K, 10-Q filings | No | Free |
| **FREDProvider** | Macro (500+ series) | Yes (free) | Free |
| **RSSNewsProvider** | News headlines | No | Free |

### 5.3 Future Providers (Phase 2+)

| Provider | Data Types | Cost |
|----------|-----------|------|
| Polygon.io | Real-time OHLCV, options flow | $79/mo |
| IEX Cloud | Institutional-grade fundamentals | $19/mo |
| Quandl/NASDAQ Data Link | Alternative data | Variable |
| Bloomberg Terminal | Everything | ~$24k/yr |

### 5.4 Universe Management

**Phase 1 Universe:** ~500 tickers (S&P 500 constituents + NASDAQ 100)
- Point-in-time constituents tracked (avoid survivorship bias)
- Weekly update: check for additions/deletions
- Liquidity filter: min $1M ADV, min $5/share

**Universe Expansion (Phase 2):**
- Russell 1000 (~1,000 names)
- Sector ETFs (XLK, XLF, XLE, etc.)

**Universe Expansion (Phase 3):**
- Russell 3000 (~3,000 names)
- Selected ADRs
- ETFs + Bonds

### 5.5 Caching Architecture

```
┌──────────────────────────────────────────────────────┐
│                    CACHE LAYERS                      │
│                                                      │
│  L1: In-process (dict)   TTL: 5 min  Scope: OHLCV  │
│  L2: Redis               TTL: 1h     Scope: scores  │
│  L3: DuckDB              TTL: 24h    Scope: features│
│  L4: CSV/Parquet files   TTL: 7d     Scope: history │
└──────────────────────────────────────────────────────┘
```

---

## 6. Knowledge Base

### 6.1 Overview

The knowledge base is the long-term memory of the system. It stores:
- Investment theses (versioned, searchable)
- Trade rationales and outcomes
- Market observations and lessons
- Company profiles and research
- Economic event summaries

### 6.2 Storage Components

**Relational (PostgreSQL):** Structured data, ACID guarantees
- Portfolio snapshots
- Trade history
- Performance metrics
- Agent audit log

**Analytical (DuckDB):** OLAP queries, fast aggregations
- Historical feature data
- Backtest results
- Performance attribution
- Time-series analytics

**Vector Store (ChromaDB):** Semantic search
- Investment thesis embeddings
- Trade explanation embeddings
- News article embeddings
- Lesson learned embeddings

**Document Store (Parquet files):** Large datasets
- Raw OHLCV history
- Feature matrices
- Model outputs

### 6.3 Knowledge Graph

A lightweight graph structure represents relationships between:
- Companies (competitors, suppliers, customers)
- Industries and sectors
- Themes (AI infrastructure, clean energy, etc.)
- Events (rate hike → impact on sectors)

Implementation: NetworkX in Phase 1, optional Neo4j in Phase 3.

### 6.4 RAG Pipeline

The LLM agents use RAG to ground their analysis in stored knowledge:

```
Query: "Should we buy NVDA?"
    ↓
1. Semantic search ChromaDB → retrieve top-10 relevant thesis chunks
2. Retrieve structured data from DuckDB (scores, metrics)
3. Fetch recent news from cache
4. Compose prompt with context window budget
5. Call Claude (or local Llama3)
6. Extract structured output (InvestmentThesis schema)
7. Store embedding of new thesis → ChromaDB
```

---

## 7. Decision Framework

### 7.1 Investment Scoring Workflow

```
Raw Data (prices, fundamentals, news, macro)
    ↓
FeaturePipeline (stateless, shift(1) enforced)
    ↓
DimensionScorers (one per dimension, 0–100 each)
    ↓
CompositeScorer (weighted sum + confidence multiplier)
    ↓
CompositeScore [0–100] per ticker
    ↓
Universe Ranking (percentile rank)
    ↓
PortfolioManagerAgent (optimizer input)
```

### 7.2 Valuation Scorer

Compares each ticker's valuation multiples to:
- Own 5-year historical range
- GICS sector median
- Universe median

```
valuation_score = 100 × (1 - percentile_rank_of_expensiveness)

Inputs:
- Forward P/E (weight: 0.30)
- EV/EBITDA (weight: 0.25)
- P/FCF (weight: 0.25)
- P/B (weight: 0.10)
- Div yield (weight: 0.10)
```

Higher score = cheaper relative to peers and history.

### 7.3 Growth Scorer

```
growth_score = weighted_avg_of:
- Revenue growth (YoY, 3-yr CAGR)        weight: 0.30
- EPS growth (YoY, 3-yr CAGR)            weight: 0.25
- EPS estimate revisions (30d)            weight: 0.20
- Revenue estimate revisions (30d)        weight: 0.15
- Guidance beat rate (last 8 quarters)    weight: 0.10
```

### 7.4 Momentum Scorer

```
momentum_score = weighted_avg_of:
- 12-1 month price momentum (Jegadeesh-Titman)   weight: 0.35
- 1-month price momentum                          weight: -0.10  (reversal)
- RSI (50-normalized)                             weight: 0.15
- Earnings momentum (surprise trend)             weight: 0.25
- Analyst revision momentum                      weight: 0.15
- 52-week high proximity                         weight: 0.20
```

### 7.5 Quality Scorer

```
quality_score = weighted_avg_of:
- Return on Equity (ROE)                  weight: 0.25
- Return on Invested Capital (ROIC)       weight: 0.25
- Gross margin stability                  weight: 0.15
- Debt/Equity ratio (inverted)            weight: 0.15
- Earnings quality (accruals ratio)       weight: 0.10
- FCF / Net Income ratio                  weight: 0.10
```

### 7.6 Regime-Aware Weighting

The composite weight vector shifts based on current macro regime:

```python
REGIME_WEIGHTS = {
    "risk_on_bull":     {"momentum": 0.20, "growth": 0.20, "quality": 0.10, ...},
    "risk_off_bear":    {"quality": 0.25, "valuation": 0.20, "momentum": 0.05, ...},
    "high_volatility":  {"quality": 0.30, "valuation": 0.20, "momentum": 0.05, ...},
    "low_volatility":   {"momentum": 0.20, "growth": 0.20, "sentiment": 0.15, ...},
    "stagflation":      {"value": 0.25, "quality": 0.25, "energy_tilt": 0.15, ...},
}
```

Regime is classified daily by `RegimeClassifier` using VIX, yield curve, SPY trend, PMI.

---

## 8. Portfolio Optimization

### 8.1 Black-Litterman Model

**Inputs:**
- Market cap weights (equilibrium prior)
- Composite scores → views (outperform/underperform by how much)
- Score confidence → view uncertainty (tau parameter)
- Historical covariance matrix (252-day shrinkage estimator)

**Process:**
```
1. Compute implied equilibrium returns (π = δΣw_market)
2. Express views matrix P and returns Q from composite scores
3. Express confidence Ω (diagonal, from score.confidence)
4. Compute posterior returns: E[R] = [(τΣ)^-1 + P'Ω^-1P]^-1 × [(τΣ)^-1π + P'Ω^-1Q]
5. Feed E[R] and Σ into mean-variance optimizer
6. Apply position constraints
7. Output: target weight vector
```

**Covariance Estimation:** Ledoit-Wolf shrinkage (reduces estimation error)

### 8.2 Risk Parity

Used as fallback or alongside BL as a blend:

```
w_i = (1/σ_i) / Σ(1/σ_j)   # simple inverse-vol
```

Then scale to target volatility (10% annualized portfolio vol).

### 8.3 Kelly Criterion

```
f* = (μ - r_f) / σ²          # continuous Kelly
f  = 0.25 × f*               # fractional Kelly (25%)
```

Used to cap position sizes: never exceed 2× full Kelly allocation.

---

## 9. Risk Management

### 9.1 Risk Limits Hierarchy

```
HARD LIMITS (never overrideable):
- Daily loss limit:            -2% of NAV
- Single position max:         15% of NAV
- Drawdown halt trigger:       -20% from HWM
- Kill switch on API errors:   5 consecutive errors

SOFT LIMITS (logged + alert, overrideable with human approval):
- Single position warning:     10% of NAV
- Sector concentration:        30% of NAV
- Portfolio VaR 99%:           2.5% of NAV (1-day)
- Cash minimum:                2% of NAV

PHASE 1 SPECIFIC:
- All trades require human approval (pre-live)
- Maximum order size: $2,000 per order
```

### 9.2 Circuit Breaker Events

| Event | Threshold | Action |
|-------|-----------|--------|
| Daily loss | > 2% NAV | Halt all new orders |
| Drawdown | > 20% from HWM | Halt + alert |
| Data staleness | > 2 hours | Halt + alert |
| API errors | ≥ 5 consecutive | Kill switch |
| VaR breach | > 3% 1-day | Halt new risk-adding trades |
| Correlation spike | > 0.95 | Reduce concentration |

### 9.3 Position Sizing Safety Net

Even after RiskAgent approves weights, TradingAgent applies:
- Per-order dollar cap
- Liquidity check: order ≤ 5% of 20-day ADV
- Market impact estimate before submission

---

## 10. Execution Layer

### 10.1 Order Lifecycle

```
PROPOSED → RISK_APPROVED → SUBMITTED → ACKNOWLEDGED → PARTIALLY_FILLED
                                                      → FILLED
                                                      → CANCELLED
                                                      → REJECTED
```

Every state transition is logged to the audit store with timestamp and actor.

### 10.2 Order Manager

- Deduplication (prevent double-submission on retry)
- Fill reconciliation (compare expected vs actual)
- Slippage tracking (log fill price vs mid at submission time)
- Commission tracking
- Position reconciliation (compare local state vs broker state every 30 min)

### 10.3 Slippage Model

For backtesting and pre-trade estimation:

```
slippage = base_spread + market_impact
base_spread = 0.5 × typical_bid_ask_spread
market_impact = k × σ × sqrt(order_size / ADV)

Where:
- k = 0.1 (empirical constant)
- σ = daily volatility
- ADV = 20-day average daily volume
```

---

## 11. Learning System

### 11.1 Performance Attribution

After each position is closed, attribute P&L to:
1. **Factor attribution:** What percentage of return came from market beta,
   sector, size, value, momentum factors?
2. **Thesis attribution:** Was the stated thesis reason correct?
3. **Timing attribution:** Was the entry/exit timing a contributor?
4. **Dimension attribution:** Which scores were predictive for this trade?

### 11.2 Dimension Weight Adaptation

```python
class DimensionWeightOptimizer:
    """
    Every 90 days, review dimension weight performance.
    Use rolling IC (Information Coefficient) to measure
    how well each dimension predicts next 30-day returns.
    
    Propose weight adjustments proportional to IC improvement.
    Lock changes behind human approval.
    """
    def compute_ic_per_dimension(
        self,
        closed_trades: list[ClosedTrade],
        window_days: int = 90
    ) -> dict[str, float]: ...  # dimension → IC (-1 to 1)
```

### 11.3 Regime Adaptation

Track performance by regime. If Quality scores are consistently predictive
in high-VIX regimes, increase its weight when VIX > 25.

---

## 12. Technology Stack

### 12.1 Runtime Environment

```
Language:     Python 3.11+
OS:           Ubuntu 22.04 (Jetson AGX Orin, ARM64)
Container:    Docker (docker-compose for development)
Deployment:   systemd services (Phase 1), Kubernetes-ready (Phase 3)
```

### 12.2 Core Libraries

**Agent Orchestration:**
- `langgraph >= 1.1` — agent state machine
- `langchain >= 1.2` — tools, LLM abstraction
- `anthropic` — Claude API (primary LLM)

**Data & Computation:**
- `pandas >= 2.0` — time-series, tabular
- `numpy >= 1.24` — numerical
- `scipy >= 1.10` — statistics, optimization
- `scikit-learn >= 1.3` — ML utilities
- `pyportfolioopt >= 1.5` — portfolio optimization
- `statsmodels >= 0.14` — econometrics

**Storage:**
- `postgresql` — operational data
- `duckdb >= 0.9` — analytical queries
- `chromadb >= 1.5` — vector store (already installed)
- `sqlalchemy >= 2.0` — ORM
- `alembic` — schema migrations
- `redis` — caching, pub/sub

**API & Web:**
- `fastapi >= 0.100` — REST API
- `uvicorn` — ASGI server
- `websockets` — real-time dashboard
- `pydantic >= 2.0` — data validation

**Broker:**
- `alpaca-py >= 0.15` — already installed

**Utilities:**
- `httpx` — async HTTP
- `tenacity` — retry logic
- `structlog` — structured logging
- `rich` — console output
- `python-dotenv` — env config

**Testing:**
- `pytest >= 7.4` + `pytest-asyncio` + `pytest-cov`
- `hypothesis` — property-based testing

### 12.3 Frontend (Dashboard)

```
Framework:    React 18 + Vite
UI Library:   shadcn/ui + Tailwind CSS
Charts:       Recharts (portfolio) + TradingView lightweight-charts (price)
State:        React Query (server state) + Zustand (UI state)
WebSockets:   Native browser WebSocket API
```

### 12.4 AI Models

| Task | Primary | Fallback |
|------|---------|---------|
| Investment thesis generation | Claude Sonnet 4 | Llama3 (local) |
| Trade explanation generation | Claude Sonnet 4 | Llama3 (local) |
| News sentiment analysis | Claude Haiku | Local FinBERT |
| Embeddings | voyage-large-2-instruct | OpenAI text-embedding-3 |
| Code generation | Claude Sonnet 4 | — |

Model is selected per task via `ModelRouter` based on:
- Task type
- Cost budget (configurable)
- Latency requirement
- Availability

---

## 13. Database Schema

### 13.1 PostgreSQL Tables

```sql
-- Universe management
CREATE TABLE universe_snapshots (
    id SERIAL PRIMARY KEY,
    snapshot_date DATE NOT NULL,
    tickers TEXT[] NOT NULL,
    universe_type TEXT NOT NULL,     -- 'sp500', 'nasdaq100', 'custom'
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Portfolio state
CREATE TABLE portfolio_snapshots (
    id SERIAL PRIMARY KEY,
    snapshot_time TIMESTAMPTZ NOT NULL,
    nav NUMERIC(15,4) NOT NULL,
    cash NUMERIC(15,4) NOT NULL,
    positions JSONB NOT NULL,        -- {ticker: {shares, market_value, weight}}
    metadata JSONB DEFAULT '{}'
);

-- Trade history (immutable)
CREATE TABLE trades (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    ticker TEXT NOT NULL,
    action TEXT NOT NULL,            -- 'buy', 'sell'
    shares INTEGER NOT NULL,
    submitted_price NUMERIC(12,4),
    fill_price NUMERIC(12,4),
    commission NUMERIC(8,4) DEFAULT 0,
    slippage NUMERIC(8,4),
    submitted_at TIMESTAMPTZ NOT NULL,
    filled_at TIMESTAMPTZ,
    status TEXT NOT NULL,
    broker_order_id TEXT,
    composite_score_at_trade NUMERIC(5,2),
    explanation_id UUID,
    approved_by TEXT DEFAULT 'human',  -- 'human' or 'autonomous'
    risk_check_passed BOOLEAN NOT NULL,
    metadata JSONB DEFAULT '{}'
);

-- Investment theses (versioned)
CREATE TABLE investment_theses (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    ticker TEXT NOT NULL,
    version INTEGER NOT NULL,
    as_of TIMESTAMPTZ NOT NULL,
    summary TEXT NOT NULL,
    bull_case TEXT NOT NULL,
    bear_case TEXT NOT NULL,
    recommendation TEXT NOT NULL,
    confidence NUMERIC(4,3) NOT NULL,
    composite_score NUMERIC(5,2),
    dimension_scores JSONB NOT NULL,
    target_price_12m NUMERIC(10,2),
    expected_return_12m NUMERIC(6,4),
    key_risks TEXT[] NOT NULL,
    catalysts TEXT[] NOT NULL,
    model_used TEXT NOT NULL,
    prompt_hash TEXT NOT NULL,
    embedding_id TEXT,               -- ChromaDB document ID
    UNIQUE (ticker, version)
);

-- Trade explanations (immutable)
CREATE TABLE trade_explanations (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    trade_id UUID REFERENCES trades(id),
    ticker TEXT NOT NULL,
    why_now TEXT NOT NULL,
    bull_case TEXT NOT NULL,
    bear_case TEXT NOT NULL,
    expected_upside_pct NUMERIC(6,4),
    expected_downside_pct NUMERIC(6,4),
    confidence NUMERIC(4,3) NOT NULL,
    composite_score NUMERIC(5,2),
    key_factors TEXT[] NOT NULL,
    known_risks TEXT[] NOT NULL,
    similar_historical_trade_ids UUID[],
    model_used TEXT NOT NULL,
    generated_at TIMESTAMPTZ NOT NULL,
    embedding_id TEXT
);

-- Risk snapshots
CREATE TABLE risk_snapshots (
    id SERIAL PRIMARY KEY,
    snapshot_time TIMESTAMPTZ NOT NULL,
    portfolio_var_95 NUMERIC(8,6),
    portfolio_var_99 NUMERIC(8,6),
    expected_shortfall_95 NUMERIC(8,6),
    max_drawdown_ytd NUMERIC(8,6),
    current_drawdown NUMERIC(8,6),
    portfolio_beta NUMERIC(6,4),
    herfindahl_index NUMERIC(6,4),
    top5_weight NUMERIC(6,4),
    sector_weights JSONB,
    stress_test_results JSONB,
    metadata JSONB DEFAULT '{}'
);

-- Composite scores
CREATE TABLE composite_scores (
    id SERIAL PRIMARY KEY,
    scored_at TIMESTAMPTZ NOT NULL,
    ticker TEXT NOT NULL,
    composite NUMERIC(5,2) NOT NULL,
    percentile_rank NUMERIC(5,2) NOT NULL,
    confidence NUMERIC(4,3) NOT NULL,
    dimension_scores JSONB NOT NULL,
    score_delta_7d NUMERIC(6,3),
    score_delta_30d NUMERIC(6,3),
    UNIQUE (ticker, scored_at::DATE)
);

-- Audit log (append-only)
CREATE TABLE audit_log (
    id BIGSERIAL PRIMARY KEY,
    event_time TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    event_type TEXT NOT NULL,
    agent_name TEXT NOT NULL,
    entity_id TEXT,
    entity_type TEXT,
    action TEXT NOT NULL,
    details JSONB NOT NULL,
    git_sha TEXT NOT NULL            -- reproducibility
);

-- Performance metrics
CREATE TABLE daily_performance (
    id SERIAL PRIMARY KEY,
    date DATE UNIQUE NOT NULL,
    nav NUMERIC(15,4) NOT NULL,
    daily_return NUMERIC(8,6) NOT NULL,
    spy_return NUMERIC(8,6),
    alpha NUMERIC(8,6),
    sharpe_30d NUMERIC(6,4),
    sortino_30d NUMERIC(6,4),
    max_drawdown_30d NUMERIC(8,6),
    regime TEXT,
    metadata JSONB DEFAULT '{}'
);
```

### 13.2 DuckDB Tables

For analytical queries:
```sql
-- Feature matrix (large, columnar)
CREATE TABLE features (
    date DATE,
    ticker TEXT,
    -- Returns
    ret_1d DOUBLE, ret_5d DOUBLE, ret_21d DOUBLE, ret_63d DOUBLE, ret_252d DOUBLE,
    -- Momentum
    momentum_12_1 DOUBLE, rsi_14 DOUBLE, mom_zscore DOUBLE,
    -- Volatility
    vol_21d DOUBLE, vol_63d DOUBLE, atr_14 DOUBLE,
    -- Moving averages
    sma_20 DOUBLE, sma_50 DOUBLE, sma_200 DOUBLE,
    price_vs_sma50 DOUBLE, price_vs_sma200 DOUBLE,
    -- Volume
    adv_20 DOUBLE, volume_ratio DOUBLE,
    -- Regime
    market_regime TEXT, vix_regime TEXT,
    PRIMARY KEY (date, ticker)
);

-- Backtest results
CREATE TABLE backtest_results (
    id TEXT PRIMARY KEY,
    run_at TIMESTAMPTZ,
    strategy TEXT,
    start_date DATE, end_date DATE,
    cagr DOUBLE, sharpe DOUBLE, sortino DOUBLE,
    max_drawdown DOUBLE, calmar DOUBLE,
    win_rate DOUBLE, turnover DOUBLE,
    params STRUCT(k VARCHAR, v DOUBLE)[],
    equity_curve DOUBLE[]
);
```

---

## 14. API Design

### 14.1 REST Endpoints

```
GET  /api/v1/portfolio              # current portfolio state
GET  /api/v1/portfolio/history      # NAV history
GET  /api/v1/portfolio/risk         # current risk metrics

GET  /api/v1/trades                 # trade history (paginated)
GET  /api/v1/trades/{id}            # single trade + explanation
POST /api/v1/trades/{id}/approve    # approve pending trade (Phase 1)
POST /api/v1/trades/{id}/reject     # reject pending trade

GET  /api/v1/universe               # current universe
GET  /api/v1/scores                 # current composite scores for all tickers
GET  /api/v1/scores/{ticker}        # score detail for one ticker
GET  /api/v1/scores/{ticker}/history

GET  /api/v1/theses                 # all active theses (paginated)
GET  /api/v1/theses/{ticker}        # latest thesis for ticker
GET  /api/v1/theses/{ticker}/history

GET  /api/v1/performance            # performance metrics
GET  /api/v1/performance/attribution # P&L attribution

GET  /api/v1/research/search        # semantic search knowledge base
GET  /api/v1/news                   # recent market news
GET  /api/v1/watchlist              # watchlist with scores

POST /api/v1/system/run-cycle       # manually trigger daily cycle
POST /api/v1/system/backtest        # run backtest with params
GET  /api/v1/system/status          # agent health status
POST /api/v1/system/halt            # emergency halt
```

### 14.2 WebSocket Channels

```
ws://host/ws/portfolio      # real-time portfolio updates
ws://host/ws/trades         # trade execution stream
ws://host/ws/scores         # score update stream
ws://host/ws/alerts         # risk alerts + system events
```

### 14.3 MCP Integration

APEX exposes MCP-compatible tools for OpenClaw integration:
```
apex_get_portfolio()
apex_get_scores(ticker)
apex_search_theses(query)
apex_approve_trade(trade_id)
apex_run_backtest(strategy, start, end)
apex_get_performance()
```

---

## 15. Dashboard

### 15.1 Pages

**Home / Overview**
- Current NAV + daily P&L + YTD return
- Sharpe ratio (rolling 30d + YTD)
- Current drawdown gauge
- Top 5 gainers / losers today
- Active alerts

**Portfolio**
- Holdings table: ticker, shares, market value, weight, P&L (unrealized)
- Sector allocation pie chart
- Factor exposure bar chart
- Geographic exposure (for ETF phase)
- Drift from target weights

**Performance**
- NAV chart vs SPY benchmark
- Rolling Sharpe / Sortino
- Drawdown chart
- Monthly returns heatmap (calendar view)
- Attribution chart (factor, sector, selection)

**Research**
- Universe table with composite scores + dimension breakdown
- Sortable / filterable
- Click → thesis detail page
- Score history chart per ticker
- Recommendation distribution (buy/hold/sell)

**Trade History**
- Paginated table: date, ticker, action, shares, price, P&L
- Click → explanation detail (AI rationale, score breakdown, risks)
- Trade approval queue (Phase 1 pending trades)

**Risk**
- VaR dial gauges (95% and 99%)
- Current drawdown
- Sector/position concentration chart
- Stress test results table
- Correlation matrix heatmap

**Backtest**
- Form to configure and run backtests
- Results: equity curve, metrics table, drawdown chart
- Walk-forward analysis results
- Monte Carlo fan chart

**Watchlist**
- User-curated list + composite scores
- Quick-add any ticker
- Alerts when a watchlist score crosses a threshold

### 15.2 Real-Time Updates

The dashboard connects via WebSocket and receives pushed updates:
- Portfolio NAV updates (every 15 minutes during market hours)
- New trade executions → appear in pending approval queue
- Risk alerts → toast notification
- Agent cycle completion → refresh metrics

---

## 16. Security & Compliance

### 16.1 API Keys

All API keys stored in `.env` file (never in code or git):
```
ALPACA_API_KEY=...
ALPACA_SECRET_KEY=...
ALPACA_BASE_URL=https://paper-api.alpaca.markets
ANTHROPIC_API_KEY=...
FINNHUB_API_KEY=...
FRED_API_KEY=...
VOYAGE_API_KEY=...
DATABASE_URL=postgresql://...
REDIS_URL=redis://localhost:6379
PAPER_TRADING_ONLY=true       # hard gate: set false ONLY for live trading
LIVE_TRADING_ENABLED=false    # must be BOTH false for paper
```

### 16.2 Audit Requirements

- Every trade: full audit trail (inputs → decision → execution → outcome)
- Audit log is append-only, never modified
- Git SHA embedded in every audit record (reproducibility)
- 7-year retention for regulatory compliance planning

### 16.3 Live Trading Gates

Live trading requires ALL of:
1. `PAPER_TRADING_ONLY=false` in environment
2. `LIVE_TRADING_ENABLED=true` in environment
3. Human approval in dashboard (Phase 1 and 2)
4. No active circuit breaker
5. System health check passing

Any single failure blocks live execution.

---

## 17. Engineering Standards

### 17.1 Code Style

```
Type annotations:  Required on all public functions
Docstrings:        Required on all public classes and methods
Max function len:  50 lines (refactor if longer)
Max file len:      400 lines
Naming:            snake_case (Python), PascalCase (classes)
Imports:           Sorted (isort), no wildcard imports
Formatting:        black + ruff
```

### 17.2 Testing Strategy

```
Unit tests:         Every public function, pure logic
Integration tests:  Each agent with mock dependencies
End-to-end tests:   Full cycle with MockBroker
Property tests:     Hypothesis for numerical invariants
Coverage target:    ≥ 85% overall, ≥ 95% for risk layer
```

### 17.3 Logging

```python
# Structured logging (structlog)
log.info("trade.submitted",
    trade_id=trade_id,
    ticker=ticker,
    shares=shares,
    agent="trading_agent",
    git_sha=GIT_SHA,
)
```

Every log line includes: timestamp, level, agent name, event type, context.

### 17.4 Error Handling

```
External API errors:  Retry with exponential backoff (tenacity)
Data quality errors:  Log + flag + use cached data; never silent skip
Risk violations:      Hard stop; no retry; human notification
Unexpected exceptions: Catch at agent boundary; trigger circuit breaker
```

### 17.5 CI/CD (Phase 2)

```yaml
# .github/workflows/ci.yml
on: [push, pull_request]
jobs:
  test:
    - pytest with coverage
    - ruff lint
    - mypy type check
  backtest:
    - Run backtest smoke test (1 year, fast)
    - Assert Sharpe > 0
```

---

## 18. Phased Roadmap

### Phase 1: Foundation (Target: 3 weeks from start)

**Goal:** Paper trading running with human approval, dashboard live,
research agents producing theses.

| Component | Milestone |
|-----------|-----------|
| Project scaffold | All dirs, configs, pyproject.toml |
| Core types + event bus | BaseAgent, BaseEvent, AgentState |
| Data layer | 4 providers, caching, MarketDataAgent |
| Scoring framework | All 8 dimensions, CompositeScore output |
| Research agent | AI thesis generation for top-50 by mkt cap |
| Portfolio manager | Black-Litterman optimizer, constraint handling |
| Risk agent | VaR, drawdown, concentration checks, veto logic |
| Trading agent | Paper Alpaca, human approval mode, audit log |
| Explanation agent | Per-trade AI explanation, PostgreSQL storage |
| Knowledge base | ChromaDB + DuckDB + PostgreSQL schema |
| FastAPI backend | All REST endpoints + WebSocket |
| Dashboard | All 7 pages, live data |
| Backtesting | Full backtest harness + stress tests |
| Tests | ≥ 85% coverage |

**Success Criteria:**
- System runs daily cycle autonomously (with human approval gate)
- All trades have stored AI explanations
- Dashboard shows live portfolio, scores, theses
- Backtest confirms strategies > SPY on 5-year history

### Phase 2: Autonomy (Target: 6 weeks after Phase 1)

| Component | Addition |
|-----------|---------|
| Autonomous mode | Remove human approval gate (configurable) |
| Learning agent | Full P&L attribution, dimension IC tracking |
| Weight adaptation | Regime-aware weights, quarterly IC review |
| Enhanced universe | Russell 1000 + sector ETFs |
| TWAP/VWAP orders | Large-order smart routing |
| Monte Carlo | 10,000-path simulation for stress testing |
| Performance reporting | Weekly Telegram digest to Apoorav |
| News NLP | Finer-grained sentiment from Finnhub + EDGAR |

### Phase 3: Production (Target: 3 months after Phase 2)

| Component | Addition |
|-----------|---------|
| Live trading | IBKR or Alpaca live with $10k initial capital |
| Tax awareness | Lot-level tracking, harvest optimization |
| Options overlay | Protective puts, covered calls on large positions |
| Multi-strategy | Dynamic strategy allocation by regime |
| ML signal layer | LightGBM meta-model over scoring dimensions |
| Alternative data | Satellite, credit card, web traffic signals |
| Full CI/CD | GitHub Actions, automated deployment |
| Kubernetes | Horizontal scaling, pod-per-agent |

---

## 19. Migration from v1

The existing `trading-system/` (v1) has:
- ✅ Solid backtest engine (reuse metrics, runner patterns)
- ✅ Working Alpaca paper trading connection
- ✅ 3 proven strategies (migrate as ScoringAgent inputs)
- ✅ Risk limits framework (extend, not replace)
- ✅ Feature pipeline (promote to APEX feature layer)
- ✅ Unit test suite (port relevant tests)

**Migration plan:**
- v1 continues running unchanged until APEX Phase 1 is stable
- APEX is built in `apex-trader/` (separate from `trading-system/`)
- Run both in parallel during Phase 1
- Retire v1 when APEX Phase 1 passes parity backtest

**What APEX adds over v1:**
- Agentic architecture (autonomous, event-driven)
- AI-generated investment theses (not in v1)
- Composite scoring with 8 dimensions (v1 has 3 strategies)
- Black-Litterman optimization (v1 has inverse-vol only)
- Full VaR / Expected Shortfall (v1 has basic limits only)
- Knowledge base (ChromaDB + PostgreSQL)
- Explanation layer (v1 has no explanations)
- Learning agent (v1 has no feedback loop)
- Dashboard (v1 has no UI)
- MCP integration

---

## 20. Risks & Mitigations

| Risk | Probability | Impact | Mitigation |
|------|------------|--------|-----------|
| LLM hallucinations in theses | Medium | High | Ground in structured data; validate outputs with Pydantic; human review before acting |
| Overfitting in scoring weights | High | High | Walk-forward validation; hold-out test period; conservative initial weights |
| Data vendor outages | Medium | Medium | Multi-provider fallback; stale data detection; circuit breaker |
| Look-ahead bias in new signals | Medium | High | Structural shift(1) enforcement; dedicated unit tests per feature |
| Black-Litterman instability | Low | Medium | Fallback to Risk Parity; sanity-check weights before submission |
| Alpaca API changes | Low | Low | Adapter pattern isolates broker dependency |
| Disk space (Orin has limited eMMC) | Medium | Low | Parquet compression; rotate old logs; external drive for history |
| ARM64 compatibility | Low | Low | All dependencies confirmed arm64-compatible (tested in v1) |
| Model cost overrun | Low | Low | Cost tracking per API call; daily budget cap; local Llama3 fallback |
| Runaway autonomous trading | Low | High | Hard dollar limits; daily circuit breakers; always-on kill switch |

---

## Appendix A: Directory Structure

```
apex-trader/
├── ARCHITECTURE.md             ← this document
├── README.md
├── pyproject.toml
├── docker-compose.yml
├── .env.example
├── Makefile                    # make dev, make test, make backtest
│
├── configs/
│   ├── system.yaml             # system-level config
│   ├── agents.yaml             # per-agent config
│   ├── universe.yaml           # universe definitions
│   └── scoring.yaml            # dimension weights + regime overrides
│
├── src/apex/
│   ├── core/
│   │   ├── agent.py            # BaseAgent + AgentState
│   │   ├── bus.py              # EventBus (in-process pub/sub)
│   │   ├── config.py           # SystemConfig + all sub-configs
│   │   ├── events.py           # all Event types
│   │   ├── types.py            # shared domain types
│   │   └── orchestrator.py     # LangGraph StateGraph
│   │
│   ├── agents/
│   │   ├── market_data/
│   │   │   ├── agent.py
│   │   │   └── normalizer.py
│   │   ├── research/
│   │   │   ├── agent.py
│   │   │   └── prompts.py
│   │   ├── scoring/
│   │   │   ├── agent.py
│   │   │   ├── dimensions/     # one file per dimension scorer
│   │   │   └── composite.py
│   │   ├── portfolio/
│   │   │   ├── agent.py
│   │   │   ├── optimizer.py    # Black-Litterman, Risk Parity, Kelly
│   │   │   └── constraints.py
│   │   ├── risk/
│   │   │   ├── agent.py
│   │   │   ├── var.py
│   │   │   ├── stress.py
│   │   │   └── circuit_breaker.py
│   │   ├── trading/
│   │   │   ├── agent.py
│   │   │   ├── order_manager.py
│   │   │   └── adapters/
│   │   │       ├── base.py
│   │   │       ├── mock.py
│   │   │       ├── alpaca_paper.py
│   │   │       └── alpaca_live.py
│   │   ├── explanation/
│   │   │   ├── agent.py
│   │   │   └── prompts.py
│   │   └── learning/
│   │       ├── agent.py
│   │       ├── attribution.py
│   │       └── regime.py
│   │
│   ├── data/
│   │   ├── providers/
│   │   │   ├── base.py
│   │   │   ├── alpaca.py
│   │   │   ├── yfinance.py
│   │   │   ├── finnhub.py
│   │   │   ├── edgar.py
│   │   │   └── fred.py
│   │   ├── router.py           # multi-provider with fallback
│   │   ├── cache.py            # tiered cache (Redis + DuckDB + files)
│   │   └── universe.py
│   │
│   ├── features/               # (migrated + extended from v1)
│   │   ├── returns.py
│   │   ├── volatility.py
│   │   ├── momentum.py
│   │   ├── fundamentals.py     # NEW: PE, PB, FCF yield features
│   │   ├── sentiment.py        # NEW: NLP sentiment features
│   │   ├── macro.py            # NEW: macro regime features
│   │   └── pipeline.py
│   │
│   ├── knowledge/
│   │   ├── store.py            # ChromaDB + PostgreSQL integration
│   │   ├── graph.py            # company relationship graph
│   │   └── search.py           # semantic search + RAG
│   │
│   ├── models/
│   │   ├── base.py             # LLMModel abstract interface
│   │   ├── claude.py           # Anthropic Claude
│   │   ├── openai.py           # OpenAI
│   │   ├── local.py            # Ollama / local Llama3
│   │   └── router.py           # ModelRouter with cost + latency aware selection
│   │
│   ├── backtest/               # (migrated + extended from v1)
│   │   ├── engine.py
│   │   ├── metrics.py
│   │   ├── monte_carlo.py      # NEW
│   │   ├── stress_tests.py     # NEW
│   │   └── walk_forward.py
│   │
│   ├── db/
│   │   ├── postgres.py         # connection pool, session management
│   │   ├── duckdb.py           # DuckDB connection + helpers
│   │   ├── models.py           # SQLAlchemy ORM models
│   │   └── migrations/         # Alembic migrations
│   │
│   ├── api/
│   │   ├── main.py             # FastAPI app factory
│   │   ├── routes/
│   │   │   ├── portfolio.py
│   │   │   ├── trades.py
│   │   │   ├── scores.py
│   │   │   ├── research.py
│   │   │   ├── performance.py
│   │   │   ├── risk.py
│   │   │   ├── backtest.py
│   │   │   └── system.py
│   │   └── websocket.py        # WebSocket manager
│   │
│   └── utils/
│       ├── logging.py          # structlog setup
│       ├── retry.py            # tenacity wrappers
│       ├── validation.py       # data quality checks
│       └── dates.py            # market calendar utilities
│
├── dashboard/                  # React + Vite
│   ├── src/
│   │   ├── pages/
│   │   │   ├── Overview.tsx
│   │   │   ├── Portfolio.tsx
│   │   │   ├── Performance.tsx
│   │   │   ├── Research.tsx
│   │   │   ├── Trades.tsx
│   │   │   ├── Risk.tsx
│   │   │   ├── Backtest.tsx
│   │   │   └── Watchlist.tsx
│   │   ├── components/
│   │   ├── hooks/
│   │   └── api/
│   └── package.json
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── e2e/
│
└── scripts/
    ├── run_apex.py             # main entry point
    ├── run_backtest.py
    ├── seed_universe.py
    └── migrate_from_v1.py
```

---

## Appendix B: Configuration Reference

```yaml
# configs/system.yaml
system:
  name: "APEX"
  version: "1.0.0"
  environment: "paper"          # paper | live
  log_level: "INFO"

portfolio:
  initial_capital: 10000.0
  currency: "USD"
  max_positions: 30
  min_positions: 10
  max_position_size: 0.10
  max_sector_exposure: 0.30
  rebalance_frequency: "weekly"  # daily | weekly | monthly

risk:
  daily_loss_limit: -0.02
  drawdown_halt_threshold: -0.20
  var_limit_99: 0.03
  max_position_size_hard: 0.15
  circuit_breaker_api_errors: 5

execution:
  paper_trading_only: true
  max_order_size_usd: 2000
  daily_order_limit: 50
  default_order_type: "limit"
  slippage_model: "sqrt_market_impact"

ai_models:
  primary: "anthropic/claude-sonnet-4-6"
  fallback: "ollama/llama3"
  embedding: "voyage-large-2-instruct"
  cost_limit_daily_usd: 5.0

data:
  primary_provider: "alpaca"
  fallback_providers: ["yfinance", "finnhub"]
  cache_dir: ".cache/apex"
  ohlcv_cache_ttl_hours: 24
  fundamentals_cache_ttl_days: 7

scoring:
  regime_aware: true
  default_weights:
    valuation: 0.15
    growth: 0.15
    quality: 0.15
    momentum: 0.15
    profitability: 0.10
    sentiment: 0.10
    macro_fit: 0.10
    technical: 0.05
    capital_efficiency: 0.05
```

---

*End of Architecture Document*

*Next step: Phase 1 implementation. Start with `make scaffold` to generate
the project structure, then implement agents in the order defined in Section 4.*
