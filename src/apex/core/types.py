"""
Core domain types shared across all APEX agents and modules.

All types are immutable dataclasses or Pydantic models.
Mutation produces new instances; nothing is modified in-place.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from typing import Any
from uuid import UUID, uuid4

import pandas as pd


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"
    VWAP = "vwap"
    TWAP = "twap"


class OrderStatus(str, Enum):
    PROPOSED = "proposed"
    PENDING_APPROVAL = "pending_approval"
    APPROVED = "approved"
    REJECTED = "rejected"
    SUBMITTED = "submitted"
    ACKNOWLEDGED = "acknowledged"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    EXPIRED = "expired"
    ERROR = "error"


class Recommendation(str, Enum):
    STRONG_BUY = "strong_buy"
    BUY = "buy"
    HOLD = "hold"
    SELL = "sell"
    STRONG_SELL = "strong_sell"


class MarketRegime(str, Enum):
    RISK_ON_BULL = "risk_on_bull"
    RISK_OFF_BEAR = "risk_off_bear"
    HIGH_VOLATILITY = "high_volatility"
    LOW_VOLATILITY = "low_volatility"
    STAGFLATION = "stagflation"
    RECOVERY = "recovery"
    UNKNOWN = "unknown"


class Interval(str, Enum):
    MINUTE_1 = "1Min"
    MINUTE_5 = "5Min"
    MINUTE_15 = "15Min"
    HOURLY = "1Hour"
    DAILY = "1Day"
    WEEKLY = "1Week"
    MONTHLY = "1Month"


class RiskDecision(str, Enum):
    APPROVED = "approved"
    VETOED = "vetoed"
    MODIFIED = "modified"  # approved with reduced size


# ---------------------------------------------------------------------------
# Market Data Types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Quote:
    ticker: str
    bid: float
    ask: float
    last: float
    volume: int
    timestamp: datetime

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2

    @property
    def spread_bps(self) -> float:
        if self.mid == 0:
            return 0.0
        return (self.ask - self.bid) / self.mid * 10_000


@dataclass(frozen=True)
class NewsItem:
    ticker: str | None          # None = market-wide news
    headline: str
    summary: str
    url: str
    source: str
    published_at: datetime
    sentiment_score: float      # -1.0 = very negative, +1.0 = very positive
    relevance_score: float      # 0.0 – 1.0


@dataclass(frozen=True)
class EarningsReport:
    ticker: str
    period_end: date
    eps_actual: float | None
    eps_estimate: float | None
    revenue_actual: float | None
    revenue_estimate: float | None
    surprise_pct: float | None
    reported_at: datetime


@dataclass(frozen=True)
class AnalystEstimates:
    ticker: str
    as_of: date
    target_price_mean: float | None
    target_price_high: float | None
    target_price_low: float | None
    buy_count: int
    hold_count: int
    sell_count: int
    eps_next_q: float | None
    eps_next_yr: float | None
    revenue_next_yr: float | None

    @property
    def consensus_recommendation(self) -> str:
        total = self.buy_count + self.hold_count + self.sell_count
        if total == 0:
            return "hold"
        buy_pct = self.buy_count / total
        sell_pct = self.sell_count / total
        if buy_pct > 0.60:
            return "strong_buy"
        if buy_pct > 0.40:
            return "buy"
        if sell_pct > 0.40:
            return "sell"
        return "hold"


@dataclass(frozen=True)
class InsiderTransaction:
    ticker: str
    insider_name: str
    title: str
    transaction_type: str       # "purchase" | "sale" | "grant"
    shares: int
    price: float | None
    transaction_date: date
    filing_date: date


@dataclass(frozen=True)
class FundamentalsData:
    ticker: str
    as_of: date

    # Valuation
    market_cap: float | None
    pe_ratio: float | None          # forward P/E
    pe_ratio_ttm: float | None      # trailing P/E
    pb_ratio: float | None
    ev_ebitda: float | None
    fcf_yield: float | None         # FCF / Market Cap
    dividend_yield: float | None
    price_to_sales: float | None

    # Profitability
    gross_margin: float | None
    operating_margin: float | None
    net_margin: float | None
    roe: float | None               # Return on Equity
    roic: float | None              # Return on Invested Capital
    roa: float | None

    # Growth
    revenue_growth_yoy: float | None
    eps_growth_yoy: float | None
    revenue_growth_3yr: float | None
    eps_growth_3yr: float | None

    # Balance sheet
    debt_to_equity: float | None
    current_ratio: float | None
    cash_per_share: float | None
    book_value_per_share: float | None

    # Cash flow
    free_cash_flow: float | None
    operating_cash_flow: float | None

    # Misc
    sector: str | None
    industry: str | None
    employee_count: int | None


@dataclass(frozen=True)
class MacroData:
    as_of: date
    vix: float | None               # CBOE VIX
    fed_funds_rate: float | None    # Fed Funds Rate
    us_10y_yield: float | None      # 10-Year Treasury yield
    us_2y_yield: float | None
    yield_curve_spread: float | None  # 10Y - 2Y
    cpi_yoy: float | None
    pce_yoy: float | None
    unemployment_rate: float | None
    pmi_manufacturing: float | None
    pmi_services: float | None
    sp500_pe: float | None          # S&P 500 aggregate P/E
    dxy: float | None               # Dollar Index
    gold_price: float | None
    wti_crude: float | None


# ---------------------------------------------------------------------------
# Scoring Types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DimensionScore:
    name: str
    score: float        # 0–100
    confidence: float   # 0.0–1.0
    components: dict[str, float] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class CompositeScore:
    ticker: str
    as_of: datetime
    composite: float                        # 0–100
    percentile_rank: float                  # 0–100 (vs current universe)
    confidence: float                       # 0.0–1.0
    dimension_scores: dict[str, DimensionScore] = field(default_factory=dict)
    score_delta_7d: float | None = None
    score_delta_30d: float | None = None
    regime: MarketRegime = MarketRegime.UNKNOWN
    data_quality_flags: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Persona Signal Types
# ---------------------------------------------------------------------------

class PersonaSignal(str, Enum):
    BULLISH  = "bullish"
    BEARISH  = "bearish"
    NEUTRAL  = "neutral"


@dataclass(frozen=True)
class PersonaView:
    """Signal from one investor persona for one ticker."""
    persona:    str           # e.g. "warren_buffett"
    signal:     PersonaSignal
    confidence: float         # 0.0–1.0
    reasoning:  str
    key_factors: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PersonaConsensus:
    """Aggregated persona views for one ticker."""
    ticker:   str
    as_of:    datetime
    views:    list[PersonaView] = field(default_factory=list)
    bull_count:   int = 0
    bear_count:   int = 0
    neutral_count: int = 0
    weighted_signal: float = 0.0   # +1 bull → -1 bear, confidence-weighted
    consensus:    PersonaSignal = PersonaSignal.NEUTRAL


# ---------------------------------------------------------------------------
# Portfolio Types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Position:
    ticker: str
    shares: int
    avg_entry_price: float
    current_price: float
    market_value: float
    unrealized_pnl: float
    unrealized_pnl_pct: float
    weight: float               # fraction of portfolio NAV
    sector: str | None = None


@dataclass(frozen=True)
class AccountInfo:
    nav: float                  # Net Asset Value
    cash: float
    buying_power: float
    positions: list[Position] = field(default_factory=list)
    as_of: datetime | None = None

    @property
    def invested(self) -> float:
        return sum(p.market_value for p in self.positions)

    @property
    def cash_weight(self) -> float:
        if self.nav == 0:
            return 1.0
        return self.cash / self.nav


@dataclass(frozen=True)
class TargetPortfolio:
    weights: dict[str, float]   # ticker → target weight (0.0–1.0), sums to ~1.0
    method: str                 # optimization method used
    expected_return: float | None = None
    expected_volatility: float | None = None
    expected_sharpe: float | None = None
    generated_at: datetime | None = None
    confidence: float = 1.0


# ---------------------------------------------------------------------------
# Order Types
# ---------------------------------------------------------------------------

@dataclass
class Order:
    ticker: str
    side: OrderSide
    shares: int
    order_type: OrderType = OrderType.LIMIT
    limit_price: float | None = None
    id: UUID = field(default_factory=uuid4)
    status: OrderStatus = OrderStatus.PROPOSED
    submitted_at: datetime | None = None
    filled_at: datetime | None = None
    fill_price: float | None = None
    broker_order_id: str | None = None
    explanation_id: UUID | None = None
    composite_score: float | None = None
    approved_by: str = "pending"        # "human" | "autonomous" | "pending"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_terminal(self) -> bool:
        return self.status in (
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.REJECTED,
            OrderStatus.EXPIRED,
            OrderStatus.ERROR,
        )

    @property
    def notional_value(self) -> float | None:
        price = self.limit_price or self.fill_price
        if price is None:
            return None
        return self.shares * price


@dataclass(frozen=True)
class Fill:
    order_id: UUID
    ticker: str
    side: OrderSide
    shares_filled: int
    fill_price: float
    commission: float
    slippage_bps: float
    filled_at: datetime


# ---------------------------------------------------------------------------
# Investment Thesis Types
# ---------------------------------------------------------------------------

@dataclass
class InvestmentThesis:
    ticker: str
    company_name: str
    sector: str | None
    as_of: datetime
    version: int

    summary: str
    bull_case: str
    bear_case: str
    moat_assessment: str
    management_quality: str
    industry_dynamics: str

    quality_score: float        # 0–10
    growth_score: float
    value_score: float
    momentum_score: float
    profitability_score: float
    capital_efficiency_score: float
    sentiment_score: float
    macro_sensitivity_score: float

    intrinsic_value_estimate: float | None
    current_price: float
    margin_of_safety: float | None

    recommendation: Recommendation
    confidence: float           # 0.0–1.0
    target_price_12m: float | None
    expected_return_12m: float | None

    supporting_data: dict[str, Any] = field(default_factory=dict)
    key_risks: list[str] = field(default_factory=list)
    catalysts: list[str] = field(default_factory=list)

    id: UUID = field(default_factory=uuid4)
    model_used: str = ""
    prompt_hash: str = ""
    sources: list[str] = field(default_factory=list)
    embedding_id: str | None = None


# ---------------------------------------------------------------------------
# Trade Explanation
# ---------------------------------------------------------------------------

@dataclass
class TradeExplanation:
    trade_id: UUID
    ticker: str
    action: str                 # "buy" | "sell"
    shares: int
    price: float
    timestamp: datetime

    why_now: str
    bull_case: str
    bear_case: str
    expected_upside_pct: float
    expected_downside_pct: float
    confidence: float

    composite_score: float
    score_vs_universe_percentile: float
    dimension_breakdown: dict[str, float] = field(default_factory=dict)

    key_factors: list[str] = field(default_factory=list)
    contrarian_view: str | None = None
    known_risks: list[str] = field(default_factory=list)
    risk_mitigants: list[str] = field(default_factory=list)

    similar_historical_trade_ids: list[UUID] = field(default_factory=list)
    historical_win_rate_of_pattern: float | None = None

    id: UUID = field(default_factory=uuid4)
    model_used: str = ""
    generated_at: datetime | None = None
    embedding_id: str | None = None


# ---------------------------------------------------------------------------
# Risk Types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RiskMetrics:
    as_of: datetime
    portfolio_var_95: float
    portfolio_var_99: float
    expected_shortfall_95: float
    max_drawdown_ytd: float
    max_drawdown_rolling_90d: float
    current_drawdown_from_hwm: float
    portfolio_beta: float
    correlation_to_spy: float
    herfindahl_index: float
    top5_weight: float
    top10_weight: float
    sector_weights: dict[str, float] = field(default_factory=dict)
    factor_loadings: dict[str, float] = field(default_factory=dict)
    portfolio_adv_coverage_days: float = 0.0
    illiquid_position_count: int = 0
    spy_down_20_impact: float | None = None
    vol_spike_impact: float | None = None


@dataclass(frozen=True)
class RiskCheckResult:
    decision: RiskDecision
    reasons: list[str] = field(default_factory=list)
    vetoed_tickers: list[str] = field(default_factory=list)
    modified_weights: dict[str, float] | None = None
    metrics: RiskMetrics | None = None


# ---------------------------------------------------------------------------
# Performance Types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PerformanceMetrics:
    period_start: date
    period_end: date
    cagr: float
    total_return: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown: float
    volatility: float
    beta: float
    alpha: float
    information_ratio: float
    win_rate: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    turnover: float
    benchmark: str = "SPY"
    n_trades: int = 0


# ---------------------------------------------------------------------------
# Market Data Snapshot (output of MarketDataAgent)
# ---------------------------------------------------------------------------

@dataclass
class MarketDataSnapshot:
    as_of: datetime
    universe: list[str]
    ohlcv: dict[str, pd.DataFrame]              # ticker → OHLCV DataFrame
    fundamentals: dict[str, FundamentalsData]
    macro: MacroData | None
    news: dict[str, list[NewsItem]]             # ticker → news
    analyst_estimates: dict[str, AnalystEstimates]
    insider_activity: dict[str, list[InsiderTransaction]]
    sentiment_scores: dict[str, float]          # ticker → -1.0 to 1.0
    data_quality: dict[str, float]              # ticker → 0.0 to 1.0
    market_news: list[NewsItem] = field(default_factory=list)  # market-wide headlines
    stale_tickers: list[str] = field(default_factory=list)
