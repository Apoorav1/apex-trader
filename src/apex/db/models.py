"""
SQLAlchemy 2.0 ORM models for the APEX PostgreSQL database.

Every model uses:
- Mapped / mapped_column syntax (SA 2.0 style)
- UUID primary keys where appropriate
- Numeric(15,4) for all monetary amounts
- JSONB for flexible structured data
- created_at / updated_at where relevant

Design rules:
- Trades and TradeExplanations are IMMUTABLE — no update columns
- AuditLog is append-only — no PK UUID by design (BigInteger serial for fast inserts)
- InvestmentThesis is versioned — (ticker, version) must be unique
- CompositeScoreRecord is (ticker, date) unique
"""
from __future__ import annotations

import uuid
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    DateTime,
    ForeignKey,
    Integer,
    JSON,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


# ---------------------------------------------------------------------------
# Cross-database type aliases
# JSON works on both PostgreSQL and SQLite.
# UUIDs are stored as String(36) for SQLite compatibility.
# ---------------------------------------------------------------------------

JSONB = JSON  # alias: JSONB on PG, JSON on SQLite


def _uuid_col(**kwargs):
    """UUID column that works on both PostgreSQL and SQLite."""
    return mapped_column(String(36), **kwargs)


# ---------------------------------------------------------------------------
# Declarative base
# ---------------------------------------------------------------------------

class Base(DeclarativeBase):
    """Shared declarative base for all APEX ORM models."""

    type_annotation_map = {
        dict[str, Any]: JSON,
        list: JSON,
    }


# ---------------------------------------------------------------------------
# Helper: server-side UTC timestamp default
# ---------------------------------------------------------------------------

def _utcnow() -> datetime:
    """Python-side UTC default; SQLAlchemy also sends server_default=func.now()."""
    return datetime.utcnow()


# ---------------------------------------------------------------------------
# Model: UniverseSnapshot
# ---------------------------------------------------------------------------

class UniverseSnapshot(Base):
    """
    Point-in-time capture of the investable universe.

    Written once per day (or on manual refresh). Tracks which tickers
    were eligible at each snapshot date to avoid survivorship bias.
    """

    __tablename__ = "universe_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    snapshot_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    tickers: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    universe_type: Mapped[str] = mapped_column(
        String(64), nullable=False, comment="sp500 | nasdaq100 | russell1000 | custom"
    )
    ticker_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, default=list
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), default=_utcnow
    )


# ---------------------------------------------------------------------------
# Model: PortfolioSnapshot
# ---------------------------------------------------------------------------

class PortfolioSnapshot(Base):
    """
    Point-in-time capture of the portfolio's state.

    ``positions`` is a JSONB blob keyed by ticker:
    {"AAPL": {"shares": 10, "market_value": 1750.00, "weight": 0.05, ...}}
    """

    __tablename__ = "portfolio_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    snapshot_time: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
    nav: Mapped[Decimal] = mapped_column(Numeric(15, 4), nullable=False)
    cash: Mapped[Decimal] = mapped_column(Numeric(15, 4), nullable=False)
    buying_power: Mapped[Decimal] = mapped_column(Numeric(15, 4), nullable=False, default=0)
    positions: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=list)
    position_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, default=list
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), default=_utcnow
    )


# ---------------------------------------------------------------------------
# Model: TradeExplanation  (referenced by Trade; defined first for FK)
# ---------------------------------------------------------------------------

class TradeExplanation(Base):
    """
    AI-generated, human-readable explanation for every trade.

    IMMUTABLE after insert — every column is set at creation time.
    The ``trade_id`` FK links back to the corresponding Trade row
    (nullable during the brief window between trade submission and
    explanation generation).
    """

    __tablename__ = "trade_explanations"

    id: Mapped[uuid.UUID] = mapped_column(
        String(36), primary_key=True, default=uuid.uuid4
    )
    # FK resolved after Trade is created; nullable until the explanation
    # generation cycle attaches it.
    trade_id: Mapped[uuid.UUID | None] = mapped_column(
        String(36),
        ForeignKey("trades.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    ticker: Mapped[str] = mapped_column(String(16), nullable=False, index=True)

    # Narrative (AI-generated)
    why_now: Mapped[str] = mapped_column(Text, nullable=False)
    bull_case: Mapped[str] = mapped_column(Text, nullable=False)
    bear_case: Mapped[str] = mapped_column(Text, nullable=False)

    expected_upside_pct: Mapped[Decimal | None] = mapped_column(Numeric(8, 4), nullable=True)
    expected_downside_pct: Mapped[Decimal | None] = mapped_column(Numeric(8, 4), nullable=True)
    confidence: Mapped[Decimal] = mapped_column(Numeric(5, 4), nullable=False)

    # Scoring context at time of trade
    composite_score: Mapped[Decimal | None] = mapped_column(Numeric(6, 2), nullable=True)
    score_vs_universe_percentile: Mapped[Decimal | None] = mapped_column(
        Numeric(6, 2), nullable=True
    )
    dimension_breakdown: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=list
    )

    # Evidence
    key_factors: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    contrarian_view: Mapped[str | None] = mapped_column(Text, nullable=True)
    known_risks: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    risk_mitigants: Mapped[list[str]] = mapped_column(
        JSON, nullable=False, default=list
    )

    # Historical context
    similar_historical_trade_ids: Mapped[list] = mapped_column(
        JSON, nullable=False, default=list
    )
    historical_win_rate_of_pattern: Mapped[Decimal | None] = mapped_column(
        Numeric(5, 4), nullable=True
    )

    # Provenance
    model_used: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    generated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), default=_utcnow
    )
    embedding_id: Mapped[str | None] = mapped_column(String(256), nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), default=_utcnow
    )

    # Relationship (back-populated from Trade)
    trade: Mapped[Trade | None] = relationship(
        "Trade", back_populates="explanation", foreign_keys=[trade_id]
    )


# ---------------------------------------------------------------------------
# Model: Trade
# ---------------------------------------------------------------------------

class Trade(Base):
    """
    Immutable record of every submitted (or attempted) trade.

    State transitions are logged in AuditLog; the Trade row itself is
    only written once, when the order is submitted. ``fill_price`` and
    ``filled_at`` are populated when the fill confirmation arrives, but
    we treat this as a one-time update (not a mutable table).
    """

    __tablename__ = "trades"

    id: Mapped[uuid.UUID] = mapped_column(
        String(36), primary_key=True, default=uuid.uuid4
    )
    ticker: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    action: Mapped[str] = mapped_column(
        String(16), nullable=False, comment="buy | sell"
    )
    side: Mapped[str] = mapped_column(
        String(16), nullable=False, comment="buy | sell (Alpaca terminology)"
    )
    order_type: Mapped[str] = mapped_column(
        String(16), nullable=False, default="limit", comment="market | limit | vwap | twap"
    )
    shares: Mapped[int] = mapped_column(Integer, nullable=False)

    # Prices
    limit_price: Mapped[Decimal | None] = mapped_column(Numeric(15, 4), nullable=True)
    submitted_price: Mapped[Decimal | None] = mapped_column(Numeric(15, 4), nullable=True)
    fill_price: Mapped[Decimal | None] = mapped_column(Numeric(15, 4), nullable=True)
    commission: Mapped[Decimal] = mapped_column(Numeric(10, 4), nullable=False, default=0)
    slippage_bps: Mapped[Decimal | None] = mapped_column(Numeric(8, 4), nullable=True)

    # Timing
    submitted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
    filled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    # Status & approval
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="proposed", index=True
    )
    approved_by: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending",
        comment="human | autonomous | pending"
    )
    risk_check_passed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    # Broker
    broker_order_id: Mapped[str | None] = mapped_column(String(128), nullable=True)

    # Bug 4 fix: capture rejection/error reason so failures are auditable
    rejection_reason: Mapped[str | None] = mapped_column(String(512), nullable=True)

    # Score context
    composite_score_at_trade: Mapped[Decimal | None] = mapped_column(
        Numeric(6, 2), nullable=True
    )

    # FK to explanation (set after explanation is generated)
    explanation_id: Mapped[uuid.UUID | None] = mapped_column(
        String(36),
        ForeignKey("trade_explanations.id", ondelete="SET NULL"),
        nullable=True,
    )

    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, default=list
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), default=_utcnow
    )

    # Relationship
    explanation: Mapped[TradeExplanation | None] = relationship(
        "TradeExplanation",
        back_populates="trade",
        foreign_keys=[TradeExplanation.trade_id],
        primaryjoin="Trade.id == TradeExplanation.trade_id",
    )


# ---------------------------------------------------------------------------
# Model: InvestmentThesis
# ---------------------------------------------------------------------------

class InvestmentThesis(Base):
    """
    AI-generated investment thesis for a ticker, versioned over time.

    A new row is inserted whenever the thesis is regenerated; the
    (ticker, version) pair is unique. Version 1 is the initial thesis;
    subsequent refreshes increment the version counter.
    """

    __tablename__ = "investment_theses"
    __table_args__ = (UniqueConstraint("ticker", "version", name="uq_thesis_ticker_version"),)

    id: Mapped[uuid.UUID] = mapped_column(
        String(36), primary_key=True, default=uuid.uuid4
    )
    ticker: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    as_of: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)

    # Company context
    company_name: Mapped[str] = mapped_column(String(256), nullable=False, default="")
    sector: Mapped[str | None] = mapped_column(String(128), nullable=True)

    # AI narrative
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    bull_case: Mapped[str] = mapped_column(Text, nullable=False)
    bear_case: Mapped[str] = mapped_column(Text, nullable=False)
    moat_assessment: Mapped[str] = mapped_column(Text, nullable=False, default="")
    management_quality: Mapped[str] = mapped_column(Text, nullable=False, default="")
    industry_dynamics: Mapped[str] = mapped_column(Text, nullable=False, default="")

    # Quantitative dimension scores (0–10)
    quality_score: Mapped[Decimal] = mapped_column(Numeric(5, 2), nullable=False, default=0)
    growth_score: Mapped[Decimal] = mapped_column(Numeric(5, 2), nullable=False, default=0)
    value_score: Mapped[Decimal] = mapped_column(Numeric(5, 2), nullable=False, default=0)
    momentum_score: Mapped[Decimal] = mapped_column(Numeric(5, 2), nullable=False, default=0)
    profitability_score: Mapped[Decimal] = mapped_column(Numeric(5, 2), nullable=False, default=0)
    capital_efficiency_score: Mapped[Decimal] = mapped_column(
        Numeric(5, 2), nullable=False, default=0
    )
    sentiment_score: Mapped[Decimal] = mapped_column(Numeric(5, 2), nullable=False, default=0)
    macro_sensitivity_score: Mapped[Decimal] = mapped_column(
        Numeric(5, 2), nullable=False, default=0
    )

    # Valuation
    intrinsic_value_estimate: Mapped[Decimal | None] = mapped_column(
        Numeric(15, 4), nullable=True
    )
    current_price: Mapped[Decimal] = mapped_column(Numeric(15, 4), nullable=False, default=0)
    margin_of_safety: Mapped[Decimal | None] = mapped_column(Numeric(8, 4), nullable=True)

    # Recommendation
    recommendation: Mapped[str] = mapped_column(
        String(32), nullable=False, comment="strong_buy | buy | hold | sell | strong_sell"
    )
    confidence: Mapped[Decimal] = mapped_column(Numeric(5, 4), nullable=False)
    target_price_12m: Mapped[Decimal | None] = mapped_column(Numeric(15, 4), nullable=True)
    expected_return_12m: Mapped[Decimal | None] = mapped_column(Numeric(8, 4), nullable=True)

    # Evidence
    key_risks: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    catalysts: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    supporting_data: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=list
    )

    # Provenance
    model_used: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    prompt_hash: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    sources: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    embedding_id: Mapped[str | None] = mapped_column(String(256), nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), default=_utcnow
    )


# ---------------------------------------------------------------------------
# Model: CompositeScoreRecord
# ---------------------------------------------------------------------------

class CompositeScoreRecord(Base):
    """
    Persisted composite score snapshot per ticker per day.

    (ticker, score_date) must be unique — only one score record per
    ticker per calendar day is retained (upsert on conflict).
    """

    __tablename__ = "composite_scores"
    __table_args__ = (
        UniqueConstraint("ticker", "score_date", name="uq_composite_score_ticker_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    score_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    scored_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    # Scores
    composite: Mapped[Decimal] = mapped_column(Numeric(6, 2), nullable=False)
    percentile_rank: Mapped[Decimal] = mapped_column(Numeric(6, 2), nullable=False)
    confidence: Mapped[Decimal] = mapped_column(Numeric(5, 4), nullable=False)
    dimension_scores: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=list
    )

    # Deltas
    score_delta_7d: Mapped[Decimal | None] = mapped_column(Numeric(7, 3), nullable=True)
    score_delta_30d: Mapped[Decimal | None] = mapped_column(Numeric(7, 3), nullable=True)

    # Regime at scoring time
    regime: Mapped[str | None] = mapped_column(String(64), nullable=True)

    # Quality
    data_quality_flags: Mapped[list[str]] = mapped_column(
        JSON, nullable=False, default=list
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), default=_utcnow
    )


# ---------------------------------------------------------------------------
# Model: RiskSnapshot
# ---------------------------------------------------------------------------

class RiskSnapshot(Base):
    """
    Point-in-time capture of portfolio risk metrics.

    Written by the RiskAgent after each risk calculation cycle.
    Stress test results and sector weights are stored as JSONB.
    """

    __tablename__ = "risk_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    snapshot_time: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )

    # VaR / CVaR
    portfolio_var_95: Mapped[Decimal | None] = mapped_column(Numeric(10, 6), nullable=True)
    portfolio_var_99: Mapped[Decimal | None] = mapped_column(Numeric(10, 6), nullable=True)
    expected_shortfall_95: Mapped[Decimal | None] = mapped_column(Numeric(10, 6), nullable=True)

    # Drawdown
    max_drawdown_ytd: Mapped[Decimal | None] = mapped_column(Numeric(10, 6), nullable=True)
    max_drawdown_rolling_90d: Mapped[Decimal | None] = mapped_column(
        Numeric(10, 6), nullable=True
    )
    current_drawdown: Mapped[Decimal | None] = mapped_column(Numeric(10, 6), nullable=True)

    # Factor exposures
    portfolio_beta: Mapped[Decimal | None] = mapped_column(Numeric(8, 4), nullable=True)
    correlation_to_spy: Mapped[Decimal | None] = mapped_column(Numeric(8, 4), nullable=True)
    factor_loadings: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=list
    )

    # Concentration
    herfindahl_index: Mapped[Decimal | None] = mapped_column(Numeric(8, 4), nullable=True)
    top5_weight: Mapped[Decimal | None] = mapped_column(Numeric(6, 4), nullable=True)
    top10_weight: Mapped[Decimal | None] = mapped_column(Numeric(6, 4), nullable=True)
    sector_weights: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=list
    )

    # Liquidity
    portfolio_adv_coverage_days: Mapped[Decimal | None] = mapped_column(
        Numeric(8, 2), nullable=True
    )
    illiquid_position_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # Stress test summary
    stress_test_results: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=list
    )

    # Circuit breaker state
    circuit_breaker_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    daily_loss_pct: Mapped[Decimal | None] = mapped_column(Numeric(8, 4), nullable=True)

    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, default=list
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), default=_utcnow
    )


# ---------------------------------------------------------------------------
# Model: DailyPerformance
# ---------------------------------------------------------------------------

class DailyPerformance(Base):
    """
    End-of-day performance metrics, one row per calendar trading day.

    Unique on ``date`` — only one row per day is retained.
    """

    __tablename__ = "daily_performance"
    __table_args__ = (UniqueConstraint("date", name="uq_daily_performance_date"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    date: Mapped[date] = mapped_column(Date, nullable=False, index=True)

    # NAV & returns
    nav: Mapped[Decimal] = mapped_column(Numeric(15, 4), nullable=False)
    daily_return: Mapped[Decimal] = mapped_column(Numeric(10, 6), nullable=False)
    spy_return: Mapped[Decimal | None] = mapped_column(Numeric(10, 6), nullable=True)
    alpha: Mapped[Decimal | None] = mapped_column(Numeric(10, 6), nullable=True)
    cumulative_return: Mapped[Decimal | None] = mapped_column(Numeric(10, 6), nullable=True)

    # Rolling metrics
    sharpe_30d: Mapped[Decimal | None] = mapped_column(Numeric(8, 4), nullable=True)
    sortino_30d: Mapped[Decimal | None] = mapped_column(Numeric(8, 4), nullable=True)
    max_drawdown_30d: Mapped[Decimal | None] = mapped_column(Numeric(10, 6), nullable=True)
    volatility_30d: Mapped[Decimal | None] = mapped_column(Numeric(10, 6), nullable=True)

    # Trade activity
    trade_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    turnover_pct: Mapped[Decimal | None] = mapped_column(Numeric(8, 4), nullable=True)

    # Regime
    regime: Mapped[str | None] = mapped_column(String(64), nullable=True)
    vix_close: Mapped[Decimal | None] = mapped_column(Numeric(8, 2), nullable=True)

    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, default=list
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), default=_utcnow
    )


# ---------------------------------------------------------------------------
# Model: AuditLog
# ---------------------------------------------------------------------------

class AuditLog(Base):
    """
    Append-only audit trail for every significant system event.

    Rows are NEVER updated or deleted. The BigInteger serial PK supports
    high-volume inserts. ``git_sha`` is required for reproducibility —
    it pins the code version that produced each event.
    """

    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_time: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), default=_utcnow,
        index=True,
    )

    # Classification
    event_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    agent_name: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    action: Mapped[str] = mapped_column(String(128), nullable=False)

    # Optional entity reference
    entity_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    entity_type: Mapped[str | None] = mapped_column(String(64), nullable=True)

    # Payload
    details: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)

    # Reproducibility — code version that produced this event
    git_sha: Mapped[str] = mapped_column(String(40), nullable=False, default="")

    # Denormalised session / correlation context (optional)
    session_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    correlation_id: Mapped[str | None] = mapped_column(String(64), nullable=True)


# ---------------------------------------------------------------------------
# Model: ScoreSnapshot  (Learning agent — return backfill)
# ---------------------------------------------------------------------------

class ScoreSnapshot(Base):
    """
    Per-ticker score snapshot stored at each cycle, with next_30d_return
    backfilled once 30 days have passed.

    Replaces the in-memory ``_score_history`` list in LearningAgent so that
    learning state survives restarts.
    """

    __tablename__ = "score_snapshots"
    __table_args__ = (
        UniqueConstraint("ticker", "snapshot_date", name="uq_score_snapshot_ticker_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    snapshot_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    composite_score: Mapped[Decimal] = mapped_column(Numeric(6, 2), nullable=False)
    dimension_scores: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    regime: Mapped[str] = mapped_column(String(64), nullable=False, default="unknown")
    # Backfilled after 30 days
    next_30d_return: Mapped[Decimal | None] = mapped_column(Numeric(10, 6), nullable=True)
    spy_30d_return: Mapped[Decimal | None] = mapped_column(Numeric(10, 6), nullable=True)
    return_backfilled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), default=_utcnow
    )


# ---------------------------------------------------------------------------
# Model: ClosedTradeLearning  (Learning agent — trade attribution)
# ---------------------------------------------------------------------------

class ClosedTradeLearning(Base):
    """
    Persistent record of each closed trade as seen by the LearningAgent,
    including dimension scores at entry and computed alpha vs SPY.
    """

    __tablename__ = "closed_trades_learning"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trade_id: Mapped[str] = mapped_column(String(36), nullable=False, unique=True, index=True)
    ticker: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    entry_date: Mapped[date] = mapped_column(Date, nullable=False)
    exit_date: Mapped[date] = mapped_column(Date, nullable=False)
    holding_days: Mapped[int] = mapped_column(Integer, nullable=False)
    realized_pnl: Mapped[Decimal] = mapped_column(Numeric(15, 4), nullable=False)
    return_pct: Mapped[Decimal] = mapped_column(Numeric(10, 6), nullable=False)
    alpha_vs_spy: Mapped[Decimal] = mapped_column(Numeric(10, 6), nullable=False, default=0)
    regime_at_entry: Mapped[str] = mapped_column(String(64), nullable=False, default="unknown")
    composite_score_at_entry: Mapped[Decimal] = mapped_column(Numeric(6, 2), nullable=False)
    dimension_scores_at_entry: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    thesis_summary: Mapped[str] = mapped_column(String(2048), nullable=False, default="")
    exit_reason: Mapped[str] = mapped_column(String(64), nullable=False, default="rebalance")

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), default=_utcnow
    )


# ---------------------------------------------------------------------------
# Model: DimensionICRecord  (Learning agent — IC history)
# ---------------------------------------------------------------------------

class DimensionICRecord(Base):
    """
    Weekly IC snapshot for each scoring dimension.
    Allows tracking IC trend over time (not just latest value).
    """

    __tablename__ = "dimension_ic_records"
    __table_args__ = (
        UniqueConstraint("dimension", "as_of_date", name="uq_dim_ic_dimension_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dimension: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    as_of_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    information_coefficient: Mapped[Decimal] = mapped_column(Numeric(8, 4), nullable=False)
    win_rate: Mapped[Decimal] = mapped_column(Numeric(6, 4), nullable=False, default=0.5)
    avg_return_when_high: Mapped[Decimal] = mapped_column(Numeric(10, 6), nullable=False, default=0)
    avg_return_when_low: Mapped[Decimal] = mapped_column(Numeric(10, 6), nullable=False, default=0)
    n_observations: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), default=_utcnow
    )


# ---------------------------------------------------------------------------
# Model: PersonaPerformance  (Synthesizer — batting average tracking)
# ---------------------------------------------------------------------------

class PersonaPerformance(Base):
    """
    Tracks each persona's prediction accuracy over time.
    Updated whenever a position is closed and we can attribute the outcome
    back to the persona's signal at entry.
    """

    __tablename__ = "persona_performance"
    __table_args__ = (
        UniqueConstraint("persona", "as_of_date", name="uq_persona_perf_persona_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    persona: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    as_of_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    total_signals: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    correct_signals: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    batting_average: Mapped[Decimal] = mapped_column(Numeric(6, 4), nullable=False, default=0.5)
    avg_return_on_bullish: Mapped[Decimal] = mapped_column(Numeric(10, 6), nullable=True)
    avg_return_on_bearish: Mapped[Decimal] = mapped_column(Numeric(10, 6), nullable=True)
    # Synthesizer weight multiplier: starts at 1.0, adjusts monthly based on batting avg
    weight_multiplier: Mapped[Decimal] = mapped_column(Numeric(6, 4), nullable=False, default=1.0)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), default=_utcnow
    )


# ---------------------------------------------------------------------------
# Model: RegimeHistory  (Learning agent — regime attribution)
# ---------------------------------------------------------------------------

class RegimeHistory(Base):
    """
    Daily regime snapshot. Used by LearningAgent to look up what regime
    was active on any past date for proper trade attribution.
    """

    __tablename__ = "regime_history"
    __table_args__ = (
        UniqueConstraint("snapshot_date", name="uq_regime_history_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    snapshot_date: Mapped[date] = mapped_column(Date, nullable=False, unique=True, index=True)
    regime: Mapped[str] = mapped_column(String(64), nullable=False)
    vix_close: Mapped[Decimal | None] = mapped_column(Numeric(8, 2), nullable=True)
    spy_return_1d: Mapped[Decimal | None] = mapped_column(Numeric(10, 6), nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), default=_utcnow
    )
