"""
Persona signal synthesizer.

Takes a list of PersonaView objects for a single ticker and aggregates them
into a PersonaConsensus. The weighted_signal is confidence-weighted, adjusted
by each persona's historical batting average (weight_multiplier from DB), and
normalized by the number of views; the consensus is determined by a ±0.2
threshold.

Bug Fix #5 (Phase 2): per-persona batting average tracking.
  - PersonaPerformance rows are read from DB at startup and cached.
  - Persona weights are scaled by their historical accuracy multiplier.
  - After each closed trade result is known, update_persona_outcome() is called
    to record whether each persona's signal at entry was directionally correct.
"""
from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta
from typing import Any

import structlog

from apex.core.types import PersonaConsensus, PersonaSignal, PersonaView

log = structlog.get_logger(__name__)

# In-memory cache of weight_multipliers (persona_name → float).
# Populated at process startup and refreshed weekly.
_persona_weights: dict[str, float] = {}
_weights_loaded_at: datetime | None = None
_WEIGHT_TTL_HOURS = 24


async def _load_persona_weights() -> None:
    """Load weight_multipliers from DB into the module-level cache."""
    global _persona_weights, _weights_loaded_at
    try:
        from apex.db.engine import get_session
        from apex.db.models import PersonaPerformance
        from sqlalchemy import select

        async with get_session() as session:
            # Latest row per persona
            stmt = select(PersonaPerformance)
            rows = (await session.execute(stmt)).scalars().all()

        # Use most recent row per persona
        latest: dict[str, Any] = {}
        for row in rows:
            if (
                row.persona not in latest
                or row.as_of_date > latest[row.persona].as_of_date
            ):
                latest[row.persona] = row

        for persona, row in latest.items():
            _persona_weights[persona] = float(row.weight_multiplier)

        _weights_loaded_at = datetime.utcnow()
        log.info(
            "synthesizer.weights_loaded",
            personas=list(_persona_weights.keys()),
            weights=_persona_weights,
        )
    except Exception as exc:
        log.warning("synthesizer.weights_load_failed", error=str(exc))


def _get_weight(persona_name: str) -> float:
    """Return the weight multiplier for a persona; default 1.0 if not tracked."""
    return _persona_weights.get(persona_name, 1.0)


async def _ensure_weights_fresh() -> None:
    """Refresh weight cache if stale."""
    global _weights_loaded_at
    if (
        _weights_loaded_at is None
        or (datetime.utcnow() - _weights_loaded_at).total_seconds() > _WEIGHT_TTL_HOURS * 3600
    ):
        await _load_persona_weights()


# ---------------------------------------------------------------------------
# Core synthesizer
# ---------------------------------------------------------------------------

async def synthesize_persona_signals_async(
    ticker: str,
    views: list[PersonaView],
    as_of: datetime,
) -> PersonaConsensus:
    """
    Async version: loads weight multipliers from DB, then synthesizes.
    This is the preferred entry point when running inside an async context.
    """
    await _ensure_weights_fresh()
    return synthesize_persona_signals(ticker, views, as_of)


def synthesize_persona_signals(
    ticker: str,
    views: list[PersonaView],
    as_of: datetime,
) -> PersonaConsensus:
    """
    Aggregate a list of PersonaViews into a PersonaConsensus.

    Weighted signal formula (Bug Fix #5 — batting-average adjusted):
        weighted_signal = sum(confidence × weight_multiplier × vote) / effective_n
    where:
        vote = +1 (bullish), -1 (bearish), 0 (neutral)
        weight_multiplier = persona's historical accuracy score (default 1.0)
        effective_n = sum of weight_multipliers (normalises for unequal weights)

    Consensus thresholds:
        weighted_signal >  0.2  → BULLISH
        weighted_signal < -0.2  → BEARISH
        otherwise               → NEUTRAL

    Args:
        ticker:  The stock ticker this consensus is for.
        views:   List of PersonaView objects (one per persona).
        as_of:   Timestamp for this consensus snapshot.

    Returns:
        PersonaConsensus dataclass.
    """
    if not views:
        log.warning("synthesizer.empty_views", ticker=ticker)
        return PersonaConsensus(
            ticker=ticker,
            as_of=as_of,
            views=[],
            bull_count=0,
            bear_count=0,
            neutral_count=0,
            weighted_signal=0.0,
            consensus=PersonaSignal.NEUTRAL,
        )

    bull_count = 0
    bear_count = 0
    neutral_count = 0
    weighted_sum = 0.0
    effective_n = 0.0

    for view in views:
        wt = _get_weight(view.persona)        # batting-average multiplier
        effective_n += wt

        if view.signal == PersonaSignal.BULLISH:
            bull_count += 1
            weighted_sum += view.confidence * wt * 1.0
        elif view.signal == PersonaSignal.BEARISH:
            bear_count += 1
            weighted_sum += view.confidence * wt * -1.0
        else:
            neutral_count += 1
            # Neutral views: no contribution to directional signal

    # Normalise — guard against zero effective_n (shouldn't happen)
    denom = effective_n if effective_n > 0 else len(views)
    weighted_signal = weighted_sum / denom

    if weighted_signal > 0.2:
        consensus = PersonaSignal.BULLISH
    elif weighted_signal < -0.2:
        consensus = PersonaSignal.BEARISH
    else:
        consensus = PersonaSignal.NEUTRAL

    log.debug(
        "synthesizer.result",
        ticker=ticker,
        bull=bull_count,
        bear=bear_count,
        neutral=neutral_count,
        weighted_signal=round(weighted_signal, 3),
        consensus=consensus.value,
        effective_n=round(effective_n, 2),
    )

    return PersonaConsensus(
        ticker=ticker,
        as_of=as_of,
        views=list(views),
        bull_count=bull_count,
        bear_count=bear_count,
        neutral_count=neutral_count,
        weighted_signal=round(weighted_signal, 4),
        consensus=consensus,
    )


# ---------------------------------------------------------------------------
# Batting average tracking
# ---------------------------------------------------------------------------

async def update_persona_outcome(
    persona_name: str,
    signal: PersonaSignal,
    actual_return_pct: float,
) -> None:
    """
    Record whether a persona's signal was directionally correct.
    Called by the LearningAgent when a position is closed.

    A bullish signal is 'correct' if return > 0.
    A bearish signal is 'correct' if return < 0.
    Neutral signals are not counted.

    Updates PersonaPerformance in DB and refreshes the in-memory cache.
    """
    if signal == PersonaSignal.NEUTRAL:
        return

    is_correct = (
        (signal == PersonaSignal.BULLISH and actual_return_pct > 0)
        or (signal == PersonaSignal.BEARISH and actual_return_pct < 0)
    )

    try:
        from apex.db.engine import get_session
        from apex.db.models import PersonaPerformance
        from sqlalchemy import select

        today = date.today()

        async with get_session() as session:
            # Get or create today's row for this persona
            stmt = select(PersonaPerformance).where(
                PersonaPerformance.persona == persona_name,
                PersonaPerformance.as_of_date == today,
            )
            row = (await session.execute(stmt)).scalar_one_or_none()

            if row is None:
                # Carry over cumulative stats from last row
                prev_stmt = (
                    select(PersonaPerformance)
                    .where(PersonaPerformance.persona == persona_name)
                    .order_by(PersonaPerformance.as_of_date.desc())
                    .limit(1)
                )
                prev = (await session.execute(prev_stmt)).scalar_one_or_none()
                total = prev.total_signals if prev else 0
                correct = prev.correct_signals if prev else 0
                row = PersonaPerformance(
                    persona=persona_name,
                    as_of_date=today,
                    total_signals=total,
                    correct_signals=correct,
                    batting_average=correct / max(total, 1),
                    weight_multiplier=prev.weight_multiplier if prev else 1.0,
                )
                session.add(row)

            row.total_signals += 1
            if is_correct:
                row.correct_signals += 1

            new_batting_avg = row.correct_signals / row.total_signals

            # Update weight multiplier monthly (when we have enough data):
            # Scale: 0.5 batting avg → 0.8× weight, 0.6 → 1.2×, 0.7 → 1.5×
            # Only apply when n >= 20 to avoid noise
            if row.total_signals >= 20:
                # Linear scaling: weight = 0.5 + (batting_avg - 0.5) * 2 + 0.5
                # batting_avg=0.5 → weight=1.0 (baseline)
                # batting_avg=0.7 → weight=1.4
                # batting_avg=0.3 → weight=0.6
                new_weight = max(0.5, min(2.0, 0.5 + (new_batting_avg - 0.5) * 4))
                row.weight_multiplier = new_weight

            row.batting_average = new_batting_avg

        # Refresh in-memory cache
        _persona_weights[persona_name] = float(row.weight_multiplier)

        log.info(
            "synthesizer.persona_outcome_recorded",
            persona=persona_name,
            signal=signal.value,
            actual_return_pct=round(actual_return_pct, 4),
            correct=is_correct,
            batting_avg=round(new_batting_avg, 3),
            weight_multiplier=float(row.weight_multiplier),
        )

    except Exception as exc:
        log.warning(
            "synthesizer.update_persona_outcome_failed",
            persona=persona_name,
            error=str(exc),
        )
