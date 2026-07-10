"""
Persona signal synthesizer.

Takes a list of PersonaView objects for a single ticker and aggregates them
into a PersonaConsensus. The weighted_signal is confidence-weighted and
normalized by the number of views; the consensus is determined by a
±0.2 threshold.
"""
from __future__ import annotations

from datetime import datetime

import structlog

from apex.core.types import PersonaConsensus, PersonaSignal, PersonaView

log = structlog.get_logger(__name__)


def synthesize_persona_signals(
    ticker: str,
    views: list[PersonaView],
    as_of: datetime,
) -> PersonaConsensus:
    """
    Aggregate a list of PersonaViews into a PersonaConsensus.

    Weighted signal formula:
        weighted_signal = sum(confidence × vote) / len(views)
    where vote = +1 (bullish), -1 (bearish), 0 (neutral).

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

    for view in views:
        if view.signal == PersonaSignal.BULLISH:
            bull_count += 1
            weighted_sum += view.confidence * 1.0
        elif view.signal == PersonaSignal.BEARISH:
            bear_count += 1
            weighted_sum += view.confidence * -1.0
        else:
            neutral_count += 1
            # Neutral views contribute 0 to the weighted sum

    weighted_signal = weighted_sum / len(views)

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
