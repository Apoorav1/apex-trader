"""
Shared utilities for all dimension scorers.

Provides robust, reusable building blocks so every scorer stays DRY
and handles edge cases (empty universe, None values, outliers) consistently.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence


# ---------------------------------------------------------------------------
# Percentile ranking
# ---------------------------------------------------------------------------

def percentile_rank(value: float, universe_values: Sequence[float]) -> float:
    """
    Compute the percentile rank of `value` within `universe_values`.

    Returns a float in [0.0, 1.0] where:
      0.0 = lowest in universe
      1.0 = highest in universe

    Uses "proportion of universe that is strictly less than value" +
    0.5 × (proportion equal), i.e. midpoint interpolation.  This matches
    the scipy.stats.percentileofscore 'midpoint' convention.

    If universe_values is empty, returns 0.5 (neutral).
    """
    if not universe_values:
        return 0.5

    n = len(universe_values)
    below = sum(1 for v in universe_values if v < value)
    equal = sum(1 for v in universe_values if v == value)
    return (below + 0.5 * equal) / n


def pct_rank_score(
    value: float,
    universe_values: Sequence[float],
    higher_is_better: bool = True,
) -> float:
    """
    Return a 0–100 score based on percentile rank.

    Parameters
    ----------
    value : float
        The ticker's metric value.
    universe_values : list of float
        Metric values for all peers in the comparison universe.
    higher_is_better : bool
        If True, higher values receive higher scores.
        If False (e.g., P/E, debt/equity), lower values receive higher scores.
    """
    pct = percentile_rank(value, universe_values)
    if not higher_is_better:
        pct = 1.0 - pct
    return pct * 100.0


# ---------------------------------------------------------------------------
# Weighted average
# ---------------------------------------------------------------------------

def weighted_avg(
    scores: dict[str, float],
    weights: dict[str, float],
    default_score: float = 50.0,
) -> tuple[float, float, list[str]]:
    """
    Compute a weighted average of available scores.

    Only components present in both `scores` and `weights` are included.
    Missing components cause the remaining weights to be renormalized.

    Returns
    -------
    composite_score : float
        Weighted average score (0–100).
    confidence : float
        Fraction of the total weight that was actually available (0.0–1.0).
    missing_flags : list[str]
        Names of components that were missing.
    """
    total_weight = sum(weights.values())
    available_weight = 0.0
    weighted_sum = 0.0
    missing: list[str] = []

    for component, w in weights.items():
        if component in scores and not math.isnan(scores[component]):
            weighted_sum += scores[component] * w
            available_weight += w
        else:
            missing.append(component)

    if available_weight == 0.0:
        return default_score, 0.0, missing

    # Renormalize: scale by (total_weight / available_weight) so that
    # the missing components don't deflate the score artificially.
    composite = weighted_sum / available_weight
    confidence = available_weight / total_weight if total_weight > 0 else 0.0

    return composite, confidence, missing


# ---------------------------------------------------------------------------
# Metric extraction helpers
# ---------------------------------------------------------------------------

def safe_float(value: float | None) -> float:
    """Return value if not None and finite, else NaN."""
    if value is None:
        return math.nan
    try:
        f = float(value)
        return f if math.isfinite(f) else math.nan
    except (TypeError, ValueError):
        return math.nan


def is_valid(value: float | None) -> bool:
    """True iff value is not None and finite."""
    return value is not None and math.isfinite(float(value))


def clamp(value: float, lo: float = 0.0, hi: float = 100.0) -> float:
    """Clamp value to [lo, hi]."""
    return max(lo, min(hi, value))
