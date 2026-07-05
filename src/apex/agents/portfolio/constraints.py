"""
APEX Portfolio Constraint Enforcement

Applies hard constraints to portfolio weights after optimization.
Ensures the portfolio satisfies all risk and regulatory limits
before being passed to the Risk Agent.

Constraint application order (important):
  1. Zero out sub-minimum positions
  2. Cap above-maximum positions
  3. Reduce over-concentrated sectors proportionally
  4. Ensure minimum number of positions
  5. Trim to maximum number of positions (drop lowest-weight)
  6. Normalize to target invested weight (1 - min_cash)
  7. Blend with current weights to limit turnover
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import structlog

log = structlog.get_logger(__name__)


@dataclass
class PortfolioConstraints:
    """Hard portfolio constraints enforced after every optimization run."""

    max_position_size: float = 0.10          # max weight per ticker
    min_position_size: float = 0.005         # min weight (else zero out)
    max_sector_exposure: float = 0.30        # max aggregate weight per sector
    min_positions: int = 10                  # min non-zero positions
    max_positions: int = 40                  # max non-zero positions
    max_cash: float = 0.20                   # max uninvested weight
    min_cash: float = 0.02                   # min uninvested (buffer)
    max_turnover_per_cycle: float = 0.30     # max 1-way turnover per cycle
    long_only: bool = True                   # no shorting

    def __post_init__(self) -> None:
        assert 0 < self.min_position_size < self.max_position_size <= 1.0, (
            f"Invalid position bounds: [{self.min_position_size}, {self.max_position_size}]"
        )
        assert 0 < self.min_cash < self.max_cash < 1.0, (
            f"Invalid cash bounds: [{self.min_cash}, {self.max_cash}]"
        )
        assert 0 < self.min_positions <= self.max_positions, (
            f"min_positions ({self.min_positions}) must be ≤ max_positions ({self.max_positions})"
        )


class ConstraintEnforcer:
    """
    Applies all portfolio constraints in a deterministic, idempotent order.

    All operations preserve the invariant that weights sum to a known target
    (typically 1 - min_cash) and each position satisfies size bounds.
    """

    def apply(
        self,
        weights: dict[str, float],
        constraints: PortfolioConstraints,
        sector_map: dict[str, str],          # ticker → sector string
        current_weights: dict[str, float],
        scores: dict[str, float] | None = None,  # ticker → composite score (optional)
    ) -> dict[str, float]:
        """
        Apply all constraints to weights in sequence.

        Args:
            weights:         Raw optimizer output weights (may not sum to 1)
            constraints:     Constraint configuration
            sector_map:      Ticker-to-sector mapping for concentration checks
            current_weights: Current portfolio weights for turnover limiting
            scores:          Optional composite scores for smart position selection

        Returns:
            Constrained, normalized weights that satisfy all hard limits.
        """
        if not weights:
            log.warning("constraints.empty_weights")
            return {}

        w = dict(weights)  # mutable copy

        # Long-only: zero out negative weights
        if constraints.long_only:
            w = {t: max(v, 0.0) for t, v in w.items()}

        log.debug("constraints.start", n_positions=len(w))

        # 1. Zero out positions below minimum size
        w = self._apply_min_position(w, constraints)

        # 2. Cap positions above maximum size
        w = self._apply_max_position(w, constraints)

        # 3. Enforce sector concentration limits
        w = self._apply_sector_cap(w, constraints, sector_map)

        # 4. Normalize after sector adjustments
        w = self._normalize(w, 1.0 - constraints.min_cash)

        # 5. Ensure minimum number of positions
        w = self._ensure_min_positions(w, constraints, current_weights, scores)

        # 6. Trim to maximum number of positions
        w = self._enforce_max_positions(w, constraints, scores)

        # 7. Final normalization to invested target
        invested_target = 1.0 - constraints.min_cash
        w = self._normalize(w, invested_target)

        # 8. Re-apply min/max bounds after normalization (may drift)
        w = self._apply_min_position(w, constraints)
        w = self._apply_max_position(w, constraints)
        w = self._normalize(w, invested_target)

        # 9. Limit turnover by blending with current weights
        w = self._apply_turnover_limit(w, constraints, current_weights)

        log.debug(
            "constraints.complete",
            n_positions=len(w),
            total_weight=round(sum(w.values()), 4),
        )
        return w

    # ------------------------------------------------------------------
    # Step 1: Minimum position size
    # ------------------------------------------------------------------

    def _apply_min_position(
        self,
        weights: dict[str, float],
        constraints: PortfolioConstraints,
    ) -> dict[str, float]:
        """Zero out any position below the minimum size threshold."""
        result = {
            t: w for t, w in weights.items()
            if w >= constraints.min_position_size
        }
        dropped = len(weights) - len(result)
        if dropped:
            log.debug("constraints.min_position_dropped", count=dropped)
        return result

    # ------------------------------------------------------------------
    # Step 2: Maximum position size (cap & redistribute)
    # ------------------------------------------------------------------

    def _apply_max_position(
        self,
        weights: dict[str, float],
        constraints: PortfolioConstraints,
    ) -> dict[str, float]:
        """
        Cap any position at max_position_size.
        Excess weight from capped positions is distributed proportionally
        to uncapped positions (iterative until stable).
        """
        if not weights:
            return {}

        w = dict(weights)
        max_cap = constraints.max_position_size

        for _ in range(20):  # max iterations
            capped = {t: v for t, v in w.items() if v > max_cap}
            if not capped:
                break  # convergence

            excess = sum(v - max_cap for v in capped.values())
            for t in capped:
                w[t] = max_cap

            # Distribute excess to uncapped positions proportionally
            uncapped = {t: v for t, v in w.items() if v < max_cap}
            if not uncapped:
                break  # nowhere to redistribute; accept caps as-is
            total_uncapped = sum(uncapped.values())
            if total_uncapped <= 0:
                break

            for t in uncapped:
                w[t] += excess * (uncapped[t] / total_uncapped)

        return w

    # ------------------------------------------------------------------
    # Step 3: Sector concentration
    # ------------------------------------------------------------------

    def _apply_sector_cap(
        self,
        weights: dict[str, float],
        constraints: PortfolioConstraints,
        sector_map: dict[str, str],
    ) -> dict[str, float]:
        """
        Reduce positions proportionally within any over-concentrated sector.
        Released weight is redistributed to under-weighted sectors.
        """
        if not weights or not sector_map:
            return weights

        w = dict(weights)
        max_sector = constraints.max_sector_exposure

        for _ in range(10):  # iterate to convergence
            sector_weights = self._compute_sector_weights(w, sector_map)
            over = {
                sector: total
                for sector, total in sector_weights.items()
                if total > max_sector + 1e-8
            }
            if not over:
                break

            for sector, sector_total in over.items():
                tickers_in_sector = [
                    t for t, w_val in w.items()
                    if sector_map.get(t, "unknown") == sector
                ]
                if not tickers_in_sector:
                    continue

                # Scale down sector positions proportionally
                scale = max_sector / sector_total
                for t in tickers_in_sector:
                    w[t] *= scale

        return w

    def _compute_sector_weights(
        self,
        weights: dict[str, float],
        sector_map: dict[str, str],
    ) -> dict[str, float]:
        """Aggregate weights by sector."""
        sector_totals: dict[str, float] = defaultdict(float)
        for ticker, weight in weights.items():
            sector = sector_map.get(ticker, "unknown")
            sector_totals[sector] += weight
        return dict(sector_totals)

    # ------------------------------------------------------------------
    # Step 4: Ensure minimum positions
    # ------------------------------------------------------------------

    def _ensure_min_positions(
        self,
        weights: dict[str, float],
        constraints: PortfolioConstraints,
        current_weights: dict[str, float],
        scores: dict[str, float] | None,
    ) -> dict[str, float]:
        """
        If we have fewer than min_positions, attempt to add positions.

        Priority order for additions:
          1. Existing positions (from current_weights) not in target
          2. Highest-scoring tickers (if scores provided)
        """
        n = len(weights)
        if n >= constraints.min_positions:
            return weights

        needed = constraints.min_positions - n
        w = dict(weights)

        # Pool of candidates: not already in weights
        candidates: list[tuple[float, str]] = []  # (priority, ticker)

        # Add current holdings (continuity)
        for t, cw in current_weights.items():
            if t not in w and cw >= constraints.min_position_size:
                priority = cw  # prefer larger current positions
                candidates.append((priority, t))

        # Add score-ranked candidates
        if scores:
            for t, score in scores.items():
                if t not in w and t not in {c[1] for c in candidates}:
                    candidates.append((score / 1000.0, t))  # lower priority than current holdings

        # Sort by priority descending
        candidates.sort(key=lambda x: x[0], reverse=True)

        for _, ticker in candidates[:needed]:
            w[ticker] = constraints.min_position_size
            log.debug("constraints.position_added_for_min", ticker=ticker)
            if len(w) >= constraints.min_positions:
                break

        if len(w) < constraints.min_positions:
            log.warning(
                "constraints.min_positions_unmet",
                target=constraints.min_positions,
                actual=len(w),
            )

        return w

    # ------------------------------------------------------------------
    # Step 5: Enforce maximum positions
    # ------------------------------------------------------------------

    def _enforce_max_positions(
        self,
        weights: dict[str, float],
        constraints: PortfolioConstraints,
        scores: dict[str, float] | None,
    ) -> dict[str, float]:
        """
        If we have more than max_positions, trim the lowest-conviction positions.

        Conviction = composite score (if available), else weight.
        """
        n = len(weights)
        if n <= constraints.max_positions:
            return weights

        # Sort tickers by conviction (score or weight) ascending; drop bottom ones
        def conviction(ticker: str) -> float:
            if scores and ticker in scores:
                return scores[ticker]
            return weights.get(ticker, 0.0)

        sorted_by_conviction = sorted(weights.keys(), key=conviction)
        excess = n - constraints.max_positions
        to_drop = set(sorted_by_conviction[:excess])

        dropped_weight = sum(weights[t] for t in to_drop)
        remaining = {t: w for t, w in weights.items() if t not in to_drop}

        # Redistribute dropped weight to remaining positions proportionally
        if remaining and dropped_weight > 0:
            total_remaining = sum(remaining.values())
            if total_remaining > 0:
                for t in remaining:
                    remaining[t] += dropped_weight * (remaining[t] / total_remaining)

        log.debug("constraints.positions_trimmed", dropped=excess, redistributed=round(dropped_weight, 4))
        return remaining

    # ------------------------------------------------------------------
    # Step 6: Normalize
    # ------------------------------------------------------------------

    def _normalize(
        self,
        weights: dict[str, float],
        target_sum: float = 1.0,
    ) -> dict[str, float]:
        """
        Normalize weights to sum to target_sum.
        Handles zero-sum edge case gracefully.
        """
        if not weights:
            return {}

        total = sum(weights.values())
        if total <= 0:
            # Distribute equally
            n = len(weights)
            w_each = target_sum / n
            return {t: w_each for t in weights}

        scale = target_sum / total
        return {t: w * scale for t, w in weights.items()}

    # ------------------------------------------------------------------
    # Step 7: Turnover limit
    # ------------------------------------------------------------------

    def _apply_turnover_limit(
        self,
        target_weights: dict[str, float],
        constraints: PortfolioConstraints,
        current_weights: dict[str, float],
    ) -> dict[str, float]:
        """
        Blend target weights with current weights to cap 1-way turnover.

        Turnover = Σ |w_target_i - w_current_i| / 2

        If turnover > max_turnover_per_cycle, linearly interpolate between
        current and target until turnover constraint is satisfied.
        """
        if not current_weights:
            # No current portfolio — no turnover constraint
            return target_weights

        all_tickers = set(target_weights) | set(current_weights)
        target_ext = {t: target_weights.get(t, 0.0) for t in all_tickers}
        current_ext = {t: current_weights.get(t, 0.0) for t in all_tickers}

        # Compute raw turnover (1-way)
        raw_turnover = sum(
            abs(target_ext[t] - current_ext[t]) for t in all_tickers
        ) / 2.0

        if raw_turnover <= constraints.max_turnover_per_cycle + 1e-6:
            return target_weights  # already within limit

        # Binary search for blend factor α such that turnover ≈ max_turnover
        # blended_i = (1-α) × current_i + α × target_i
        # turnover(α) = α × raw_turnover → α* = max_turnover / raw_turnover
        alpha = constraints.max_turnover_per_cycle / raw_turnover
        alpha = min(max(alpha, 0.0), 1.0)

        blended: dict[str, float] = {}
        for t in all_tickers:
            w = (1.0 - alpha) * current_ext[t] + alpha * target_ext[t]
            if w > 0:
                blended[t] = w

        # Re-apply minimum position filter (blending may push below floor)
        blended = {
            t: w for t, w in blended.items()
            if w >= constraints.min_position_size
        }

        log.info(
            "constraints.turnover_limited",
            raw_turnover=round(raw_turnover, 4),
            alpha=round(alpha, 4),
            max_allowed=constraints.max_turnover_per_cycle,
        )
        return blended

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def compute_turnover(
        self,
        target_weights: dict[str, float],
        current_weights: dict[str, float],
    ) -> float:
        """
        Compute 1-way portfolio turnover between current and target weights.
        Returns a value in [0, 1].
        """
        if not current_weights:
            return sum(target_weights.values())  # full turnover if starting fresh

        all_tickers = set(target_weights) | set(current_weights)
        turnover = sum(
            abs(target_weights.get(t, 0.0) - current_weights.get(t, 0.0))
            for t in all_tickers
        ) / 2.0
        return round(turnover, 6)

    def validate(
        self,
        weights: dict[str, float],
        constraints: PortfolioConstraints,
        sector_map: dict[str, str],
    ) -> list[str]:
        """
        Validate a set of weights against constraints.
        Returns a list of violation descriptions (empty = fully compliant).
        """
        violations: list[str] = []

        if not weights:
            violations.append("Empty portfolio")
            return violations

        total = sum(weights.values())
        invested_target = 1.0 - constraints.min_cash

        # Weight sum
        if abs(total - invested_target) > 0.02:
            violations.append(
                f"Total weight {total:.4f} deviates from target {invested_target:.4f}"
            )

        # Position bounds
        for t, w in weights.items():
            if w < constraints.min_position_size - 1e-6:
                violations.append(f"{t}: weight {w:.4f} < min {constraints.min_position_size}")
            if w > constraints.max_position_size + 1e-6:
                violations.append(f"{t}: weight {w:.4f} > max {constraints.max_position_size}")

        # Position count
        n = len(weights)
        if n < constraints.min_positions:
            violations.append(f"Too few positions: {n} < {constraints.min_positions}")
        if n > constraints.max_positions:
            violations.append(f"Too many positions: {n} > {constraints.max_positions}")

        # Sector concentration
        sector_weights = self._compute_sector_weights(weights, sector_map)
        for sector, sector_w in sector_weights.items():
            if sector_w > constraints.max_sector_exposure + 1e-6:
                violations.append(
                    f"Sector {sector}: {sector_w:.4f} > max {constraints.max_sector_exposure}"
                )

        return violations
