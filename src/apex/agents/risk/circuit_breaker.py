"""
APEX Circuit Breaker

Monitors real-time risk thresholds and triggers a system halt when any
threshold is breached. The halt is IRREVERSIBLE within the process:
once triggered, no new orders will be accepted until restart.

Thresholds:
  - Daily P&L loss exceeds configured limit (default: -2%)
  - Portfolio drawdown from HWM exceeds limit (default: -20%)
  - API error count exceeds consecutive failure limit (default: 5)

On trigger:
  1. Sets internal `_halted` flag (permanent for process lifetime)
  2. Publishes CircuitBreakerEvent (logged, alerting)
  3. Publishes SystemHaltEvent (causes all agents to stop processing)

Design notes:
  - Thread-safe via asyncio (single-threaded event loop)
  - No reset() method — restart the process to resume trading
  - All checks are non-blocking; they publish events but do not raise
  - Idempotent: re-checking after halt does nothing further
"""
from __future__ import annotations

import asyncio
from datetime import datetime

import structlog

from apex.core.config import RiskConfig
from apex.core.events import CircuitBreakerEvent, SystemHaltEvent

# Use TYPE_CHECKING to avoid circular import
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from apex.core.bus import EventBus

log = structlog.get_logger(__name__)


class CircuitBreaker:
    """
    Safety mechanism that halts all trading on extreme risk events.

    Monitors three independent risk channels:
      1. Daily P&L — guards against catastrophic intraday losses
      2. Drawdown — guards against prolonged equity decline
      3. API errors — guards against broker/data connectivity failures

    The halt is IRREVERSIBLE within the process lifetime.
    """

    def __init__(self, config: RiskConfig, bus: "EventBus") -> None:
        self._config = config
        self._bus = bus
        self._halted: bool = False
        self._halt_reason: str = ""
        self._halt_time: datetime | None = None
        self._api_error_count: int = 0
        self._daily_loss_checked: bool = False
        self._drawdown_checked: bool = False

    # ------------------------------------------------------------------
    # Public state accessors
    # ------------------------------------------------------------------

    def is_halted(self) -> bool:
        """Return True if the circuit breaker has been tripped."""
        return self._halted

    @property
    def halt_reason(self) -> str:
        """Human-readable reason for the halt (empty if not halted)."""
        return self._halt_reason

    @property
    def halt_time(self) -> datetime | None:
        """UTC datetime when halt was triggered (None if not halted)."""
        return self._halt_time

    @property
    def api_error_count(self) -> int:
        """Current consecutive API error count."""
        return self._api_error_count

    # ------------------------------------------------------------------
    # 1. Daily Loss Check
    # ------------------------------------------------------------------

    async def check_daily_loss(self, current_pnl_pct: float) -> bool:
        """
        Check whether today's P&L exceeds the daily loss limit.

        Args:
            current_pnl_pct: Today's P&L as a fraction of NAV (e.g. -0.025 = -2.5%)

        Returns:
            True if the circuit breaker has been triggered (or was already tripped),
            False if within acceptable limits.
        """
        if self._halted:
            return True

        threshold = self._config.daily_loss_limit  # negative number, e.g. -0.02

        if current_pnl_pct <= threshold:
            await self.trigger(
                reason=f"Daily loss limit breached: {current_pnl_pct:.2%} ≤ {threshold:.2%}",
                value=current_pnl_pct,
            )
            return True

        log.debug(
            "circuit_breaker.daily_loss_ok",
            current_pnl_pct=round(current_pnl_pct, 4),
            threshold=threshold,
        )
        return False

    # ------------------------------------------------------------------
    # 2. Drawdown Check
    # ------------------------------------------------------------------

    async def check_drawdown(self, current_drawdown: float) -> bool:
        """
        Check whether the portfolio drawdown from HWM exceeds the halt threshold.

        Args:
            current_drawdown: Current drawdown as a negative fraction
                              (e.g. -0.15 = 15% below HWM)

        Returns:
            True if halted (breached or already triggered), False otherwise.
        """
        if self._halted:
            return True

        threshold = self._config.drawdown_halt_threshold  # negative number, e.g. -0.20

        if current_drawdown <= threshold:
            await self.trigger(
                reason=(
                    f"Maximum drawdown limit breached: "
                    f"{current_drawdown:.2%} ≤ {threshold:.2%}"
                ),
                value=current_drawdown,
            )
            return True

        log.debug(
            "circuit_breaker.drawdown_ok",
            current_drawdown=round(current_drawdown, 4),
            threshold=threshold,
        )
        return False

    # ------------------------------------------------------------------
    # 3. API Error Tracking
    # ------------------------------------------------------------------

    async def record_api_error(self) -> bool:
        """
        Record a consecutive API/broker error and check if halt threshold is met.

        Consecutive errors indicate systemic connectivity failure.

        Returns:
            True if halt triggered, False otherwise.
        """
        if self._halted:
            return True

        self._api_error_count += 1
        threshold = self._config.circuit_breaker_api_errors

        log.warning(
            "circuit_breaker.api_error_recorded",
            count=self._api_error_count,
            threshold=threshold,
        )

        if self._api_error_count >= threshold:
            await self.trigger(
                reason=(
                    f"API error limit breached: "
                    f"{self._api_error_count} consecutive errors ≥ {threshold}"
                ),
                value=float(self._api_error_count),
            )
            return True

        return False

    def reset_api_errors(self) -> None:
        """
        Reset the consecutive API error counter.

        Call this after a successful API operation to indicate connectivity
        has been restored. Does NOT reset the halt if already triggered.
        """
        if self._api_error_count > 0:
            log.info(
                "circuit_breaker.api_errors_reset",
                previous_count=self._api_error_count,
            )
        self._api_error_count = 0

    # ------------------------------------------------------------------
    # Core trigger — IRREVERSIBLE
    # ------------------------------------------------------------------

    async def trigger(self, reason: str, value: float | None = None) -> None:
        """
        Trigger a system halt. This action is IRREVERSIBLE within the process.

        Once triggered:
          1. Sets _halted = True permanently
          2. Publishes CircuitBreakerEvent (for alerting/logging)
          3. Publishes SystemHaltEvent (causes agents to stop)

        Subsequent calls are silently ignored (idempotent).

        Args:
            reason: Human-readable description of why the halt was triggered
            value:  The metric value that caused the breach (for logging/alerting)
        """
        if self._halted:
            # Already halted — idempotent
            log.debug(
                "circuit_breaker.already_halted",
                new_reason=reason,
                original_reason=self._halt_reason,
            )
            return

        # Set halt flag — this is the point of no return
        self._halted = True
        self._halt_reason = reason
        self._halt_time = datetime.utcnow()

        log.critical(
            "circuit_breaker.TRIGGERED",
            reason=reason,
            value=value,
            halt_time=self._halt_time.isoformat(),
        )

        # Publish circuit breaker event (monitoring / alerting)
        cb_event = CircuitBreakerEvent(
            source_agent="circuit_breaker",
            trigger=reason,
            trigger_value=value,
            threshold=self._get_threshold_for_reason(reason),
        )

        # Publish system halt event (stops all agents)
        halt_event = SystemHaltEvent(
            source_agent="circuit_breaker",
            reason=reason,
            triggered_by="circuit_breaker",
        )

        # Publish both — catch any errors to ensure we don't fail silently
        for event in (cb_event, halt_event):
            try:
                await self._bus.publish(event)
            except Exception as exc:
                # Log but do not re-raise — halt must complete even if bus fails
                log.error(
                    "circuit_breaker.publish_failed",
                    event_type=type(event).__name__,
                    error=str(exc),
                )

    # ------------------------------------------------------------------
    # Status report
    # ------------------------------------------------------------------

    def status(self) -> dict:
        """Return a dictionary summarizing current circuit breaker state."""
        return {
            "halted": self._halted,
            "halt_reason": self._halt_reason,
            "halt_time": self._halt_time.isoformat() if self._halt_time else None,
            "api_error_count": self._api_error_count,
            "thresholds": {
                "daily_loss_limit": self._config.daily_loss_limit,
                "drawdown_halt_threshold": self._config.drawdown_halt_threshold,
                "circuit_breaker_api_errors": self._config.circuit_breaker_api_errors,
            },
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_threshold_for_reason(self, reason: str) -> float | None:
        """Extract threshold value based on the reason description."""
        reason_lower = reason.lower()
        if "daily loss" in reason_lower:
            return self._config.daily_loss_limit
        if "drawdown" in reason_lower:
            return self._config.drawdown_halt_threshold
        if "api error" in reason_lower:
            return float(self._config.circuit_breaker_api_errors)
        return None
