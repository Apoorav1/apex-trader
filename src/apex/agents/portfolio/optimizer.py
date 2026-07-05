"""
APEX Portfolio Optimizer

Implements three portfolio construction methods with a fallback chain:
  1. Black-Litterman (primary)
  2. Risk Parity (fallback)
  3. Equal Weight (last resort)

All methods operate on CompositeScores and historical return data.
"""
from __future__ import annotations

import logging
import warnings
from datetime import datetime
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import structlog
from scipy import linalg
from sklearn.covariance import LedoitWolf

from apex.agents.portfolio.constraints import PortfolioConstraints
from apex.core.types import CompositeScore, TargetPortfolio

log = structlog.get_logger(__name__)

# Suppress PyPortfolioOpt verbose warnings in production
warnings.filterwarnings("ignore", category=UserWarning, module="pypfopt")


class OptimizationError(Exception):
    """Raised when all optimization methods fail."""


class PortfolioOptimizer:
    """
    Multi-method portfolio optimizer.

    Fallback chain:  black_litterman → risk_parity → equal_weight
    """

    # Black-Litterman constants
    _DELTA: float = 2.5       # risk aversion coefficient
    _TAU: float = 0.05        # scalar for uncertainty in prior (Idzorek default)
    _RF: float = 0.045        # risk-free rate (approx current as of 2025)

    # Risk parity
    _TARGET_VOL: float = 0.10  # annualized target volatility
    _TRADING_DAYS: int = 252

    def optimize(
        self,
        scores: dict[str, CompositeScore],
        returns_history: pd.DataFrame,   # columns = tickers, rows = daily returns
        current_weights: dict[str, float],
        constraints: PortfolioConstraints,
        method: str = "black_litterman",
    ) -> TargetPortfolio:
        """
        Compute target portfolio weights using the specified method.

        Automatically falls back to simpler methods if the primary fails.

        Args:
            scores:          CompositeScore per ticker
            returns_history: DataFrame of daily returns (up to 252 rows), columns = tickers
            current_weights: Current position weights (may be empty dict for new portfolio)
            constraints:     Hard portfolio constraints
            method:          Primary optimization method

        Returns:
            TargetPortfolio with weights, expected stats, and method used.
        """
        if not scores:
            log.warning("optimizer.no_scores", detail="Empty scores dict; returning empty portfolio")
            return TargetPortfolio(
                weights={},
                method="none",
                generated_at=datetime.utcnow(),
                confidence=0.0,
            )

        # Align scores and returns to common ticker set
        common_tickers = self._aligned_tickers(scores, returns_history)
        if len(common_tickers) < 2:
            log.warning(
                "optimizer.insufficient_tickers",
                common=len(common_tickers),
                scores=len(scores),
                returns_cols=len(returns_history.columns),
            )
            return self._equal_weight(scores, constraints)

        returns = returns_history[common_tickers].dropna(how="all").fillna(0.0)

        # Define fallback chain
        chain = self._build_fallback_chain(method)

        for attempt_method in chain:
            try:
                log.info("optimizer.attempting", method=attempt_method)
                result = self._run_method(
                    attempt_method, scores, returns, current_weights, constraints, common_tickers
                )
                log.info(
                    "optimizer.success",
                    method=attempt_method,
                    n_positions=len([w for w in result.weights.values() if w > 1e-6]),
                )
                return result
            except Exception as exc:
                log.warning(
                    "optimizer.method_failed",
                    method=attempt_method,
                    error=str(exc),
                    exc_info=True,
                )

        raise OptimizationError("All optimization methods exhausted — cannot build portfolio")

    # ------------------------------------------------------------------
    # Private: method dispatcher
    # ------------------------------------------------------------------

    def _build_fallback_chain(self, method: str) -> list[str]:
        all_methods = ["black_litterman", "risk_parity", "equal_weight"]
        if method not in all_methods:
            log.warning("optimizer.unknown_method", method=method, fallback="black_litterman")
            method = "black_litterman"
        idx = all_methods.index(method)
        return all_methods[idx:]

    def _run_method(
        self,
        method: str,
        scores: dict[str, CompositeScore],
        returns: pd.DataFrame,
        current_weights: dict[str, float],
        constraints: PortfolioConstraints,
        tickers: list[str],
    ) -> TargetPortfolio:
        if method == "black_litterman":
            return self._black_litterman(scores, returns, constraints, tickers)
        if method == "risk_parity":
            return self._risk_parity(scores, returns, constraints)
        if method == "equal_weight":
            return self._equal_weight(scores, constraints)
        raise ValueError(f"Unknown method: {method}")

    # ------------------------------------------------------------------
    # Method 1: Black-Litterman + MVO
    # ------------------------------------------------------------------

    def _black_litterman(
        self,
        scores: dict[str, CompositeScore],
        returns: pd.DataFrame,
        constraints: PortfolioConstraints,
        tickers: list[str],
    ) -> TargetPortfolio:
        """
        Black-Litterman with Ledoit-Wolf shrinkage covariance and PyPortfolioOpt MVO.
        """
        n = len(tickers)
        if n < 2:
            raise OptimizationError("Need at least 2 tickers for Black-Litterman")

        if len(returns) < 20:
            raise OptimizationError(
                f"Insufficient return history for BL: {len(returns)} rows (need ≥ 20)"
            )

        # ── Step 1: Covariance via Ledoit-Wolf shrinkage ──────────────
        ret_array = returns[tickers].values  # (T, N)
        lw = LedoitWolf()
        lw.fit(ret_array)
        sigma_daily = lw.covariance_          # (N, N)
        sigma = sigma_daily * self._TRADING_DAYS  # annualized

        # ── Step 2: Market cap equilibrium prior (equal weights proxy) ─
        # Use score-weighted market cap proxy: higher score → larger relative weight
        raw_scores = np.array([scores[t].composite for t in tickers], dtype=float)
        raw_scores = np.maximum(raw_scores, 1.0)  # avoid zero weights
        w_mkt = raw_scores / raw_scores.sum()  # N-vector

        pi = self._DELTA * sigma @ w_mkt  # N-vector: implied equilibrium returns

        # ── Step 3: Express views ──────────────────────────────────────
        view_tickers: list[str] = []
        view_returns: list[float] = []
        view_confidences: list[float] = []

        for i, ticker in enumerate(tickers):
            cs = scores[ticker]
            s = cs.composite
            conf = max(cs.confidence, 1e-4)

            if s > 60:
                # Outperform view
                view_tickers.append(ticker)
                view_returns.append((s - 50.0) / 100.0)
                view_confidences.append(conf)
            elif s < 40:
                # Underperform view
                view_tickers.append(ticker)
                view_returns.append(-(50.0 - s) / 100.0)
                view_confidences.append(conf)

        if not view_tickers:
            # No strong views → fall back to risk parity
            raise OptimizationError("No strong views found for Black-Litterman; falling back")

        k = len(view_tickers)
        # P: K×N picking matrix (absolute views, one ticker per view)
        P = np.zeros((k, n), dtype=float)
        Q = np.zeros(k, dtype=float)
        omega_diag = np.zeros(k, dtype=float)

        for row, ticker in enumerate(view_tickers):
            col = tickers.index(ticker)
            P[row, col] = 1.0
            Q[row] = view_returns[row]
            # Ω_kk = (1 - confidence) × P_k Σ P_k'  (Idzorek proportional)
            # Higher confidence → smaller uncertainty
            omega_diag[row] = (
                (1.0 - view_confidences[row]) * (P[row] @ sigma @ P[row])
            )
            omega_diag[row] = max(omega_diag[row], 1e-8)  # numerical safety

        Omega = np.diag(omega_diag)

        # ── Step 4: Black-Litterman posterior returns ──────────────────
        tau_sigma = self._TAU * sigma  # (N, N)
        tau_sigma_inv = linalg.inv(tau_sigma)  # (N, N)
        omega_inv = np.diag(1.0 / omega_diag)  # (K, K)

        # [(τΣ)⁻¹ + P'Ω⁻¹P]
        left_mat = tau_sigma_inv + P.T @ omega_inv @ P  # (N, N)
        # [(τΣ)⁻¹π + P'Ω⁻¹Q]
        right_vec = tau_sigma_inv @ pi + P.T @ omega_inv @ Q  # (N,)

        # μ_BL = left_mat⁻¹ × right_vec
        mu_bl = linalg.solve(left_mat, right_vec, assume_a="sym")  # (N,)

        # ── Step 5: MVO via PyPortfolioOpt ─────────────────────────────
        try:
            from pypfopt import EfficientFrontier, expected_returns as ppo_er, risk_models
        except ImportError as exc:
            raise OptimizationError(f"PyPortfolioOpt not installed: {exc}") from exc

        # Convert to pandas for PyPortfolioOpt
        mu_series = pd.Series(mu_bl, index=tickers)
        cov_df = pd.DataFrame(sigma, index=tickers, columns=tickers)

        ef = EfficientFrontier(
            expected_returns=mu_series,
            cov_matrix=cov_df,
            weight_bounds=(
                constraints.min_position_size,
                constraints.max_position_size,
            ),
        )

        # Add sector concentration constraint via stock→sector mapping if needed
        try:
            ef.max_sharpe(risk_free_rate=self._RF)
        except Exception:
            # max_sharpe can fail with certain return profiles; try min_volatility
            ef.min_volatility()

        cleaned = ef.clean_weights(cutoff=constraints.min_position_size, rounding=None)
        weights = {t: float(w) for t, w in cleaned.items() if float(w) > 1e-6}

        # Compute expected portfolio stats
        try:
            port_perf = ef.portfolio_performance(risk_free_rate=self._RF, verbose=False)
            exp_ret, exp_vol, sharpe = port_perf
        except Exception:
            exp_ret = exp_vol = sharpe = None

        return TargetPortfolio(
            weights=weights,
            method="black_litterman",
            expected_return=float(exp_ret) if exp_ret is not None else None,
            expected_volatility=float(exp_vol) if exp_vol is not None else None,
            expected_sharpe=float(sharpe) if sharpe is not None else None,
            generated_at=datetime.utcnow(),
            confidence=float(np.mean([scores[t].confidence for t in weights if t in scores])),
        )

    # ------------------------------------------------------------------
    # Method 2: Risk Parity
    # ------------------------------------------------------------------

    def _risk_parity(
        self,
        scores: dict[str, CompositeScore],
        returns: pd.DataFrame,
        constraints: PortfolioConstraints,
    ) -> TargetPortfolio:
        """
        Inverse-volatility risk parity, scaled to target portfolio volatility.

        σ_i = 21-day rolling annualized volatility (most recent window).
        w_i = (1/σ_i) / Σ(1/σ_j)
        Then rescale so portfolio vol ≈ target.
        """
        tickers = [t for t in returns.columns if t in scores]
        if not tickers:
            raise OptimizationError("No tickers with both returns and scores for risk parity")

        ret_sub = returns[tickers].copy()

        # 21-day rolling volatility: use last 21 rows
        window = min(21, len(ret_sub))
        recent = ret_sub.tail(window)

        # Annualized volatility per ticker
        vol = recent.std(ddof=1) * np.sqrt(self._TRADING_DAYS)  # pd.Series

        # Drop tickers with zero or NaN vol
        valid = vol[(vol > 0) & vol.notna()]
        if valid.empty:
            raise OptimizationError("All tickers have zero/NaN volatility in risk parity")

        inv_vol = 1.0 / valid
        raw_weights = inv_vol / inv_vol.sum()  # initial inverse-vol weights

        # Clip to position constraints
        raw_weights = raw_weights.clip(
            lower=constraints.min_position_size,
            upper=constraints.max_position_size,
        )
        raw_weights = raw_weights / raw_weights.sum()

        # Scale to target volatility
        # Portfolio vol (simplified): √(w' Σ w)
        valid_tickers = valid.index.tolist()
        ret_valid = ret_sub[valid_tickers].tail(self._TRADING_DAYS).fillna(0.0)
        if len(ret_valid) >= 5:
            cov_daily = ret_valid.cov().values
            w_arr = raw_weights[valid_tickers].values
            port_var = w_arr @ cov_daily @ w_arr * self._TRADING_DAYS
            port_vol = np.sqrt(max(port_var, 1e-12))
            scale = min(self._TARGET_VOL / port_vol, 1.0)  # don't lever up
        else:
            scale = 1.0

        scaled = raw_weights * scale
        # After scaling, normalize to sum = (1 - min_cash) approximately
        scaled = scaled / scaled.sum() * (1.0 - constraints.min_cash)

        weights = {t: float(w) for t, w in scaled.items() if w > constraints.min_position_size}

        return TargetPortfolio(
            weights=weights,
            method="risk_parity",
            expected_return=None,
            expected_volatility=float(port_vol) if len(ret_valid) >= 5 else None,
            expected_sharpe=None,
            generated_at=datetime.utcnow(),
            confidence=0.6,
        )

    # ------------------------------------------------------------------
    # Method 3: Equal Weight
    # ------------------------------------------------------------------

    def _equal_weight(
        self,
        scores: dict[str, CompositeScore],
        constraints: PortfolioConstraints,
    ) -> TargetPortfolio:
        """
        Equal-weight allocation for all tickers with composite score > 50.
        """
        eligible = [t for t, cs in scores.items() if cs.composite > 50.0]
        if not eligible:
            # Relax threshold — use all tickers with positive scores
            eligible = [t for t, cs in scores.items() if cs.composite > 0]
        if not eligible:
            return TargetPortfolio(
                weights={},
                method="equal_weight",
                generated_at=datetime.utcnow(),
                confidence=0.0,
            )

        n = len(eligible)
        raw_w = 1.0 / n

        # Apply position size constraints
        capped_w = min(raw_w, constraints.max_position_size)
        floored_w = max(capped_w, constraints.min_position_size)

        weights = {t: floored_w for t in eligible}
        # Re-normalize to (1 - min_cash)
        total = sum(weights.values())
        target_total = 1.0 - constraints.min_cash
        if total > 0:
            weights = {t: w / total * target_total for t, w in weights.items()}

        # Drop positions below floor after normalization
        weights = {t: w for t, w in weights.items() if w >= constraints.min_position_size}

        return TargetPortfolio(
            weights=weights,
            method="equal_weight",
            expected_return=None,
            expected_volatility=None,
            expected_sharpe=None,
            generated_at=datetime.utcnow(),
            confidence=0.5,
        )

    # ------------------------------------------------------------------
    # Utility helpers
    # ------------------------------------------------------------------

    def _aligned_tickers(
        self,
        scores: dict[str, CompositeScore],
        returns_history: pd.DataFrame,
    ) -> list[str]:
        """Return tickers present in both scores dict and returns columns."""
        score_set = set(scores.keys())
        return_set = set(returns_history.columns.tolist())
        common = sorted(score_set & return_set)
        log.debug(
            "optimizer.ticker_alignment",
            score_tickers=len(score_set),
            return_tickers=len(return_set),
            common=len(common),
        )
        return common
