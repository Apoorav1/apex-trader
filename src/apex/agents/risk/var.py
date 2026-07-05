"""
APEX VaR (Value at Risk) Engine

Provides three complementary risk measures:
  - Historical simulation VaR
  - Parametric (delta-normal) VaR
  - Expected Shortfall (CVaR)
  - Portfolio-level VaR from constituent weights + return series

All VaR figures are returned as positive numbers representing the
maximum expected loss at the given confidence level.

Sign convention:
  returns  → negative = loss, positive = gain
  VaR/ES   → positive = loss magnitude

Example:
  historical_var(returns, 0.99) → 0.025 means "99% confident
  daily loss will not exceed 2.5% of portfolio value"
"""
from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
import pandas as pd
import structlog
from scipy import stats as scipy_stats

log = structlog.get_logger(__name__)

_TRADING_DAYS = 252


class VaREngine:
    """
    Value at Risk computation engine.

    All methods are stateless and can be called independently.
    Missing data (NaN) is handled gracefully; insufficient data
    raises ValueError with a descriptive message.
    """

    # ------------------------------------------------------------------
    # 1. Historical Simulation VaR
    # ------------------------------------------------------------------

    def historical_var(
        self,
        portfolio_returns: pd.Series,
        confidence: float = 0.99,
        window: int = 252,
    ) -> float:
        """
        Historical simulation VaR.

        Sorts the last `window` daily returns and takes the quantile
        corresponding to the loss tail.

        Args:
            portfolio_returns: Daily return series (negative = loss)
            confidence:        Confidence level, e.g. 0.99 for 99% VaR
            window:            Number of most-recent observations to use

        Returns:
            VaR as a positive float (maximum expected daily loss)

        Raises:
            ValueError: If insufficient non-NaN observations
        """
        self._validate_confidence(confidence)
        rets = self._clean_series(portfolio_returns, window, min_obs=10)

        # VaR is the negative of the (1-confidence) quantile of returns
        # e.g. 99% VaR → 1st percentile of return distribution → negate for loss
        var_level = 1.0 - confidence
        quantile_value = float(np.percentile(rets, var_level * 100))
        var = -quantile_value  # flip sign: loss is positive

        log.debug(
            "var.historical",
            confidence=confidence,
            window=len(rets),
            var=round(var, 6),
        )
        return max(var, 0.0)  # VaR is non-negative by definition

    # ------------------------------------------------------------------
    # 2. Parametric (Delta-Normal) VaR
    # ------------------------------------------------------------------

    def parametric_var(
        self,
        portfolio_returns: pd.Series,
        confidence: float = 0.99,
    ) -> float:
        """
        Delta-normal (Gaussian) VaR.

        Assumes returns are normally distributed. Uses sample mean and
        standard deviation from the full provided series.

        Args:
            portfolio_returns: Daily return series
            confidence:        Confidence level (e.g. 0.99)

        Returns:
            VaR as a positive float
        """
        self._validate_confidence(confidence)
        rets = self._clean_series(portfolio_returns, window=len(portfolio_returns), min_obs=10)

        mu = float(np.mean(rets))
        sigma = float(np.std(rets, ddof=1))

        if sigma <= 0:
            log.warning("var.parametric_zero_sigma", n_obs=len(rets))
            return 0.0

        # z-score for loss tail: e.g. 99% → z = 2.326
        z = scipy_stats.norm.ppf(1.0 - confidence)
        var = -(mu + z * sigma)  # positive = loss

        log.debug(
            "var.parametric",
            confidence=confidence,
            mu=round(mu, 6),
            sigma=round(sigma, 6),
            z=round(z, 4),
            var=round(var, 6),
        )
        return max(var, 0.0)

    # ------------------------------------------------------------------
    # 3. Expected Shortfall (CVaR)
    # ------------------------------------------------------------------

    def expected_shortfall(
        self,
        portfolio_returns: pd.Series,
        confidence: float = 0.95,
        window: int = 252,
    ) -> float:
        """
        Expected Shortfall (CVaR) — the mean of losses beyond the VaR.

        More conservative than VaR; answers "given that we breached VaR,
        what is the average loss?"

        Args:
            portfolio_returns: Daily return series
            confidence:        Confidence level (e.g. 0.95)
            window:            Number of most-recent observations to use

        Returns:
            ES as a positive float
        """
        self._validate_confidence(confidence)
        rets = self._clean_series(portfolio_returns, window, min_obs=10)

        var_level = 1.0 - confidence
        cutoff = np.percentile(rets, var_level * 100)

        # Tail losses: returns worse than the VaR cutoff
        tail_losses = rets[rets <= cutoff]

        if len(tail_losses) == 0:
            # Edge case: all returns above cutoff (can happen with very short series)
            log.warning("var.es_empty_tail", confidence=confidence, n_obs=len(rets))
            return max(-float(cutoff), 0.0)

        es = -float(tail_losses.mean())  # negate: ES is a positive loss

        log.debug(
            "var.expected_shortfall",
            confidence=confidence,
            n_tail=len(tail_losses),
            es=round(es, 6),
        )
        return max(es, 0.0)

    # ------------------------------------------------------------------
    # 4. Portfolio VaR from weights + individual return series
    # ------------------------------------------------------------------

    def portfolio_var(
        self,
        weights: dict[str, float],
        returns_df: pd.DataFrame,
        confidence: float = 0.99,
        method: Literal["historical", "parametric"] = "historical",
    ) -> float:
        """
        Compute portfolio-level VaR from position weights and return series.

        Constructs portfolio daily returns as Σ w_i × r_i(t),
        then applies the chosen VaR method.

        Args:
            weights:    Portfolio weights dict (ticker → weight)
            returns_df: DataFrame of daily returns, columns = tickers
            confidence: VaR confidence level
            method:     "historical" or "parametric"

        Returns:
            Portfolio VaR as a positive float (max daily loss at confidence)

        Raises:
            ValueError: If no overlap between weights and return columns,
                        or insufficient data.
        """
        if not weights:
            log.warning("var.portfolio_empty_weights")
            return 0.0

        if returns_df.empty:
            log.warning("var.portfolio_empty_returns")
            return 0.0

        # Align weights to available return columns
        common_tickers = [t for t in weights if t in returns_df.columns]
        if not common_tickers:
            log.warning(
                "var.portfolio_no_overlap",
                weight_tickers=list(weights.keys())[:5],
                return_tickers=returns_df.columns.tolist()[:5],
            )
            return 0.0

        # Renormalize weights to available tickers
        sub_weights = {t: weights[t] for t in common_tickers}
        total_w = sum(sub_weights.values())
        if total_w <= 0:
            return 0.0
        sub_weights = {t: w / total_w for t, w in sub_weights.items()}

        # Compute portfolio daily returns
        ret_sub = returns_df[common_tickers].fillna(0.0)
        weight_arr = np.array([sub_weights[t] for t in common_tickers])
        port_returns = (ret_sub.values @ weight_arr)  # shape (T,)
        port_series = pd.Series(port_returns, index=ret_sub.index)

        if method == "parametric":
            return self.parametric_var(port_series, confidence=confidence)
        else:
            return self.historical_var(port_series, confidence=confidence, window=len(port_series))

    # ------------------------------------------------------------------
    # Convenience: compute VaR at multiple confidence levels
    # ------------------------------------------------------------------

    def compute_all(
        self,
        portfolio_returns: pd.Series,
        window: int = 252,
    ) -> dict[str, float]:
        """
        Compute a full set of risk metrics in one call.

        Returns:
            dict with keys: var_95_hist, var_99_hist, var_95_param, var_99_param,
                            es_95, es_99
        """
        rets = portfolio_returns.dropna()
        if len(rets) < 10:
            log.warning("var.compute_all_insufficient_data", n=len(rets))
            return {k: 0.0 for k in (
                "var_95_hist", "var_99_hist", "var_95_param", "var_99_param", "es_95", "es_99"
            )}

        return {
            "var_95_hist":  self.historical_var(rets, confidence=0.95, window=window),
            "var_99_hist":  self.historical_var(rets, confidence=0.99, window=window),
            "var_95_param": self.parametric_var(rets, confidence=0.95),
            "var_99_param": self.parametric_var(rets, confidence=0.99),
            "es_95":        self.expected_shortfall(rets, confidence=0.95, window=window),
            "es_99":        self.expected_shortfall(rets, confidence=0.99, window=window),
        }

    # ------------------------------------------------------------------
    # Beta computation (helper used by RiskAgent)
    # ------------------------------------------------------------------

    def compute_betas(
        self,
        weights: dict[str, float],
        returns_df: pd.DataFrame,
        benchmark_ticker: str = "SPY",
    ) -> dict[str, float]:
        """
        Compute beta of each ticker vs a benchmark using OLS regression.

        Args:
            weights:          Ticker → weight (used to determine which tickers to process)
            returns_df:       DataFrame of daily returns (columns = tickers, may include benchmark)
            benchmark_ticker: Column name of the benchmark (default "SPY")

        Returns:
            dict of ticker → beta. Defaults to 1.0 if benchmark not available.
        """
        if benchmark_ticker not in returns_df.columns:
            log.warning(
                "var.betas_no_benchmark",
                benchmark=benchmark_ticker,
                available_cols=returns_df.columns.tolist()[:10],
            )
            return {t: 1.0 for t in weights}

        bench_rets = returns_df[benchmark_ticker].dropna()
        betas: dict[str, float] = {}

        for ticker in weights:
            if ticker not in returns_df.columns or ticker == benchmark_ticker:
                betas[ticker] = 1.0
                continue

            ticker_rets = returns_df[ticker].dropna()
            # Align on common index
            common_idx = bench_rets.index.intersection(ticker_rets.index)
            if len(common_idx) < 20:
                betas[ticker] = 1.0
                continue

            y = ticker_rets.loc[common_idx].values
            x = bench_rets.loc[common_idx].values

            # OLS: β = Cov(y, x) / Var(x)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cov_matrix = np.cov(y, x)
                var_x = cov_matrix[1, 1]
                cov_xy = cov_matrix[0, 1]
                beta = cov_xy / var_x if var_x > 0 else 1.0

            betas[ticker] = float(np.clip(beta, -5.0, 10.0))  # bound extremes

        return betas

    def compute_portfolio_beta(
        self,
        weights: dict[str, float],
        betas: dict[str, float],
    ) -> float:
        """Weighted average portfolio beta: Σ w_i × β_i"""
        if not weights:
            return 1.0
        total = sum(weights.values())
        if total <= 0:
            return 1.0
        beta = sum(
            (w / total) * betas.get(t, 1.0)
            for t, w in weights.items()
        )
        return float(beta)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _validate_confidence(self, confidence: float) -> None:
        if not 0.5 < confidence < 1.0:
            raise ValueError(
                f"Confidence must be in (0.5, 1.0), got {confidence}"
            )

    def _clean_series(
        self,
        series: pd.Series,
        window: int,
        min_obs: int = 10,
    ) -> np.ndarray:
        """
        Validate and clean a return series.

        Returns:
            NumPy array of the last `window` non-NaN returns.

        Raises:
            ValueError: If fewer than min_obs observations after cleaning.
        """
        clean = series.dropna()
        if len(clean) < min_obs:
            raise ValueError(
                f"Insufficient observations for VaR: {len(clean)} (need ≥ {min_obs})"
            )
        # Use the most recent `window` observations
        return clean.tail(window).values.astype(float)
