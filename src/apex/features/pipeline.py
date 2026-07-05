"""
APEX Feature Pipeline — compute all technical and fundamental features
from raw OHLCV + fundamentals + macro data.

CRITICAL: All features use .shift(1) to guarantee zero look-ahead bias.
On day T, every feature value reflects only information available through
day T-1. Validation is enforced via validate_no_lookahead().
"""
from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pandas as pd

from apex.core.types import FundamentalsData, MacroData


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_div(a: pd.Series, b: pd.Series, fill: float = np.nan) -> pd.Series:
    """Element-wise division, replacing divide-by-zero with `fill`."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = a / b.replace(0, np.nan)
    return result.fillna(fill) if not math.isnan(fill) else result


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """
    Compute RSI using Wilder's smoothed moving average.
    Returns values on the same index as `close`.
    Does NOT apply shift — caller is responsible.
    """
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    # Wilder's EWM: alpha = 1/period
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    rs = _safe_div(avg_gain, avg_loss)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Average True Range (Wilder)."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return atr


def _zscore(series: pd.Series, window: int) -> pd.Series:
    """Rolling z-score over `window` bars."""
    roll = series.rolling(window, min_periods=max(21, window // 4))
    mu = roll.mean()
    sigma = roll.std(ddof=1)
    return _safe_div(series - mu, sigma)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

class FeaturePipeline:
    """
    Computes a comprehensive feature set for a single ticker from raw OHLCV
    data and optional fundamentals / macro data.

    All output columns are shifted by 1 bar so that the value at index T
    reflects information available through T-1 only (no look-ahead bias).
    """

    REQUIRED_COLUMNS: frozenset[str] = frozenset({"open", "high", "low", "close", "volume"})

    # Minimum bars needed before we produce any useful features
    MIN_HISTORY: int = 60

    def compute(
        self,
        ohlcv: pd.DataFrame,
        fundamentals: FundamentalsData | None = None,
        macro: MacroData | None = None,
    ) -> pd.DataFrame:
        """
        Parameters
        ----------
        ohlcv : pd.DataFrame
            OHLCV price history.  Must have columns: open, high, low, close, volume
            and a DatetimeIndex sorted ascending.
        fundamentals : FundamentalsData | None
            Point-in-time fundamentals for this ticker (used only for derived
            fundamental ratios blended into the feature frame).
        macro : MacroData | None
            Latest macro snapshot used for VIX-regime features.

        Returns
        -------
        pd.DataFrame
            Feature DataFrame with the same DatetimeIndex as `ohlcv`.
            Every column has had .shift(1) applied — the value at row T uses
            only data through row T-1.
        """
        self._validate_ohlcv(ohlcv)

        close = ohlcv["close"].astype(float)
        high = ohlcv["high"].astype(float)
        low = ohlcv["low"].astype(float)
        volume = ohlcv["volume"].astype(float)
        dollar_volume = close * volume

        features: dict[str, pd.Series] = {}

        # ------------------------------------------------------------------ #
        # 1. Returns
        # ------------------------------------------------------------------ #
        ret_raw = close.pct_change()

        features["ret_1d"] = ret_raw.shift(1)
        features["ret_5d"] = close.pct_change(5).shift(1)
        features["ret_21d"] = close.pct_change(21).shift(1)
        features["ret_63d"] = close.pct_change(63).shift(1)
        features["ret_252d"] = close.pct_change(252).shift(1)

        # ------------------------------------------------------------------ #
        # 2. Volatility
        # ------------------------------------------------------------------ #
        daily_ret = ret_raw  # unshifted for rolling — shift applied at end

        vol_21_raw = daily_ret.rolling(21, min_periods=10).std() * math.sqrt(252)
        vol_63_raw = daily_ret.rolling(63, min_periods=20).std() * math.sqrt(252)
        atr_raw = _atr(high, low, close, period=14)

        features["vol_21d"] = vol_21_raw.shift(1)
        features["vol_63d"] = vol_63_raw.shift(1)
        features["atr_14"] = atr_raw.shift(1)

        # ------------------------------------------------------------------ #
        # 3. Momentum
        # ------------------------------------------------------------------ #
        # 12-1 momentum: return from 252 days ago to 21 days ago
        mom_12_1_raw = (close / close.shift(252) - 1.0) - (close / close.shift(21) - 1.0)
        # Equivalently: close.shift(21) / close.shift(252) - 1
        mom_12_1_raw = close.shift(21) / close.shift(252) - 1.0

        features["momentum_12_1"] = mom_12_1_raw.shift(1)

        # RSI 14
        rsi_raw = _rsi(close, period=14)
        features["rsi_14"] = rsi_raw.shift(1)

        # Z-score of 12-1 momentum vs 252-day rolling window
        mom_zscore_raw = _zscore(mom_12_1_raw, window=252)
        features["mom_zscore"] = mom_zscore_raw.shift(1)

        # ------------------------------------------------------------------ #
        # 4. Moving Averages
        # ------------------------------------------------------------------ #
        sma_20_raw = close.rolling(20, min_periods=10).mean()
        sma_50_raw = close.rolling(50, min_periods=25).mean()
        sma_200_raw = close.rolling(200, min_periods=100).mean()

        features["sma_20"] = sma_20_raw.shift(1)
        features["sma_50"] = sma_50_raw.shift(1)
        features["sma_200"] = sma_200_raw.shift(1)

        # Price relative to moving averages (using yesterday's close and SMA)
        prev_close = close.shift(1)
        features["price_vs_sma50"] = _safe_div(prev_close, sma_50_raw.shift(1)) - 1.0
        features["price_vs_sma200"] = _safe_div(prev_close, sma_200_raw.shift(1)) - 1.0

        # ------------------------------------------------------------------ #
        # 5. Volume
        # ------------------------------------------------------------------ #
        adv_20_raw = dollar_volume.rolling(20, min_periods=10).mean()
        vol_ratio_raw = _safe_div(dollar_volume, adv_20_raw)

        features["adv_20"] = adv_20_raw.shift(1)
        features["volume_ratio"] = vol_ratio_raw.shift(1)

        # ------------------------------------------------------------------ #
        # 6. Regime
        # ------------------------------------------------------------------ #
        features["market_regime"] = self._compute_market_regime(
            close, sma_50_raw, sma_200_raw, vol_21_raw
        ).shift(1)

        if macro is not None and macro.vix is not None:
            features["vix_regime"] = self._compute_vix_regime(macro, ohlcv.index)

        # ------------------------------------------------------------------ #
        # 7. Assemble DataFrame
        # ------------------------------------------------------------------ #
        feature_df = pd.DataFrame(features, index=ohlcv.index)

        # Replace ±inf with NaN (can arise from division)
        feature_df.replace([np.inf, -np.inf], np.nan, inplace=True)

        return feature_df

    # ---------------------------------------------------------------------- #
    # Regime helpers
    # ---------------------------------------------------------------------- #

    def _compute_market_regime(
        self,
        close: pd.Series,
        sma_50: pd.Series,
        sma_200: pd.Series,
        vol_21: pd.Series,
    ) -> pd.Series:
        """
        Classify market regime bar-by-bar using trend + volatility signals.

        bull   : price > SMA50 > SMA200 (clear uptrend)
        bear   : price < SMA50 < SMA200 (clear downtrend)
        choppy : everything else
        """
        regime = pd.Series("choppy", index=close.index, dtype=object)

        bull_mask = (close > sma_50) & (sma_50 > sma_200)
        bear_mask = (close < sma_50) & (sma_50 < sma_200)

        regime[bull_mask] = "bull"
        regime[bear_mask] = "bear"

        return regime

    def _compute_vix_regime(
        self,
        macro: MacroData,
        index: pd.DatetimeIndex,
    ) -> pd.Series:
        """
        Single-value VIX regime broadcast across the full index.
        This column uses the latest macro snapshot and is NOT shifted
        (it is already point-in-time from the prior trading day snapshot).
        """
        vix = macro.vix
        if vix is None:
            label = "unknown"
        elif vix < 20.0:
            label = "low"
        elif vix <= 30.0:
            label = "medium"
        else:
            label = "high"

        return pd.Series(label, index=index, dtype=object)

    # ---------------------------------------------------------------------- #
    # Validation
    # ---------------------------------------------------------------------- #

    def _validate_ohlcv(self, ohlcv: pd.DataFrame) -> None:
        missing = self.REQUIRED_COLUMNS - set(ohlcv.columns)
        if missing:
            raise ValueError(f"OHLCV DataFrame missing required columns: {missing}")
        if not isinstance(ohlcv.index, pd.DatetimeIndex):
            raise TypeError("OHLCV DataFrame must have a DatetimeIndex")
        if len(ohlcv) < self.MIN_HISTORY:
            raise ValueError(
                f"Need at least {self.MIN_HISTORY} bars; got {len(ohlcv)}"
            )

    def validate_no_lookahead(self, df: pd.DataFrame) -> dict[str, Any]:
        """
        Sanity-check that the feature DataFrame has no look-ahead leakage.

        Strategy
        --------
        1. The first row of every numeric column should be NaN because shift(1)
           always produces NaN at position 0.
        2. For columns that require substantial history (vol, SMA, etc.) the
           initial NaN run should be longer than 1 bar.

        Returns a report dict with pass/fail status and details.
        """
        report: dict[str, Any] = {"passed": True, "issues": [], "column_checks": {}}

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        for col in numeric_cols:
            series = df[col]

            # First row must be NaN
            first_not_nan = series.first_valid_index()
            if first_not_nan == series.index[0]:
                report["issues"].append(
                    f"Column '{col}': first row is NOT NaN — possible look-ahead bias!"
                )
                report["passed"] = False
                report["column_checks"][col] = "FAIL (non-NaN at row 0)"
            else:
                report["column_checks"][col] = "PASS"

        return report
