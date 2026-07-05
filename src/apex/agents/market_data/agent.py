"""
MarketDataAgent — single source of truth for all market data.

No other agent calls data providers directly.
Fetches, caches, validates, and assembles the MarketDataSnapshot
that all downstream agents consume.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from typing import Any

import pandas as pd
import structlog

from apex.core.agent import AgentState, BaseAgent
from apex.core.events import DataQualityAlertEvent, DataReadyEvent
from apex.core.types import (
    FundamentalsData,
    MacroData,
    MarketDataSnapshot,
)

log = structlog.get_logger(__name__)

# Minimum data quality threshold to include a ticker
MIN_DATA_QUALITY = 0.5


class MarketDataAgent(BaseAgent):
    """
    Fetches all market data for the current cycle.

    Data is assembled into a MarketDataSnapshot and published
    via DataReadyEvent. All subsequent agents consume from this snapshot.
    """

    name = "market_data_agent"
    description = "Fetches and validates all market data for each cycle."

    def __init__(self, router: Any | None = None, universe: list[str] | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._router = router          # DataRouter injected at startup
        self._universe = universe or []

    async def setup(self) -> None:
        pass

    async def run(self, state: AgentState) -> AgentState:
        """
        1. Get current universe
        2. Fetch OHLCV for all tickers (with fallback)
        3. Fetch fundamentals (cached, refresh if stale)
        4. Fetch macro data
        5. Fetch news + compute sentiment
        6. Validate data quality
        7. Assemble MarketDataSnapshot
        8. Publish DataReadyEvent
        """
        start = self._begin_run(state.correlation_id)

        try:
            universe = self._universe
            if not universe:
                state.add_error(self.name, "Empty universe — cannot fetch data.")
                self._end_run(start, state.correlation_id)
                return state

            log.info("market_data_agent.fetch_start", universe_size=len(universe))

            now = datetime.utcnow()
            end_date = now.date()
            start_date = (now - timedelta(days=380)).date()  # 15 months for momentum

            # Fetch data concurrently (cap at 10 concurrent to avoid rate limits)
            ohlcv: dict[str, pd.DataFrame] = {}
            fundamentals: dict[str, FundamentalsData] = {}
            stale_tickers: list[str] = []
            data_quality: dict[str, float] = {}

            # Fetch OHLCV in batches
            batch_size = 10
            for i in range(0, len(universe), batch_size):
                batch = universe[i:i + batch_size]
                tasks = []
                for ticker in batch:
                    tasks.append(self._fetch_ohlcv_safe(ticker, start_date, end_date))
                results = await asyncio.gather(*tasks)
                for ticker, df in zip(batch, results):
                    if df is not None and not df.empty:
                        ohlcv[ticker] = df
                        quality = self._compute_data_quality(df, ticker)
                        data_quality[ticker] = quality
                        if quality < MIN_DATA_QUALITY:
                            stale_tickers.append(ticker)
                    else:
                        stale_tickers.append(ticker)
                        data_quality[ticker] = 0.0

            # Fetch fundamentals (less urgent, can be stale by a few days)
            fund_tasks = [
                self._fetch_fundamentals_safe(ticker)
                for ticker in universe[:50]  # limit to top 50 to control API calls
            ]
            fund_results = await asyncio.gather(*fund_tasks)
            for ticker, fund in zip(universe[:50], fund_results):
                if fund is not None:
                    fundamentals[ticker] = fund

            # Fetch macro data
            macro = await self._fetch_macro_safe()

            # Fetch news + analyst estimates + insider data + market-wide news
            # All run concurrently; share the same top-30 high-quality tickers.
            news_tickers = [t for t in universe if data_quality.get(t, 0) > 0.7][:30]

            (
                news_results,
                analyst_results,
                insider_results,
                market_news_result,
            ) = await asyncio.gather(
                asyncio.gather(*[self._fetch_news_safe(t) for t in news_tickers]),
                self._fetch_analyst_estimates_bulk_safe(news_tickers),
                self._fetch_insider_bulk_safe(news_tickers),
                self._fetch_market_news_safe(),
            )

            news = {ticker: items for ticker, items in zip(news_tickers, news_results)}

            # Compute sentiment scores from news
            sentiment_scores = {
                ticker: self._compute_sentiment(items)
                for ticker, items in news.items()
            }

            # Identify valid tickers (drop stale ones with 0 quality)
            valid_universe = [
                t for t in universe
                if data_quality.get(t, 0) >= MIN_DATA_QUALITY
            ]

            # Alert on data quality issues
            low_quality = [t for t in universe if data_quality.get(t, 0) < MIN_DATA_QUALITY]
            if low_quality:
                await self.bus.publish(
                    DataQualityAlertEvent(
                        source_agent=self.name,
                        correlation_id=state.correlation_id,
                        affected_tickers=low_quality,
                        quality_scores={t: data_quality[t] for t in low_quality},
                        action_taken="excluded_from_cycle",
                    )
                )

            avg_quality = (
                sum(data_quality.values()) / len(data_quality)
                if data_quality else 0.0
            )

            # Assemble snapshot
            snapshot = MarketDataSnapshot(
                as_of=datetime.utcnow(),
                universe=valid_universe,
                ohlcv=ohlcv,
                fundamentals=fundamentals,
                macro=macro,
                news=news,
                analyst_estimates=analyst_results,
                insider_activity=insider_results,
                market_news=market_news_result,
                sentiment_scores=sentiment_scores,
                data_quality=data_quality,
                stale_tickers=stale_tickers,
            )

            state.market_snapshot = snapshot

            await self.bus.publish(
                DataReadyEvent(
                    source_agent=self.name,
                    correlation_id=state.correlation_id,
                    snapshot=snapshot,
                    universe_size=len(valid_universe),
                    data_quality_avg=avg_quality,
                    stale_tickers_count=len(stale_tickers),
                )
            )

            log.info(
                "market_data_agent.complete",
                valid_tickers=len(valid_universe),
                stale_tickers=len(stale_tickers),
                avg_quality=round(avg_quality, 3),
                has_macro=macro is not None,
                news_tickers=len(news),
                analyst_tickers=len(analyst_results),
                insider_tickers=len(insider_results),
                market_news_items=len(market_news_result),
            )

        except Exception as exc:
            self._record_error(str(exc))
            state.add_error(self.name, str(exc))
            log.exception("market_data_agent.unexpected_error")

        self._end_run(start, state.correlation_id)
        return state

    async def _fetch_ohlcv_safe(
        self, ticker: str, start: Any, end: Any
    ) -> pd.DataFrame | None:
        """Fetch OHLCV with error handling."""
        if self._router is None:
            return self._mock_ohlcv(ticker)
        try:
            from apex.core.types import Interval
            return await self._router.fetch_ohlcv(ticker, start, end, Interval.DAILY)
        except Exception as exc:
            log.warning("market_data_agent.ohlcv_failed", ticker=ticker, error=str(exc))
            return None

    async def _fetch_fundamentals_safe(self, ticker: str) -> FundamentalsData | None:
        if self._router is None:
            return None
        try:
            return await self._router.fetch_fundamentals(ticker)
        except Exception as exc:
            log.warning("market_data_agent.fund_failed", ticker=ticker, error=str(exc))
            return None

    async def _fetch_macro_safe(self) -> MacroData | None:
        if self._router is None:
            return None
        try:
            return await self._router.fetch_macro()
        except Exception as exc:
            log.warning("market_data_agent.macro_failed", error=str(exc))
            return None

    async def _fetch_news_safe(self, ticker: str) -> list:
        if self._router is None:
            return []
        try:
            return await self._router.fetch_news(ticker, days_back=3)
        except Exception:
            return []

    async def _fetch_analyst_estimates_bulk_safe(
        self, tickers: list[str]
    ) -> dict:
        """Fetch analyst estimates for multiple tickers; returns {} on failure."""
        if self._router is None:
            return {}
        try:
            return await self._router.fetch_analyst_estimates_bulk(tickers)
        except Exception as exc:
            log.warning("market_data_agent.analyst_bulk_failed", error=str(exc))
            return {}

    async def _fetch_insider_bulk_safe(
        self, tickers: list[str]
    ) -> dict:
        """Fetch insider transactions for multiple tickers; returns {} on failure."""
        if self._router is None:
            return {}
        try:
            return await self._router.fetch_insider_bulk(tickers)
        except Exception as exc:
            log.warning("market_data_agent.insider_bulk_failed", error=str(exc))
            return {}

    async def _fetch_market_news_safe(self) -> list:
        """Fetch market-wide general news; returns [] on failure."""
        if self._router is None:
            return []
        try:
            return await self._router.fetch_market_news(category="general")
        except Exception as exc:
            log.warning("market_data_agent.market_news_failed", error=str(exc))
            return []

    def _compute_data_quality(self, df: pd.DataFrame, ticker: str) -> float:
        """Score data quality 0.0–1.0 based on completeness and freshness."""
        if df.empty:
            return 0.0

        issues = 0
        total_checks = 5

        # Check 1: Minimum rows (need 252 for momentum)
        if len(df) < 21:
            issues += 2  # critical
        elif len(df) < 63:
            issues += 1

        # Check 2: No all-NaN columns
        if df[["open", "high", "low", "close", "volume"]].isnull().all().any():
            issues += 1

        # Check 3: Freshness — last bar within 5 trading days
        last_date = df.index[-1]
        if hasattr(last_date, "date"):
            last_date = last_date.date()
        from datetime import date
        days_stale = (date.today() - last_date).days if hasattr(last_date, "days") else 0
        if days_stale > 5:
            issues += 1

        # Check 4: No zero prices
        if (df["close"] == 0).any():
            issues += 1

        return max(0.0, 1.0 - (issues / total_checks))

    def _compute_sentiment(self, news_items: list) -> float:
        """Average sentiment score across news items."""
        if not news_items:
            return 0.0
        scores = [n.sentiment_score for n in news_items if hasattr(n, "sentiment_score")]
        return sum(scores) / len(scores) if scores else 0.0

    def _mock_ohlcv(self, ticker: str) -> pd.DataFrame:
        """Return mock OHLCV for testing without a real data router."""
        import numpy as np
        dates = pd.date_range(end=datetime.utcnow(), periods=300, freq="B")
        np.random.seed(hash(ticker) % 2**32)
        close = 100 * np.cumprod(1 + np.random.randn(300) * 0.015)
        return pd.DataFrame({
            "open": close * (1 + np.random.randn(300) * 0.002),
            "high": close * (1 + abs(np.random.randn(300)) * 0.005),
            "low": close * (1 - abs(np.random.randn(300)) * 0.005),
            "close": close,
            "volume": np.random.randint(1_000_000, 10_000_000, 300).astype(float),
        }, index=dates)
