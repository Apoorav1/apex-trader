"""
ResearchAgent — AI-powered investment thesis generation and maintenance.

Uses Claude (primary) or local Llama3 (fallback) to generate and update
investment theses for every universe member.

Each thesis is:
- Stored in PostgreSQL (structured) + ChromaDB (vector)
- Versioned (each update increments version)
- Linked to the prompt hash for reproducibility
- Triggered on: daily score update, earnings, SEC filings, major news
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any

import structlog

from apex.agents.research.prompts import investment_thesis_prompt, market_regime_prompt
from apex.core.agent import AgentState, BaseAgent
from apex.core.events import MaterialEventDetectedEvent, ThesesUpdatedEvent
from apex.core.types import (
    InvestmentThesis,
    MarketDataSnapshot,
    MarketRegime,
    Recommendation,
)

log = structlog.get_logger(__name__)

# Map regime string from LLM to enum
_REGIME_MAP: dict[str, MarketRegime] = {
    "risk_on_bull": MarketRegime.RISK_ON_BULL,
    "risk_off_bear": MarketRegime.RISK_OFF_BEAR,
    "high_volatility": MarketRegime.HIGH_VOLATILITY,
    "low_volatility": MarketRegime.LOW_VOLATILITY,
    "stagflation": MarketRegime.STAGFLATION,
    "recovery": MarketRegime.RECOVERY,
}

_REC_MAP: dict[str, Recommendation] = {
    "strong_buy": Recommendation.STRONG_BUY,
    "buy": Recommendation.BUY,
    "hold": Recommendation.HOLD,
    "sell": Recommendation.SELL,
    "strong_sell": Recommendation.STRONG_SELL,
}


class ResearchAgent(BaseAgent):
    """
    Generates and maintains investment theses using LLM reasoning.

    Priority order for thesis refreshes:
    1. Tickers with material events (earnings, filings, major news)
    2. Portfolio holdings (refresh weekly)
    3. High-score tickers not recently researched
    4. Full universe scan (low priority, spread over days)
    """

    name = "research_agent"
    description = "AI-powered investment thesis generation and maintenance."

    # Tickers to skip thesis generation for (very large universe sweep)
    _thesis_cache: dict[str, InvestmentThesis] = {}
    _regime_cache: MarketRegime | None = None
    _regime_cached_at: datetime | None = None

    async def setup(self) -> None:
        pass  # No event subscriptions — called directly by orchestrator

    async def run(self, state: AgentState) -> AgentState:
        """
        1. Classify current macro regime (if macro data available)
        2. Identify tickers needing thesis refresh
        3. Generate/update theses for priority tickers
        4. Publish ThesesUpdatedEvent
        """
        start = self._begin_run(state.correlation_id)

        try:
            # Skip if explicitly disabled (--skip-research flag or no AI backend)
            if os.environ.get("APEX_SKIP_RESEARCH") == "true":
                log.info("research_agent.skipped", reason="APEX_SKIP_RESEARCH=true")
                await self.bus.publish(
                    ThesesUpdatedEvent(
                        source_agent=self.name,
                        correlation_id=state.correlation_id,
                        tickers_updated=[],
                    )
                )
                self._end_run(start, state.correlation_id)
                return state

            snapshot = state.market_snapshot
            if snapshot is None:
                state.add_warning(self.name, "No market snapshot — skipping research.")
                self._end_run(start, state.correlation_id)
                return state

            # 1. Classify macro regime
            regime = await self._classify_regime(snapshot)
            state.regime = regime.value
            self._regime_cache = regime

            # 2. Determine which tickers need thesis refresh
            priority_tickers = self._select_priority_tickers(snapshot, state)

            log.info(
                "research_agent.thesis_refresh_plan",
                total_universe=len(snapshot.universe),
                priority_count=len(priority_tickers),
            )

            # 3. Generate theses for priority tickers
            updated_tickers = []
            material_events = []

            for ticker in priority_tickers:
                try:
                    thesis = await self._generate_thesis(ticker, snapshot)
                    if thesis:
                        self._thesis_cache[ticker] = thesis
                        updated_tickers.append(ticker)
                except Exception as exc:
                    log.warning(
                        "research_agent.thesis_failed",
                        ticker=ticker,
                        error=str(exc),
                    )

            # 4. Flag material events (big news items)
            for ticker, news_list in snapshot.news.items():
                for item in news_list:
                    if abs(item.sentiment_score) > 0.7 and item.relevance_score > 0.8:
                        material_events.append(ticker)
                        await self.bus.publish(
                            MaterialEventDetectedEvent(
                                source_agent=self.name,
                                correlation_id=state.correlation_id,
                                ticker=ticker,
                                event_description=item.headline,
                                event_type="news",
                                severity="high" if abs(item.sentiment_score) > 0.85 else "medium",
                            )
                        )

            await self.bus.publish(
                ThesesUpdatedEvent(
                    source_agent=self.name,
                    correlation_id=state.correlation_id,
                    tickers_updated=updated_tickers,
                    material_events=list(set(material_events)),
                )
            )

            log.info(
                "research_agent.complete",
                updated=len(updated_tickers),
                regime=regime.value,
                material_events=len(material_events),
            )

        except Exception as exc:
            self._record_error(str(exc))
            state.add_error(self.name, str(exc))
            log.exception("research_agent.unexpected_error")

        self._end_run(start, state.correlation_id)
        return state

    async def _classify_regime(self, snapshot: MarketDataSnapshot) -> MarketRegime:
        """Use LLM to classify macro regime from macro data."""
        # Use cache if fresh (< 4 hours old)
        if (
            self._regime_cache is not None
            and self._regime_cached_at is not None
            and (datetime.utcnow() - self._regime_cached_at).total_seconds() < 14_400
        ):
            return self._regime_cache

        if snapshot.macro is None:
            return MarketRegime.UNKNOWN

        macro_dict = {
            "vix": snapshot.macro.vix,
            "fed_funds_rate": snapshot.macro.fed_funds_rate,
            "us_10y_yield": snapshot.macro.us_10y_yield,
            "yield_curve_spread": snapshot.macro.yield_curve_spread,
            "cpi_yoy": snapshot.macro.cpi_yoy,
            "unemployment_rate": snapshot.macro.unemployment_rate,
            "pmi_manufacturing": snapshot.macro.pmi_manufacturing,
        }

        try:
            system, user, _ = market_regime_prompt(macro_dict)
            response = await self._call_llm(system, user, max_tokens=500)
            data = json.loads(response)
            regime_str = data.get("regime", "unknown")
            regime = _REGIME_MAP.get(regime_str, MarketRegime.UNKNOWN)
            self._regime_cached_at = datetime.utcnow()
            return regime
        except Exception as exc:
            log.warning("research_agent.regime_classification_failed", error=str(exc))
            # Fallback: simple rule-based regime detection
            return self._rule_based_regime(snapshot)

    def _rule_based_regime(self, snapshot: MarketDataSnapshot) -> MarketRegime:
        """Simple rule-based regime fallback when LLM is unavailable."""
        macro = snapshot.macro
        if macro is None:
            return MarketRegime.UNKNOWN
        vix = macro.vix or 20.0
        yield_spread = macro.yield_curve_spread or 0.5

        if vix > 30:
            return MarketRegime.HIGH_VOLATILITY
        if vix < 15 and yield_spread > 0:
            return MarketRegime.RISK_ON_BULL
        if yield_spread < -0.2:
            return MarketRegime.RISK_OFF_BEAR
        if (macro.cpi_yoy or 2.0) > 4.0 and (macro.pmi_manufacturing or 50) < 50:
            return MarketRegime.STAGFLATION
        return MarketRegime.LOW_VOLATILITY

    def _select_priority_tickers(
        self, snapshot: MarketDataSnapshot, state: AgentState
    ) -> list[str]:
        """
        Select which tickers to refresh theses for this cycle.
        Budget: max 10 API calls per cycle to control cost.
        """
        MAX_PER_CYCLE = 10
        priority: list[str] = []

        # 1. Tickers with significant news (mandatory refresh)
        for ticker, news_list in snapshot.news.items():
            if any(abs(n.sentiment_score) > 0.6 and n.relevance_score > 0.7 for n in news_list):
                if ticker not in priority:
                    priority.append(ticker)

        # 2. Tickers with no cached thesis (new entrants)
        for ticker in snapshot.universe:
            if ticker not in self._thesis_cache and ticker not in priority:
                priority.append(ticker)

        # 3. Tickers with stale theses (> 7 days old)
        from datetime import timedelta
        cutoff = datetime.utcnow() - timedelta(days=7)
        for ticker, thesis in self._thesis_cache.items():
            if thesis.as_of < cutoff and ticker not in priority:
                priority.append(ticker)

        return priority[:MAX_PER_CYCLE]

    async def _generate_thesis(
        self, ticker: str, snapshot: MarketDataSnapshot
    ) -> InvestmentThesis | None:
        """Generate or update an investment thesis for a ticker using LLM."""
        fundamentals = snapshot.fundamentals.get(ticker)
        news = snapshot.news.get(ticker, [])
        estimates = snapshot.analyst_estimates.get(ticker)

        # Get current price from OHLCV
        ohlcv = snapshot.ohlcv.get(ticker)
        if ohlcv is None or ohlcv.empty:
            log.warning("research_agent.no_ohlcv", ticker=ticker)
            return None

        current_price = float(ohlcv["close"].iloc[-1])

        # Build context dicts
        fund_dict: dict[str, Any] = {}
        if fundamentals:
            fund_dict = {
                "pe_ratio": fundamentals.pe_ratio,
                "pb_ratio": fundamentals.pb_ratio,
                "ev_ebitda": fundamentals.ev_ebitda,
                "fcf_yield": fundamentals.fcf_yield,
                "roe": fundamentals.roe,
                "roic": fundamentals.roic,
                "revenue_growth_yoy": fundamentals.revenue_growth_yoy,
                "eps_growth_yoy": fundamentals.eps_growth_yoy,
                "gross_margin": fundamentals.gross_margin,
                "net_margin": fundamentals.net_margin,
                "debt_to_equity": fundamentals.debt_to_equity,
                "market_cap": fundamentals.market_cap,
                "sector": fundamentals.sector,
            }

        news_dicts = [
            {
                "headline": n.headline,
                "summary": n.summary[:300],
                "source": n.source,
                "sentiment": n.sentiment_score,
            }
            for n in news[:5]
        ]

        est_dict: dict[str, Any] | None = None
        if estimates:
            est_dict = {
                "target_price_mean": estimates.target_price_mean,
                "buy_count": estimates.buy_count,
                "hold_count": estimates.hold_count,
                "sell_count": estimates.sell_count,
                "consensus": estimates.consensus_recommendation,
            }

        macro_dict: dict[str, Any] | None = None
        if snapshot.macro:
            macro_dict = {
                "vix": snapshot.macro.vix,
                "fed_funds_rate": snapshot.macro.fed_funds_rate,
                "yield_curve": snapshot.macro.yield_curve_spread,
                "cpi_yoy": snapshot.macro.cpi_yoy,
            }

        prior_summary = None
        if ticker in self._thesis_cache:
            prior_summary = self._thesis_cache[ticker].summary

        company_name = (fundamentals.sector or ticker) if fundamentals else ticker
        sector = fundamentals.sector if fundamentals else None

        # Build market-wide news context (top 10 general headlines)
        market_news_dicts: list[dict[str, Any]] = [
            {
                "headline": n.headline,
                "source": n.source,
                "sentiment": n.sentiment_score,
            }
            for n in getattr(snapshot, "market_news", [])[:10]
        ]

        system, user, prompt_hash = investment_thesis_prompt(
            ticker=ticker,
            company_name=company_name,
            sector=sector,
            current_price=current_price,
            fundamentals=fund_dict,
            recent_news=news_dicts,
            analyst_estimates=est_dict,
            macro_context=macro_dict,
            market_news=market_news_dicts or None,
            prior_thesis_summary=prior_summary,
        )

        response_text = await self._call_llm(system, user, max_tokens=2000)

        try:
            data = json.loads(response_text)
        except json.JSONDecodeError as exc:
            log.warning(
                "research_agent.json_parse_failed",
                ticker=ticker,
                error=str(exc),
                response_preview=response_text[:200],
            )
            return None

        # Determine version
        prior = self._thesis_cache.get(ticker)
        version = (prior.version + 1) if prior else 1

        thesis = InvestmentThesis(
            ticker=ticker,
            company_name=company_name,
            sector=sector,
            as_of=datetime.utcnow(),
            version=version,
            summary=data.get("summary", ""),
            bull_case=data.get("bull_case", ""),
            bear_case=data.get("bear_case", ""),
            moat_assessment=data.get("moat_assessment", ""),
            management_quality=data.get("management_quality", ""),
            industry_dynamics=data.get("industry_dynamics", ""),
            quality_score=float(data.get("quality_score", 5)),
            growth_score=float(data.get("growth_score", 5)),
            value_score=float(data.get("value_score", 5)),
            momentum_score=float(data.get("momentum_score", 5)),
            profitability_score=float(data.get("profitability_score", 5)),
            capital_efficiency_score=float(data.get("capital_efficiency_score", 5)),
            sentiment_score=float(data.get("sentiment_score", 5)),
            macro_sensitivity_score=float(data.get("macro_sensitivity_score", 5)),
            intrinsic_value_estimate=data.get("intrinsic_value_estimate"),
            current_price=current_price,
            margin_of_safety=(
                (data["intrinsic_value_estimate"] - current_price) / current_price
                if data.get("intrinsic_value_estimate") else None
            ),
            recommendation=_REC_MAP.get(
                data.get("recommendation", "hold"), Recommendation.HOLD
            ),
            confidence=float(data.get("confidence", 0.5)),
            target_price_12m=data.get("target_price_12m"),
            expected_return_12m=data.get("expected_return_12m"),
            key_risks=data.get("key_risks", []),
            catalysts=data.get("catalysts", []),
            model_used=self._model_name(),
            prompt_hash=prompt_hash,
        )

        log.info(
            "research_agent.thesis_generated",
            ticker=ticker,
            recommendation=thesis.recommendation.value,
            confidence=thesis.confidence,
            version=version,
        )
        return thesis

    async def _call_llm(self, system: str, user: str, max_tokens: int = 2000) -> str:
        """
        Call the configured LLM. Primary: Anthropic Claude. Fallback: local Ollama.
        Returns raw response text.
        """
        anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "")

        if anthropic_key:
            return await self._call_anthropic(system, user, max_tokens)
        else:
            return await self._call_ollama(system, user, max_tokens)

    async def _call_anthropic(self, system: str, user: str, max_tokens: int) -> str:
        """Call Anthropic Claude API."""
        try:
            import anthropic
            client = anthropic.Anthropic()
            message = client.messages.create(
                model=self.config.ai_models.primary,
                max_tokens=max_tokens,
                temperature=self.config.ai_models.temperature,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            return message.content[0].text
        except Exception as exc:
            log.warning("research_agent.anthropic_failed", error=str(exc))
            return await self._call_ollama(system, user, max_tokens)

    async def _call_ollama(self, system: str, user: str, max_tokens: int) -> str:
        """Call local Ollama (Llama3) as fallback — skip if not reachable."""
        import httpx
        # Quick connectivity check before loading the model
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                await client.get("http://localhost:11434/api/tags")
        except Exception:
            log.info("research_agent.ollama_not_available_skipping")
            raise RuntimeError("Ollama not reachable")

        prompt = f"<|system|>\n{system}\n<|user|>\n{user}\n<|assistant|>\n"
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(
                    "http://localhost:11434/api/generate",
                    json={
                        "model": "llama3",
                        "prompt": prompt,
                        "stream": False,
                        "options": {"temperature": 0.1, "num_predict": max_tokens},
                    },
                )
                resp.raise_for_status()
                return resp.json().get("response", "{}")
        except Exception as exc:
            log.error("research_agent.ollama_failed", error=str(exc))
            # Return minimal valid JSON as last resort
            return json.dumps({
                "summary": f"Unable to generate thesis for {max_tokens} — LLM unavailable.",
                "bull_case": "N/A",
                "bear_case": "N/A",
                "moat_assessment": "N/A",
                "management_quality": "N/A",
                "industry_dynamics": "N/A",
                "quality_score": 5, "growth_score": 5, "value_score": 5,
                "momentum_score": 5, "profitability_score": 5,
                "capital_efficiency_score": 5, "sentiment_score": 5,
                "macro_sensitivity_score": 5,
                "recommendation": "hold",
                "confidence": 0.1,
                "key_risks": ["LLM unavailable"],
                "catalysts": [],
            })

    def _model_name(self) -> str:
        if os.environ.get("ANTHROPIC_API_KEY"):
            return self.config.ai_models.primary
        return "llama3"

    def get_thesis(self, ticker: str) -> InvestmentThesis | None:
        return self._thesis_cache.get(ticker)

    def get_all_theses(self) -> dict[str, InvestmentThesis]:
        return dict(self._thesis_cache)
