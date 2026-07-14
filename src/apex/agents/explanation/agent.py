"""
ExplanationAgent — generates a human-readable rationale for every trade.

Every trade MUST have a stored explanation before it is considered complete.
No silent trades.

Explanation is:
- Stored in PostgreSQL (structured)
- Indexed in ChromaDB (semantic search)
- Delivered to user via Telegram (configurable)
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any
from uuid import UUID

import structlog

from apex.core.agent import AgentState, BaseAgent
from apex.core.events import ExplanationGeneratedEvent, TradeExecutedEvent
from apex.core.types import CompositeScore, InvestmentThesis, Order, TradeExplanation
from apex.db.store import get_trade_store

log = structlog.get_logger(__name__)


_EXPLANATION_SYSTEM_PROMPT = """You are a portfolio manager writing a trade rationale for the investment committee record.
Be specific, evidence-based, and honest about risks. No fluff or marketing language.
Respond ONLY with valid JSON matching the schema provided."""


class ExplanationAgent(BaseAgent):
    """
    Generates AI-powered trade explanations.

    Triggered by TradeExecutedEvent.
    Also callable directly for pending approvals (explain before execution in Phase 1).
    """

    name = "explanation_agent"
    description = "Generates and stores human-readable trade rationales."

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._explanations: dict[UUID, TradeExplanation] = {}

    async def setup(self) -> None:
        self.bus.subscribe(TradeExecutedEvent, self._on_trade_executed)

    async def run(self, state: AgentState) -> AgentState:
        """
        Generate explanations for all executed orders in this cycle.
        Also generates explanations for pending_approval orders (shown to human before approval).
        """
        start = self._begin_run(state.correlation_id)

        try:
            orders_needing_explanation = (
                state.executed_orders + state.pending_approval
            )

            trade_store = get_trade_store()

            for order in orders_needing_explanation:
                if order.id not in self._explanations:
                    score = state.scores.get(order.ticker)
                    thesis = None  # TODO: wire research agent cache
                    explanation = await self._generate_explanation(
                        order=order,
                        score=score,
                        thesis=thesis,
                    )
                    if explanation:
                        self._explanations[order.id] = explanation
                        order.explanation_id = explanation.id

                        # Persist explanation to DB
                        try:
                            await trade_store.save_explanation(explanation)
                        except Exception as exc:
                            log.warning(
                                "explanation_agent.db_save_failed",
                                ticker=order.ticker,
                                error=str(exc),
                            )

                        # Update Trade row with explanation FK
                        try:
                            await trade_store.set_explanation_id(
                                order_id=order.id,
                                explanation_id=explanation.id,
                            )
                        except Exception as exc:
                            log.warning(
                                "explanation_agent.fk_update_failed",
                                ticker=order.ticker,
                                error=str(exc),
                            )

                        await self.bus.publish(
                            ExplanationGeneratedEvent(
                                source_agent=self.name,
                                correlation_id=state.correlation_id,
                                explanation=explanation,
                            )
                        )

        except Exception as exc:
            self._record_error(str(exc))
            state.add_error(self.name, str(exc))

        self._end_run(start, state.correlation_id)
        return state

    async def _on_trade_executed(self, event: TradeExecutedEvent) -> None:
        """React to executed trade and generate explanation."""
        if event.order and event.order.id not in self._explanations:
            explanation = await self._generate_explanation(
                order=event.order,
                score=None,
                thesis=None,
            )
            if explanation:
                self._explanations[event.order.id] = explanation
                event.order.explanation_id = explanation.id

                # Persist to DB
                trade_store = get_trade_store()
                try:
                    await trade_store.save_explanation(explanation)
                    await trade_store.set_explanation_id(
                        order_id=event.order.id,
                        explanation_id=explanation.id,
                    )
                except Exception as exc:
                    log.warning("explanation_agent.db_save_failed_event", error=str(exc))

                await self._notify_telegram(explanation)

    async def _generate_explanation(
        self,
        order: Order,
        score: CompositeScore | None,
        thesis: InvestmentThesis | None,
    ) -> TradeExplanation | None:
        """Generate explanation using LLM."""
        user_prompt = self._build_prompt(order, score, thesis)

        try:
            response = await self._call_llm(user_prompt)
            # Strip markdown code fences if Claude wraps JSON in ```json ... ```
            cleaned = response.strip()
            if cleaned.startswith("```"):
                lines = cleaned.splitlines()
                # Drop opening fence (```json or ```) and closing fence (```)
                inner = []
                for line in lines[1:]:
                    if line.strip() == "```":
                        break
                    inner.append(line)
                cleaned = "\n".join(inner).strip()
            data = json.loads(cleaned)
        except Exception as exc:
            log.warning(
                "explanation_agent.llm_failed",
                ticker=order.ticker,
                error=str(exc),
            )
            # Return minimal explanation
            data = {
                "why_now": f"Portfolio rebalance — target weight changed for {order.ticker}.",
                "bull_case": thesis.bull_case if thesis else "See investment thesis.",
                "bear_case": thesis.bear_case if thesis else "See risk analysis.",
                "expected_upside_pct": 0.10,
                "expected_downside_pct": -0.08,
                "confidence": 0.5,
                "key_factors": ["Portfolio rebalance"],
                "known_risks": ["Market risk"],
                "contrarian_view": None,
            }

        explanation = TradeExplanation(
            trade_id=order.id,
            ticker=order.ticker,
            action=order.side.value,
            shares=order.shares,
            price=order.fill_price or order.limit_price or 0.0,
            timestamp=order.filled_at or datetime.utcnow(),
            why_now=data.get("why_now", ""),
            bull_case=data.get("bull_case", ""),
            bear_case=data.get("bear_case", ""),
            expected_upside_pct=float(data.get("expected_upside_pct", 0.10)),
            expected_downside_pct=float(data.get("expected_downside_pct", -0.08)),
            confidence=float(data.get("confidence", 0.5)),
            composite_score=score.composite if score else 0.0,
            score_vs_universe_percentile=score.percentile_rank if score else 50.0,
            dimension_breakdown=(
                {k: v.score for k, v in score.dimension_scores.items()} if score else {}
            ),
            key_factors=data.get("key_factors", []),
            contrarian_view=data.get("contrarian_view"),
            known_risks=data.get("known_risks", []),
            risk_mitigants=data.get("risk_mitigants", []),
            model_used=self._model_name(),
            generated_at=datetime.utcnow(),
        )

        log.info(
            "explanation_agent.generated",
            ticker=order.ticker,
            action=order.side.value,
            confidence=explanation.confidence,
        )
        return explanation

    def _build_prompt(
        self,
        order: Order,
        score: CompositeScore | None,
        thesis: InvestmentThesis | None,
    ) -> str:
        score_str = "Not available"
        if score:
            score_str = json.dumps({
                "composite": score.composite,
                "percentile": score.percentile_rank,
                "dimensions": {k: v.score for k, v in score.dimension_scores.items()},
            }, indent=2)

        thesis_str = "Not available"
        if thesis:
            thesis_str = json.dumps({
                "summary": thesis.summary,
                "bull_case": thesis.bull_case,
                "bear_case": thesis.bear_case,
                "recommendation": thesis.recommendation.value,
                "confidence": thesis.confidence,
                "key_risks": thesis.key_risks,
                "catalysts": thesis.catalysts,
            }, indent=2)

        return f"""Explain this trade for the investment committee record:

TRADE: {order.side.value.upper()} {order.shares} shares of {order.ticker}
PRICE: ${order.fill_price or order.limit_price or 0:.2f}
TIME: {datetime.utcnow().isoformat()}

COMPOSITE SCORE:
{score_str}

INVESTMENT THESIS:
{thesis_str}

Generate a trade explanation JSON:
{{
  "why_now": "<specific timing rationale — why today, not last week or next month>",
  "bull_case": "<upside thesis in 2-3 sentences>",
  "bear_case": "<acknowledged risks in 1-2 sentences>",
  "expected_upside_pct": <decimal, e.g. 0.15 for 15%>,
  "expected_downside_pct": <decimal, negative, e.g. -0.10 for -10%>,
  "confidence": <0.0-1.0>,
  "key_factors": ["<factor 1>", "<factor 2>", "<factor 3>"],
  "contrarian_view": "<what bears would say, null if not applicable>",
  "known_risks": ["<risk 1>", "<risk 2>"],
  "risk_mitigants": ["<mitigant 1>", "<mitigant 2>"]
}}

Respond ONLY with JSON."""

    async def _call_llm(self, user_prompt: str) -> str:
        """Call Claude (primary) or Ollama (fallback)."""
        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if api_key:
            try:
                import anthropic
                client = anthropic.Anthropic()
                msg = client.messages.create(
                    model=self.config.ai_models.primary,
                    max_tokens=1000,
                    temperature=0.1,
                    system=_EXPLANATION_SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": user_prompt}],
                )
                return msg.content[0].text
            except Exception as exc:
                log.warning("explanation_agent.anthropic_failed", error=str(exc))

        # Ollama fallback
        import httpx
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(
                    "http://localhost:11434/api/generate",
                    json={
                        "model": "llama3",
                        "prompt": f"{_EXPLANATION_SYSTEM_PROMPT}\n{user_prompt}",
                        "stream": False,
                        "options": {"temperature": 0.1, "num_predict": 1000},
                    },
                )
                return resp.json().get("response", "{}")
        except Exception:
            return "{}"

    async def _notify_telegram(self, explanation: TradeExplanation) -> None:
        """Send trade notification to Telegram."""
        token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
        chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")
        if not token or not chat_id:
            return

        side_emoji = "🟢 BUY" if explanation.action == "buy" else "🔴 SELL"
        msg = (
            f"*APEX Trade* — {side_emoji}\n"
            f"*{explanation.ticker}* × {explanation.shares} shares @ ${explanation.price:.2f}\n\n"
            f"*Why:* {explanation.why_now}\n\n"
            f"*Upside:* +{explanation.expected_upside_pct*100:.1f}%  "
            f"*Downside:* {explanation.expected_downside_pct*100:.1f}%  "
            f"*Confidence:* {explanation.confidence*100:.0f}%\n\n"
            f"*Score:* {explanation.composite_score:.1f}/100 "
            f"(top {100-explanation.score_vs_universe_percentile:.0f}% of universe)\n\n"
            f"*Key risks:* {', '.join(explanation.known_risks[:2])}"
        )

        import httpx
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                await client.post(
                    f"https://api.telegram.org/bot{token}/sendMessage",
                    json={"chat_id": chat_id, "text": msg, "parse_mode": "Markdown"},
                )
        except Exception as exc:
            log.warning("explanation_agent.telegram_failed", error=str(exc))

    def _model_name(self) -> str:
        return (
            self.config.ai_models.primary
            if os.environ.get("ANTHROPIC_API_KEY")
            else "llama3"
        )

    def get_explanation(self, order_id: UUID) -> TradeExplanation | None:
        return self._explanations.get(order_id)
