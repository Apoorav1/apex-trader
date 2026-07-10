"""
Base persona agent class.

All investor persona agents inherit from BasePersona. Each persona:
- Has a name, description, and investing_style
- Calls Claude via Anthropic (with Ollama fallback) to generate a signal
- Parses the JSON response into a PersonaView
- Returns a NEUTRAL PersonaView on any failure (never crashes the cycle)
"""
from __future__ import annotations

import json
import os
from typing import Any

import structlog

from apex.core.types import (
    CompositeScore,
    InvestmentThesis,
    PersonaSignal,
    PersonaView,
)

log = structlog.get_logger(__name__)

_SIGNAL_MAP: dict[str, PersonaSignal] = {
    "bullish": PersonaSignal.BULLISH,
    "bearish": PersonaSignal.BEARISH,
    "neutral": PersonaSignal.NEUTRAL,
}


class BasePersona:
    """
    Abstract base for investor persona agents.

    Subclasses set:
      - persona_name  (str)  — short identifier, e.g. "warren_buffett"
      - description   (str)  — one-line summary
      - investing_style (str) — used in prompts
      - system_prompt (str)  — full persona philosophy for the LLM

    And optionally override `_pre_filter_signal` to apply deterministic
    scoring logic before (or instead of) the LLM call.
    """

    persona_name: str = "base_persona"
    description: str = ""
    investing_style: str = ""
    system_prompt: str = "You are an experienced investor."

    def __init__(self, config: Any | None = None) -> None:
        from apex.core.config import get_config
        self.config = config or get_config()
        self.log = structlog.get_logger(self.__class__.__name__)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def analyze(
        self,
        ticker: str,
        score: CompositeScore,
        thesis: InvestmentThesis | None,
        regime: str,
    ) -> PersonaView:
        """
        Generate a PersonaView for the given ticker.

        Steps:
        1. Build a structured user prompt from the score + thesis
        2. Call Claude (or Ollama fallback)
        3. Parse JSON response → PersonaView
        4. On any failure, return a NEUTRAL view with low confidence
        """
        try:
            user_prompt = self._build_user_prompt(ticker, score, thesis, regime)
            response_text = await self._call_llm(self.system_prompt, user_prompt, max_tokens=600)
            return self._parse_response(response_text)
        except Exception as exc:
            self.log.warning(
                "persona.analyze_failed",
                persona=self.persona_name,
                ticker=ticker,
                error=str(exc),
            )
            return self._neutral_view(f"Analysis failed: {exc}")

    # ------------------------------------------------------------------
    # Prompt building
    # ------------------------------------------------------------------

    def _build_user_prompt(
        self,
        ticker: str,
        score: CompositeScore,
        thesis: InvestmentThesis | None,
        regime: str,
    ) -> str:
        """Build the user-facing analysis request."""
        ds = score.dimension_scores
        scores_formatted = {
            dim: f"{round(ds[dim].score, 1)}/100 (conf={round(ds[dim].confidence, 2)})"
            for dim in ds
        }

        lines: list[str] = [
            f"Ticker: {ticker}",
            f"Market Regime: {regime}",
            f"Overall Composite Score: {round(score.composite, 1)}/100",
            "",
            "Dimension Scores:",
        ]
        for dim, val in scores_formatted.items():
            lines.append(f"  {dim}: {val}")

        if thesis is not None:
            lines += [
                "",
                "Investment Thesis Summary:",
                f"  {thesis.summary}",
                "",
                f"Bull Case: {thesis.bull_case}",
                f"Bear Case: {thesis.bear_case}",
            ]
            if thesis.margin_of_safety is not None:
                lines.append(f"Margin of Safety: {round(thesis.margin_of_safety * 100, 1)}%")

        lines += [
            "",
            "Based on your investment philosophy, analyze this stock.",
            "Respond ONLY with valid JSON (no prose, no markdown) in this exact format:",
            '{"signal": "bullish|bearish|neutral", "confidence": 0.75, '
            '"reasoning": "one paragraph", "key_factors": ["factor1", "factor2", "factor3"]}',
        ]

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # LLM calling (mirrors ResearchAgent pattern exactly)
    # ------------------------------------------------------------------

    async def _call_llm(self, system: str, user: str, max_tokens: int = 600) -> str:
        """Call Anthropic Claude; fall back to Ollama if key is missing."""
        anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if anthropic_key:
            return await self._call_anthropic(system, user, max_tokens)
        return await self._call_ollama(system, user, max_tokens)

    async def _call_anthropic(self, system: str, user: str, max_tokens: int) -> str:
        """Async wrapper around the sync Anthropic client."""
        import asyncio
        import anthropic

        def _sync_call() -> str:
            client = anthropic.Anthropic()
            message = client.messages.create(
                model=self.config.ai_models.primary,
                max_tokens=max_tokens,
                temperature=self.config.ai_models.temperature,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            return message.content[0].text

        try:
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, _sync_call)
        except Exception as exc:
            self.log.warning(
                "persona.anthropic_failed",
                persona=self.persona_name,
                error=str(exc),
            )
            return await self._call_ollama(system, user, max_tokens)

    async def _call_ollama(self, system: str, user: str, max_tokens: int) -> str:
        """Call local Ollama (Llama3) as fallback."""
        import httpx

        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                await client.get("http://localhost:11434/api/tags")
        except Exception:
            self.log.info(
                "persona.ollama_not_available",
                persona=self.persona_name,
            )
            raise RuntimeError("Ollama not reachable and Anthropic key missing")

        prompt = f"<|system|>\n{system}\n<|user|>\n{user}\n<|assistant|>\n"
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

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    def _parse_response(self, response_text: str) -> PersonaView:
        """
        Parse JSON from LLM response into a PersonaView.

        Tries to extract JSON even when surrounded by prose or markdown fences.
        Returns NEUTRAL view on any parse failure.
        """
        # Strip markdown code fences if present
        text = response_text.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            # Drop first (```json) and last (```) fence lines
            text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

        # Try direct parse, then find first JSON object substring
        data: dict[str, Any] | None = None
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            start = text.find("{")
            end = text.rfind("}") + 1
            if start != -1 and end > start:
                try:
                    data = json.loads(text[start:end])
                except json.JSONDecodeError:
                    pass

        if data is None:
            self.log.warning(
                "persona.json_parse_failed",
                persona=self.persona_name,
                preview=response_text[:200],
            )
            return self._neutral_view("JSON parse failed")

        signal_raw = str(data.get("signal", "neutral")).lower().strip()
        signal = _SIGNAL_MAP.get(signal_raw, PersonaSignal.NEUTRAL)

        raw_confidence = data.get("confidence", 0.5)
        try:
            confidence = float(raw_confidence)
        except (TypeError, ValueError):
            confidence = 0.5
        confidence = max(0.0, min(1.0, confidence))

        reasoning = str(data.get("reasoning", "")).strip() or "No reasoning provided."
        key_factors = [str(f) for f in data.get("key_factors", [])]

        return PersonaView(
            persona=self.persona_name,
            signal=signal,
            confidence=confidence,
            reasoning=reasoning,
            key_factors=key_factors,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _neutral_view(self, reason: str) -> PersonaView:
        """Return a low-confidence neutral view (safe fallback)."""
        return PersonaView(
            persona=self.persona_name,
            signal=PersonaSignal.NEUTRAL,
            confidence=0.1,
            reasoning=reason,
            key_factors=["fallback_neutral"],
        )

    def _dim(self, score: CompositeScore, key: str, default: float = 50.0) -> float:
        """Safely get a dimension score value."""
        ds = score.dimension_scores.get(key)
        return ds.score if ds is not None else default
