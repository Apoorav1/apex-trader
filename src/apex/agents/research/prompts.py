"""
Research Agent — LLM prompts for investment thesis generation.

All prompts are versioned and their hash is stored alongside thesis records
for reproducibility.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date


def investment_thesis_prompt(
    ticker: str,
    company_name: str,
    sector: str | None,
    current_price: float,
    fundamentals: dict,
    recent_news: list[dict],
    analyst_estimates: dict | None,
    macro_context: dict | None,
    market_news: list[dict] | None = None,
    prior_thesis_summary: str | None = None,
) -> tuple[str, str]:
    """
    Generate the system + user prompt for investment thesis generation.
    Returns (system_prompt, user_prompt, prompt_hash).
    """
    system = (
        "You are a senior equity research analyst at an institutional asset manager. "
        "Your job is to produce rigorous, evidence-based investment theses. "
        "You are NOT optimistic by default — you are analytical and objective. "
        "You acknowledge uncertainty and risk explicitly. "
        "Respond ONLY with a valid JSON object matching the schema provided. "
        "Never fabricate data points. If data is missing, say so explicitly."
    )

    fundamentals_str = json.dumps(fundamentals, indent=2, default=str)
    news_str = "\n".join([
        f"- [{n.get('source', '?')}] {n.get('headline', '')}: {n.get('summary', '')[:200]}"
        for n in recent_news[:5]
    ])
    analyst_str = json.dumps(analyst_estimates, indent=2, default=str) if analyst_estimates else "Not available"
    macro_str = json.dumps(macro_context, indent=2, default=str) if macro_context else "Not available"
    prior_str = f"\nPrevious thesis summary: {prior_thesis_summary}" if prior_thesis_summary else ""

    # Market-wide news section (macro sentiment context)
    market_news_str = ""
    if market_news:
        headlines = "\n".join([
            f"- [{n.get('source', '?')}] {n.get('headline', '')}"
            for n in market_news[:10]
        ])
        market_news_str = f"\nMARKET-WIDE NEWS (macro context):\n{headlines}"

    user = f"""Analyze {ticker} ({company_name}) as of {date.today().isoformat()}.

SECTOR: {sector or 'Unknown'}
CURRENT PRICE: ${current_price:.2f}

FUNDAMENTALS:
{fundamentals_str}

RECENT COMPANY NEWS:
{news_str}

ANALYST ESTIMATES:
{analyst_str}

MACRO CONTEXT:
{macro_str}
{market_news_str}
{prior_str}

Produce a JSON investment thesis with this exact schema:
{{
  "summary": "<2-3 sentence investment summary>",
  "bull_case": "<key upside drivers, be specific>",
  "bear_case": "<key risks and downside scenarios>",
  "moat_assessment": "<competitive advantage analysis: none/narrow/wide + reasoning>",
  "management_quality": "<capital allocation, track record, insider ownership>",
  "industry_dynamics": "<tailwinds and headwinds for this sector/industry>",
  "quality_score": <0-10, earnings quality, balance sheet strength>,
  "growth_score": <0-10, revenue+EPS growth rate and sustainability>,
  "value_score": <0-10, 10=cheapest vs history and peers>,
  "momentum_score": <0-10, price + earnings momentum>,
  "profitability_score": <0-10, margins vs peers>,
  "capital_efficiency_score": <0-10, ROIC, capital allocation>,
  "sentiment_score": <0-10, analyst sentiment, news tone>,
  "macro_sensitivity_score": <0-10, 10=highly sensitive to macro>,
  "intrinsic_value_estimate": <fair value per share, null if not estimable>,
  "recommendation": "<strong_buy|buy|hold|sell|strong_sell>",
  "confidence": <0.0-1.0>,
  "target_price_12m": <12-month price target, null if not estimable>,
  "expected_return_12m": <expected % return over 12 months as decimal, e.g. 0.15 for 15%>,
  "key_risks": ["<risk 1>", "<risk 2>", "<risk 3>"],
  "catalysts": ["<catalyst 1>", "<catalyst 2>"]
}}

Respond ONLY with the JSON object. No markdown, no explanation."""

    # Hash the user prompt for reproducibility tracking
    prompt_hash = hashlib.sha256(user.encode()).hexdigest()[:16]

    return system, user, prompt_hash


def thesis_update_prompt(
    ticker: str,
    prior_thesis: dict,
    new_event: str,
    event_type: str,
) -> tuple[str, str, str]:
    """Prompt for updating an existing thesis after a material event."""
    system = (
        "You are a senior equity research analyst. A material event has occurred for a stock "
        "you are covering. Update the investment thesis accordingly. Be concise and specific "
        "about what changed and why. Respond with valid JSON only."
    )

    prior_str = json.dumps(prior_thesis, indent=2, default=str)

    user = f"""Material event for {ticker}:
Event type: {event_type}
Event: {new_event}

Prior thesis:
{prior_str}

Update the thesis JSON. Return the COMPLETE updated thesis with the same schema.
Only change fields that are materially affected by this event.
Add a "change_summary" field explaining what changed and why."""

    prompt_hash = hashlib.sha256(user.encode()).hexdigest()[:16]
    return system, user, prompt_hash


def market_regime_prompt(macro_data: dict) -> tuple[str, str, str]:
    """Classify current macro regime."""
    system = (
        "You are a macro strategist. Classify the current market regime based on "
        "the provided economic data. Respond with valid JSON only."
    )
    macro_str = json.dumps(macro_data, indent=2, default=str)
    user = f"""Classify the current market regime based on this macro data:
{macro_str}

Respond with:
{{
  "regime": "<risk_on_bull|risk_off_bear|high_volatility|low_volatility|stagflation|recovery|unknown>",
  "confidence": <0.0-1.0>,
  "reasoning": "<1-2 sentence explanation>",
  "key_concerns": ["<concern 1>", "<concern 2>"],
  "favorable_sectors": ["<sector 1>", "<sector 2>"],
  "unfavorable_sectors": ["<sector 1>", "<sector 2>"]
}}"""

    prompt_hash = hashlib.sha256(user.encode()).hexdigest()[:16]
    return system, user, prompt_hash
