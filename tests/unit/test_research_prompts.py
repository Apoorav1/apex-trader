"""
Tests for apex.agents.research.prompts — prompt generation functions.
"""
from __future__ import annotations

import hashlib
import json

import pytest

from apex.agents.research.prompts import (
    investment_thesis_prompt,
    thesis_update_prompt,
    market_regime_prompt,
)


# ---------------------------------------------------------------------------
# investment_thesis_prompt
# ---------------------------------------------------------------------------

class TestInvestmentThesisPrompt:
    def make_prompt(self, **kwargs):
        defaults = dict(
            ticker="AAPL",
            company_name="Apple Inc.",
            sector="technology",
            current_price=175.0,
            fundamentals={"pe_ratio": 25.0, "roe": 0.30},
            recent_news=[],
            analyst_estimates={"buy_count": 20, "hold_count": 5},
            macro_context={"vix": 18.0, "cpi": 3.5},
        )
        defaults.update(kwargs)
        return investment_thesis_prompt(**defaults)

    def test_returns_system_user_and_hash(self):
        result = self.make_prompt()
        assert isinstance(result, tuple)
        assert len(result) == 3

    def test_system_prompt_is_string(self):
        system, user, hash_ = self.make_prompt()
        assert isinstance(system, str)
        assert len(system) > 0

    def test_user_prompt_is_string(self):
        system, user, hash_ = self.make_prompt()
        assert isinstance(user, str)
        assert len(user) > 0

    def test_prompt_hash_is_string(self):
        _, _, hash_ = self.make_prompt()
        assert isinstance(hash_, str)
        assert len(hash_) > 0

    def test_user_prompt_contains_ticker(self):
        _, user, _ = self.make_prompt(ticker="MSFT")
        assert "MSFT" in user

    def test_user_prompt_contains_company_name(self):
        _, user, _ = self.make_prompt(company_name="Microsoft Corp.")
        assert "Microsoft" in user

    def test_user_prompt_contains_price(self):
        _, user, _ = self.make_prompt(current_price=300.0)
        assert "300" in user

    def test_with_none_sector(self):
        _, user, _ = self.make_prompt(sector=None)
        assert isinstance(user, str)

    def test_with_recent_news(self):
        news = [
            {"source": "Reuters", "headline": "AAPL beats earnings", "summary": "Strong Q4."},
        ]
        _, user, _ = self.make_prompt(recent_news=news)
        assert "AAPL beats earnings" in user

    def test_with_prior_thesis(self):
        _, user, _ = self.make_prompt(
            prior_thesis_summary="Previous thesis: strong buy."
        )
        assert "Previous thesis" in user

    def test_with_none_analyst_estimates(self):
        _, user, _ = self.make_prompt(analyst_estimates=None)
        assert isinstance(user, str)

    def test_with_none_macro(self):
        _, user, _ = self.make_prompt(macro_context=None)
        assert isinstance(user, str)

    def test_with_market_news(self):
        market_news = [{"source": "FT", "headline": "Fed holds rates", "summary": "Fed holds."}]
        _, user, _ = self.make_prompt(market_news=market_news)
        assert isinstance(user, str)

    def test_system_prompt_content(self):
        system, _, _ = self.make_prompt()
        # Should mention analyst/research context
        assert "analyst" in system.lower() or "research" in system.lower()


# ---------------------------------------------------------------------------
# thesis_update_prompt
# ---------------------------------------------------------------------------

class TestThesisUpdatePrompt:
    def test_returns_system_user_hash(self):
        result = thesis_update_prompt(
            ticker="AAPL",
            prior_thesis={"recommendation": "buy", "summary": "Previous analysis."},
            new_event="Q4 earnings beat expectations significantly",
            event_type="earnings",
        )
        assert isinstance(result, tuple)
        assert len(result) == 3

    def test_prompts_are_strings(self):
        system, user, hash_ = thesis_update_prompt(
            ticker="MSFT",
            prior_thesis={"recommendation": "hold"},
            new_event="Stock split announced",
            event_type="corporate_action",
        )
        assert isinstance(system, str)
        assert isinstance(user, str)

    def test_user_prompt_contains_ticker(self):
        _, user, _ = thesis_update_prompt(
            ticker="GOOGL",
            prior_thesis={},
            new_event="CEO resignation announced",
            event_type="news",
        )
        assert "GOOGL" in user

    def test_new_event_included(self):
        _, user, _ = thesis_update_prompt(
            ticker="AAPL",
            prior_thesis={},
            new_event="Major acquisition announced",
            event_type="acquisition",
        )
        assert "acquisition" in user.lower()


# ---------------------------------------------------------------------------
# market_regime_prompt
# ---------------------------------------------------------------------------

class TestMarketRegimePrompt:
    def test_returns_system_user_hash(self):
        result = market_regime_prompt(macro_data={"vix": 18.0, "cpi_yoy": 3.5})
        assert isinstance(result, tuple)
        assert len(result) == 3

    def test_prompts_are_strings(self):
        system, user, hash_ = market_regime_prompt(macro_data={"vix": 25.0})
        assert isinstance(system, str)
        assert isinstance(user, str)

    def test_with_empty_macro(self):
        system, user, hash_ = market_regime_prompt(macro_data={})
        assert isinstance(user, str)
