"""
Tests for remaining scoring dimensions: TechnicalScorer, SentimentScorer,
ProfitabilityScorer, GrowthScorer.
"""
from __future__ import annotations

from datetime import date, datetime

import pandas as pd
import pytest

from apex.core.types import (
    AnalystEstimates,
    DimensionScore,
    FundamentalsData,
    InsiderTransaction,
    NewsItem,
)
from apex.agents.scoring.dimensions.technical import TechnicalScorer, _rsi_neutrality_score
from apex.agents.scoring.dimensions.sentiment import SentimentScorer
from apex.agents.scoring.dimensions.profitability import ProfitabilityScorer
from apex.agents.scoring.dimensions.growth import GrowthScorer


TODAY = date(2024, 1, 1)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_features(
    price_vs_sma50: float = 0.05,
    price_vs_sma200: float = 0.08,
    rsi_14: float = 55.0,
    volume_ratio: float = 1.2,
    momentum_12_1: float = 0.15,
    mom_zscore: float = 0.8,
) -> pd.Series:
    return pd.Series({
        "price_vs_sma50": price_vs_sma50,
        "price_vs_sma200": price_vs_sma200,
        "rsi_14": rsi_14,
        "volume_ratio": volume_ratio,
        "momentum_12_1": momentum_12_1,
        "mom_zscore": mom_zscore,
    })


def make_universe_features(n: int = 5) -> dict[str, pd.Series]:
    result = {}
    sma50_vals = [-0.05, 0.0, 0.05, 0.10, 0.15]
    for i in range(n):
        result[f"STOCK_{i}"] = make_features(
            price_vs_sma50=sma50_vals[i % len(sma50_vals)],
            price_vs_sma200=sma50_vals[i % len(sma50_vals)] + 0.02,
            rsi_14=35.0 + 10.0 * i,
            volume_ratio=0.5 + 0.3 * i,
        )
    return result


def make_news(ticker: str = "AAPL", sentiment: float = 0.5, n: int = 3) -> list[NewsItem]:
    return [
        NewsItem(
            ticker=ticker,
            headline=f"News {i}",
            summary=f"Summary {i}",
            url=f"https://example.com/{i}",
            source="Reuters",
            published_at=datetime(2024, 1, 1),
            sentiment_score=sentiment,
            relevance_score=0.9,
        )
        for i in range(n)
    ]


def make_analyst(ticker: str = "AAPL", buy: int = 15, hold: int = 5, sell: int = 2) -> AnalystEstimates:
    return AnalystEstimates(
        ticker=ticker, as_of=TODAY,
        target_price_mean=200.0, target_price_high=230.0, target_price_low=170.0,
        buy_count=buy, hold_count=hold, sell_count=sell,
        eps_next_q=1.5, eps_next_yr=6.0, revenue_next_yr=400_000.0,
    )


def make_insider(ticker: str = "AAPL", n_purchases: int = 3, n_sales: int = 1) -> list[InsiderTransaction]:
    transactions = []
    for i in range(n_purchases):
        transactions.append(InsiderTransaction(
            ticker=ticker, insider_name=f"CEO {i}", title="CEO",
            transaction_type="purchase", shares=1000, price=150.0,
            transaction_date=TODAY, filing_date=TODAY,
        ))
    for i in range(n_sales):
        transactions.append(InsiderTransaction(
            ticker=ticker, insider_name=f"CFO {i}", title="CFO",
            transaction_type="sale", shares=500, price=150.0,
            transaction_date=TODAY, filing_date=TODAY,
        ))
    return transactions


def make_fundamentals(ticker: str = "AAPL", **kwargs) -> FundamentalsData:
    defaults = dict(
        ticker=ticker, as_of=TODAY,
        market_cap=2_000_000.0, pe_ratio=25.0, pe_ratio_ttm=25.0,
        pb_ratio=5.0, ev_ebitda=15.0, fcf_yield=0.04, dividend_yield=0.005,
        price_to_sales=3.0, gross_margin=0.45, operating_margin=0.25, net_margin=0.20,
        roe=0.30, roic=0.20, roa=0.10,
        revenue_growth_yoy=0.15, eps_growth_yoy=0.20,
        revenue_growth_3yr=0.12, eps_growth_3yr=0.18,
        debt_to_equity=1.2, current_ratio=1.5,
        cash_per_share=10.0, book_value_per_share=50.0,
        free_cash_flow=80_000.0, operating_cash_flow=80_000.0,
        sector="technology", industry="Software", employee_count=100_000,
    )
    defaults.update(kwargs)
    return FundamentalsData(**defaults)


def make_universe(n: int = 5) -> dict[str, FundamentalsData]:
    return {
        f"STOCK_{i}": make_fundamentals(
            ticker=f"STOCK_{i}",
            gross_margin=0.20 + 0.05 * i,
            net_margin=0.05 + 0.03 * i,
            roe=0.10 + 0.04 * i,
            revenue_growth_yoy=0.05 + 0.03 * i,
        )
        for i in range(n)
    }


# ---------------------------------------------------------------------------
# TechnicalScorer
# ---------------------------------------------------------------------------

class TestTechnicalScorer:
    @pytest.fixture
    def scorer(self):
        return TechnicalScorer()

    def test_returns_dimension_score(self, scorer):
        features = make_features()
        universe = make_universe_features(5)
        result = scorer.score("AAPL", features, universe)
        assert isinstance(result, DimensionScore)
        assert result.name == "technical"

    def test_score_in_0_100(self, scorer):
        features = make_features()
        universe = make_universe_features(5)
        result = scorer.score("AAPL", features, universe)
        assert 0.0 <= result.score <= 100.0

    def test_confidence_in_0_1(self, scorer):
        features = make_features()
        universe = make_universe_features(5)
        result = scorer.score("AAPL", features, universe)
        assert 0.0 <= result.confidence <= 1.0

    def test_trending_stock_scores_higher(self, scorer):
        universe = make_universe_features(10)
        for i in range(10):
            universe[f"Y{i}"] = make_features(
                price_vs_sma50=-0.10 + 0.02*i,
                price_vs_sma200=-0.15 + 0.02*i,
            )
        trending = make_features(price_vs_sma50=0.20, price_vs_sma200=0.30, volume_ratio=2.0)
        weak = make_features(price_vs_sma50=-0.15, price_vs_sma200=-0.20, volume_ratio=0.5)
        score_t = scorer.score("TREND", trending, universe)
        score_w = scorer.score("WEAK", weak, universe)
        assert score_t.score >= score_w.score

    def test_missing_features_flagged(self, scorer):
        features = pd.Series({})  # completely empty
        universe = make_universe_features(3)
        result = scorer.score("AAPL", features, universe)
        assert len(result.flags) > 0

    def test_all_missing_zero_confidence(self, scorer):
        features = pd.Series({})
        universe = make_universe_features(3)
        result = scorer.score("AAPL", features, universe)
        assert result.confidence == 0.0


class TestRsiNeutralityScore:
    def test_rsi_50_gives_100(self):
        assert _rsi_neutrality_score(50.0) == 100.0

    def test_rsi_extreme_gives_zero(self):
        assert _rsi_neutrality_score(0.0) == 0.0
        assert _rsi_neutrality_score(100.0) == 0.0

    def test_rsi_40_gives_80(self):
        score = _rsi_neutrality_score(40.0)
        assert abs(score - 80.0) < 1e-9

    def test_rsi_60_gives_80(self):
        score = _rsi_neutrality_score(60.0)
        assert abs(score - 80.0) < 1e-9

    def test_symmetric(self):
        """RSI equidistant from 50 gives same score."""
        assert _rsi_neutrality_score(40.0) == _rsi_neutrality_score(60.0)
        assert _rsi_neutrality_score(30.0) == _rsi_neutrality_score(70.0)


# ---------------------------------------------------------------------------
# SentimentScorer
# ---------------------------------------------------------------------------

class TestSentimentScorer:
    @pytest.fixture
    def scorer(self):
        return SentimentScorer()

    def test_returns_dimension_score(self, scorer):
        result = scorer.score("AAPL", make_news(), make_analyst(), make_insider())
        assert isinstance(result, DimensionScore)
        assert result.name == "sentiment"

    def test_score_in_0_100(self, scorer):
        result = scorer.score("AAPL", make_news(), make_analyst(), make_insider())
        assert 0.0 <= result.score <= 100.0

    def test_positive_news_scores_higher(self, scorer):
        good_news = make_news(sentiment=0.9)
        bad_news = make_news(sentiment=-0.9)
        score_good = scorer.score("AAPL", good_news, make_analyst(), [])
        score_bad = scorer.score("AAPL", bad_news, make_analyst(), [])
        assert score_good.score > score_bad.score

    def test_strong_buy_consensus_scores_higher(self, scorer):
        strong_buy = make_analyst(buy=20, hold=0, sell=0)
        strong_sell = make_analyst(buy=0, hold=0, sell=20)
        score_buy = scorer.score("AAPL", [], strong_buy, [])
        score_sell = scorer.score("AAPL", [], strong_sell, [])
        assert score_buy.score > score_sell.score

    def test_insider_buying_scores_higher_than_selling(self, scorer):
        heavy_buys = make_insider(n_purchases=10, n_sales=1)
        heavy_sells = make_insider(n_purchases=1, n_sales=10)
        score_buy = scorer.score("AAPL", [], None, heavy_buys)
        score_sell = scorer.score("AAPL", [], None, heavy_sells)
        assert score_buy.score > score_sell.score

    def test_missing_all_signals(self, scorer):
        result = scorer.score("AAPL", [], None, [])
        assert result.confidence == 0.0

    def test_missing_news_flagged(self, scorer):
        result = scorer.score("AAPL", [], make_analyst(), [])
        assert "missing_news_sentiment" in result.flags

    def test_low_relevance_news_ignored(self, scorer):
        """News with relevance < 0.3 should be ignored."""
        low_rel_news = [NewsItem(
            ticker="AAPL", headline="blah", summary="blah",
            url="https://x.com", source="x", published_at=datetime(2024, 1, 1),
            sentiment_score=0.9, relevance_score=0.1,  # below threshold
        )]
        result = scorer.score("AAPL", low_rel_news, None, [])
        assert "missing_news_sentiment" in result.flags

    def test_grant_transactions_ignored(self, scorer):
        grants = [InsiderTransaction(
            ticker="AAPL", insider_name="CEO", title="CEO",
            transaction_type="grant", shares=1000, price=None,
            transaction_date=TODAY, filing_date=TODAY,
        )]
        result = scorer.score("AAPL", [], None, grants)
        assert "missing_insider_buying" in result.flags

    def test_all_signals_present_high_confidence(self, scorer):
        result = scorer.score("AAPL", make_news(n=5), make_analyst(), make_insider())
        assert result.confidence == 1.0


# ---------------------------------------------------------------------------
# ProfitabilityScorer
# ---------------------------------------------------------------------------

class TestProfitabilityScorer:
    @pytest.fixture
    def scorer(self):
        return ProfitabilityScorer()

    def test_returns_dimension_score(self, scorer):
        fd = make_fundamentals()
        universe = make_universe()
        result = scorer.score("AAPL", fd, universe)
        assert isinstance(result, DimensionScore)
        assert result.name == "profitability"

    def test_score_in_0_100(self, scorer):
        fd = make_fundamentals()
        universe = make_universe()
        result = scorer.score("AAPL", fd, universe)
        assert 0.0 <= result.score <= 100.0

    def test_high_margin_scores_higher(self, scorer):
        universe = make_universe(10)
        high_profit = make_fundamentals(gross_margin=0.80, net_margin=0.35, roe=0.50)
        low_profit = make_fundamentals(gross_margin=0.15, net_margin=0.02, roe=0.05)
        score_high = scorer.score("HQ", high_profit, universe)
        score_low = scorer.score("LQ", low_profit, universe)
        assert score_high.score >= score_low.score

    def test_missing_fields_flagged(self, scorer):
        fd = make_fundamentals(gross_margin=None, net_margin=None, roe=None)
        universe = make_universe(5)
        result = scorer.score("AAPL", fd, universe)
        assert len(result.flags) > 0


# ---------------------------------------------------------------------------
# GrowthScorer
# ---------------------------------------------------------------------------

class TestGrowthScorer:
    @pytest.fixture
    def scorer(self):
        return GrowthScorer()

    def test_returns_dimension_score(self, scorer):
        from apex.core.types import AnalystEstimates
        fd = make_fundamentals()
        universe = make_universe()
        result = scorer.score("AAPL", fd, None, universe)
        assert isinstance(result, DimensionScore)
        assert result.name == "growth"

    def test_score_in_0_100(self, scorer):
        fd = make_fundamentals()
        universe = make_universe()
        result = scorer.score("AAPL", fd, None, universe)
        assert 0.0 <= result.score <= 100.0

    def test_high_growth_scores_higher(self, scorer):
        universe = make_universe(10)
        high_growth = make_fundamentals(revenue_growth_yoy=0.50, eps_growth_yoy=0.60)
        low_growth = make_fundamentals(revenue_growth_yoy=-0.10, eps_growth_yoy=-0.20)
        score_high = scorer.score("HG", high_growth, None, universe)
        score_low = scorer.score("LG", low_growth, None, universe)
        assert score_high.score >= score_low.score

    def test_with_analyst_estimates(self, scorer):
        fd = make_fundamentals()
        estimates = make_analyst()
        universe = make_universe(5)
        result = scorer.score("AAPL", fd, estimates, universe)
        assert 0.0 <= result.score <= 100.0

    def test_missing_growth_fields_flagged(self, scorer):
        fd = make_fundamentals(
            revenue_growth_yoy=None, eps_growth_yoy=None,
            revenue_growth_3yr=None, eps_growth_3yr=None,
        )
        universe = make_universe(5)
        result = scorer.score("AAPL", fd, None, universe)
        assert len(result.flags) > 0
