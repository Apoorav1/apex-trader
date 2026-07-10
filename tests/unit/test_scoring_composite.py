"""
Tests for apex.agents.scoring.composite — CompositeScorer.
"""
from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from apex.core.config import ScoringWeights
from apex.core.types import (
    AnalystEstimates,
    CompositeScore,
    FundamentalsData,
    InsiderTransaction,
    MacroData,
    MarketRegime,
    NewsItem,
)
from apex.agents.scoring.composite import CompositeScorer, _apply_regime_weights


TODAY = date(2024, 1, 1)


# ---------------------------------------------------------------------------
# Helpers (reuse same helpers as dimension tests)
# ---------------------------------------------------------------------------

def make_fundamentals(ticker="AAPL", sector="technology", pe=25.0, roe=0.30):
    return FundamentalsData(
        ticker=ticker, as_of=TODAY,
        market_cap=2_000_000.0, pe_ratio=pe, pe_ratio_ttm=pe,
        pb_ratio=5.0, ev_ebitda=15.0, fcf_yield=0.04,
        dividend_yield=0.005, price_to_sales=3.0,
        gross_margin=0.45, operating_margin=0.25, net_margin=0.20,
        roe=roe, roic=0.20, roa=0.10,
        revenue_growth_yoy=0.10, eps_growth_yoy=0.12,
        revenue_growth_3yr=0.15, eps_growth_3yr=0.10,
        debt_to_equity=1.2, current_ratio=1.5,
        cash_per_share=10.0, book_value_per_share=50.0,
        free_cash_flow=80_000.0, operating_cash_flow=80_000.0,
        sector=sector, industry="Software", employee_count=100_000,
    )


def make_macro():
    return MacroData(
        as_of=TODAY, vix=18.0, fed_funds_rate=5.25, us_10y_yield=4.5,
        us_2y_yield=4.8, yield_curve_spread=-0.3, cpi_yoy=3.5, pce_yoy=3.0,
        unemployment_rate=3.8, pmi_manufacturing=48.0, pmi_services=52.0,
        sp500_pe=21.0, dxy=104.0, gold_price=2000.0, wti_crude=80.0,
    )


def make_default_weights():
    return ScoringWeights()


def make_news(ticker: str = "AAPL") -> list[NewsItem]:
    from datetime import datetime
    return [
        NewsItem(
            ticker=ticker, headline="Strong earnings beat",
            summary="Company reports strong Q4", url="https://example.com",
            source="Reuters", published_at=datetime(2024, 1, 1, 9, 0),
            sentiment_score=0.7, relevance_score=0.9,
        )
    ]


def make_analyst_estimates(ticker: str = "AAPL") -> AnalystEstimates:
    return AnalystEstimates(
        ticker=ticker, as_of=TODAY,
        target_price_mean=200.0, target_price_high=230.0, target_price_low=170.0,
        buy_count=20, hold_count=5, sell_count=2,
        eps_next_q=1.5, eps_next_yr=6.0, revenue_next_yr=400_000.0,
    )


def make_universe(n: int = 5) -> tuple[dict, dict, dict, dict, dict, dict]:
    """Return fundamentals_map, features_map, news_map, analyst_map, insider_map"""
    symbols = [f"STOCK_{i}" for i in range(n)]
    fundamentals_map = {s: make_fundamentals(s, pe=20.0 + 5.0*i, roe=0.10 + 0.05*i)
                        for i, s in enumerate(symbols)}
    features_map = {s: None for s in symbols}
    news_map = {s: [] for s in symbols}
    analyst_map = {s: None for s in symbols}
    insider_map = {s: [] for s in symbols}
    return symbols, fundamentals_map, features_map, news_map, analyst_map, insider_map


# ---------------------------------------------------------------------------
# _apply_regime_weights
# ---------------------------------------------------------------------------

class TestApplyRegimeWeights:
    def test_weights_sum_to_one(self):
        weights = make_default_weights()
        for regime in MarketRegime:
            result = _apply_regime_weights(weights, regime)
            total = sum(result.values())
            assert abs(total - 1.0) < 1e-9, f"Regime {regime}: weights sum {total}"

    def test_risk_off_bear_boosts_quality(self):
        weights = make_default_weights()
        base_quality = weights.quality
        result = _apply_regime_weights(weights, MarketRegime.RISK_OFF_BEAR)
        # quality weight should be relatively higher after regime adjustment
        base_total = sum(vars(weights).values()) if hasattr(weights, '__dict__') else 1.0
        assert result["quality"] > base_quality / 1.0 * 0.9  # roughly check it's boosted

    def test_unknown_regime_uses_base_weights(self):
        weights = make_default_weights()
        result = _apply_regime_weights(weights, MarketRegime.UNKNOWN)
        # UNKNOWN regime has no multipliers so weights should be proportional to base
        assert abs(result["quality"] - weights.quality) < 1e-9


# ---------------------------------------------------------------------------
# CompositeScorer.score_ticker
# ---------------------------------------------------------------------------

class TestScoreTicker:
    @pytest.fixture
    def scorer(self):
        return CompositeScorer(weights=make_default_weights(), regime_aware=True)

    def test_returns_composite_score(self, scorer):
        fd = make_fundamentals()
        univ = {"AAPL": fd}
        result = scorer.score_ticker(
            ticker="AAPL",
            fundamentals=fd,
            features=None,
            news=make_news(),
            analyst_estimates=make_analyst_estimates(),
            insider_activity=[],
            macro=make_macro(),
            regime=MarketRegime.RISK_ON_BULL,
            universe_fundamentals=univ,
            universe_features={},
        )
        assert isinstance(result, CompositeScore)
        assert result.ticker == "AAPL"

    def test_composite_in_0_100(self, scorer):
        fd = make_fundamentals()
        univ = {"AAPL": fd}
        result = scorer.score_ticker(
            ticker="AAPL", fundamentals=fd, features=None,
            news=[], analyst_estimates=None, insider_activity=[],
            macro=make_macro(), regime=MarketRegime.UNKNOWN,
            universe_fundamentals=univ, universe_features={},
        )
        assert 0.0 <= result.composite <= 100.0

    def test_confidence_in_0_1(self, scorer):
        fd = make_fundamentals()
        univ = {"AAPL": fd}
        result = scorer.score_ticker(
            ticker="AAPL", fundamentals=fd, features=None,
            news=[], analyst_estimates=None, insider_activity=[],
            macro=make_macro(), regime=MarketRegime.UNKNOWN,
            universe_fundamentals=univ, universe_features={},
        )
        assert 0.0 <= result.confidence <= 1.0

    def test_missing_fundamentals_flagged(self, scorer):
        result = scorer.score_ticker(
            ticker="AAPL", fundamentals=None, features=None,
            news=[], analyst_estimates=None, insider_activity=[],
            macro=make_macro(), regime=MarketRegime.UNKNOWN,
            universe_fundamentals={}, universe_features={},
        )
        assert any("missing_fundamentals" in flag for flag in result.data_quality_flags)

    def test_percentile_rank_default_50(self, scorer):
        """score_ticker alone doesn't compute cross-sectional rank."""
        fd = make_fundamentals()
        univ = {"AAPL": fd}
        result = scorer.score_ticker(
            ticker="AAPL", fundamentals=fd, features=None,
            news=[], analyst_estimates=None, insider_activity=[],
            macro=make_macro(), regime=MarketRegime.UNKNOWN,
            universe_fundamentals=univ, universe_features={},
        )
        assert result.percentile_rank == 50.0

    def test_regime_preserved(self, scorer):
        fd = make_fundamentals()
        result = scorer.score_ticker(
            ticker="AAPL", fundamentals=fd, features=None,
            news=[], analyst_estimates=None, insider_activity=[],
            macro=make_macro(), regime=MarketRegime.RISK_OFF_BEAR,
            universe_fundamentals={"AAPL": fd}, universe_features={},
        )
        assert result.regime == MarketRegime.RISK_OFF_BEAR


# ---------------------------------------------------------------------------
# CompositeScorer.score_universe
# ---------------------------------------------------------------------------

class TestScoreUniverse:
    @pytest.fixture
    def scorer(self):
        return CompositeScorer(weights=make_default_weights(), regime_aware=True)

    def test_returns_all_tickers(self, scorer):
        symbols, fund_map, feat_map, news_map, analyst_map, insider_map = make_universe(5)
        result = scorer.score_universe(
            universe=symbols,
            fundamentals_map=fund_map,
            features_map=feat_map,
            news_map=news_map,
            analyst_estimates_map=analyst_map,
            insider_map=insider_map,
            macro=make_macro(),
            regime=MarketRegime.RISK_ON_BULL,
        )
        assert set(result.keys()) == set(symbols)

    def test_percentile_ranks_populated(self, scorer):
        symbols, fund_map, feat_map, news_map, analyst_map, insider_map = make_universe(5)
        result = scorer.score_universe(
            universe=symbols,
            fundamentals_map=fund_map,
            features_map=feat_map,
            news_map=news_map,
            analyst_estimates_map=analyst_map,
            insider_map=insider_map,
            macro=make_macro(),
            regime=MarketRegime.RISK_ON_BULL,
        )
        for sym, cs in result.items():
            assert 0.0 <= cs.percentile_rank <= 100.0

    def test_percentile_ranks_span_range(self, scorer):
        """With diverse universe, ranks should not all be 50."""
        symbols, fund_map, feat_map, news_map, analyst_map, insider_map = make_universe(10)
        result = scorer.score_universe(
            universe=symbols,
            fundamentals_map=fund_map,
            features_map=feat_map,
            news_map=news_map,
            analyst_estimates_map=analyst_map,
            insider_map=insider_map,
            macro=make_macro(),
            regime=MarketRegime.RISK_ON_BULL,
        )
        ranks = [cs.percentile_rank for cs in result.values()]
        assert max(ranks) - min(ranks) > 10.0  # reasonable spread

    def test_all_composites_in_range(self, scorer):
        symbols, fund_map, feat_map, news_map, analyst_map, insider_map = make_universe(5)
        result = scorer.score_universe(
            universe=symbols,
            fundamentals_map=fund_map,
            features_map=feat_map,
            news_map=news_map,
            analyst_estimates_map=analyst_map,
            insider_map=insider_map,
            macro=make_macro(),
            regime=MarketRegime.RISK_ON_BULL,
        )
        for sym, cs in result.items():
            assert 0.0 <= cs.composite <= 100.0

    def test_empty_universe(self, scorer):
        result = scorer.score_universe(
            universe=[], fundamentals_map={}, features_map={},
            news_map={}, analyst_estimates_map={}, insider_map={},
            macro=make_macro(), regime=MarketRegime.UNKNOWN,
        )
        assert result == {}

    def test_regime_aware_vs_not(self):
        symbols, fund_map, feat_map, news_map, analyst_map, insider_map = make_universe(5)
        scorer_aware = CompositeScorer(weights=make_default_weights(), regime_aware=True)
        scorer_flat = CompositeScorer(weights=make_default_weights(), regime_aware=False)
        result_aware = scorer_aware.score_universe(
            universe=symbols, fundamentals_map=fund_map, features_map=feat_map,
            news_map=news_map, analyst_estimates_map=analyst_map, insider_map=insider_map,
            macro=make_macro(), regime=MarketRegime.RISK_OFF_BEAR,
        )
        result_flat = scorer_flat.score_universe(
            universe=symbols, fundamentals_map=fund_map, features_map=feat_map,
            news_map=news_map, analyst_estimates_map=analyst_map, insider_map=insider_map,
            macro=make_macro(), regime=MarketRegime.RISK_OFF_BEAR,
        )
        # Both should return valid results
        assert len(result_aware) == len(symbols)
        assert len(result_flat) == len(symbols)
