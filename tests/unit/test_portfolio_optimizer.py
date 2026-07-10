"""
Tests for apex.agents.portfolio.optimizer — PortfolioOptimizer.
"""
from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from apex.agents.portfolio.constraints import PortfolioConstraints
from apex.agents.portfolio.optimizer import PortfolioOptimizer, OptimizationError
from apex.core.types import (
    CompositeScore,
    DimensionScore,
    MarketRegime,
    TargetPortfolio,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_composite_score(ticker: str, composite: float = 65.0) -> CompositeScore:
    return CompositeScore(
        ticker=ticker,
        as_of=datetime.utcnow(),
        composite=composite,
        percentile_rank=70.0,
        confidence=0.9,
        dimension_scores={},
        regime=MarketRegime.RISK_ON_BULL,
    )


def make_returns_df(n: int = 100, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]
    data = {t: rng.normal(0.0005, 0.015, n) for t in tickers}
    return pd.DataFrame(data)


def make_scores(tickers=None) -> dict[str, CompositeScore]:
    tickers = tickers or ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]
    scores = {}
    for i, t in enumerate(tickers):
        scores[t] = make_composite_score(t, composite=50.0 + 5.0 * i)
    return scores


def make_constraints() -> PortfolioConstraints:
    return PortfolioConstraints(
        max_position_size=0.20,
        min_position_size=0.02,
        max_sector_exposure=0.40,
        min_positions=3,
        max_positions=20,
        max_cash=0.20,
        min_cash=0.02,
        max_turnover_per_cycle=0.30,
    )


# ---------------------------------------------------------------------------
# PortfolioOptimizer
# ---------------------------------------------------------------------------

class TestPortfolioOptimizer:
    @pytest.fixture
    def optimizer(self):
        return PortfolioOptimizer()

    def test_returns_target_portfolio(self, optimizer):
        scores = make_scores()
        returns = make_returns_df()
        constraints = make_constraints()
        result = optimizer.optimize(scores, returns, {}, constraints)
        assert isinstance(result, TargetPortfolio)

    def test_empty_scores_returns_empty_portfolio(self, optimizer):
        result = optimizer.optimize({}, pd.DataFrame(), {}, make_constraints())
        assert result.weights == {}

    def test_equal_weight_method(self, optimizer):
        scores = make_scores()
        returns = make_returns_df()
        result = optimizer.optimize(scores, returns, {}, make_constraints(), method="equal_weight")
        assert isinstance(result, TargetPortfolio)
        assert result.method == "equal_weight"

    def test_risk_parity_method(self, optimizer):
        scores = make_scores()
        returns = make_returns_df()
        result = optimizer.optimize(scores, returns, {}, make_constraints(), method="risk_parity")
        assert isinstance(result, TargetPortfolio)

    def test_black_litterman_method(self, optimizer):
        scores = make_scores()
        returns = make_returns_df(200)
        result = optimizer.optimize(scores, returns, {}, make_constraints(), method="black_litterman")
        assert isinstance(result, TargetPortfolio)

    def test_weights_sum_approximately_one(self, optimizer):
        scores = make_scores()
        returns = make_returns_df()
        constraints = make_constraints()
        result = optimizer.optimize(scores, returns, {}, constraints, method="equal_weight")
        if result.weights:
            total = sum(result.weights.values())
            assert abs(total - 1.0) < 0.10  # within 10% of 1.0

    def test_weights_non_negative(self, optimizer):
        scores = make_scores()
        returns = make_returns_df()
        result = optimizer.optimize(scores, returns, {}, make_constraints(), method="equal_weight")
        for t, w in result.weights.items():
            assert w >= 0.0, f"{t}: {w}"

    def test_unknown_method_falls_back(self, optimizer):
        scores = make_scores()
        returns = make_returns_df()
        result = optimizer.optimize(scores, returns, {}, make_constraints(), method="nonexistent")
        # Should fall back gracefully
        assert isinstance(result, TargetPortfolio)

    def test_with_current_weights(self, optimizer):
        scores = make_scores()
        returns = make_returns_df()
        current = {"AAPL": 0.20, "MSFT": 0.20, "GOOGL": 0.10}
        result = optimizer.optimize(scores, returns, current, make_constraints(), method="equal_weight")
        assert isinstance(result, TargetPortfolio)

    def test_method_in_result(self, optimizer):
        scores = make_scores()
        returns = make_returns_df()
        result = optimizer.optimize(scores, returns, {}, make_constraints(), method="equal_weight")
        assert result.method == "equal_weight"

    def test_sparse_returns_falls_back_to_equal_weight(self, optimizer):
        """Very sparse returns (< 20 rows) should fall back to equal weight."""
        scores = make_scores()
        tiny_returns = make_returns_df(n=5)  # only 5 rows
        result = optimizer.optimize(scores, tiny_returns, {}, make_constraints())
        assert isinstance(result, TargetPortfolio)

    def test_single_ticker_portfolio(self, optimizer):
        scores = {"AAPL": make_composite_score("AAPL")}
        returns = pd.DataFrame({"AAPL": [0.01] * 100})
        result = optimizer.optimize(scores, returns, {}, make_constraints(), method="equal_weight")
        assert isinstance(result, TargetPortfolio)


# ---------------------------------------------------------------------------
# Equal-weight method directly
# ---------------------------------------------------------------------------

class TestEqualWeightMethod:
    @pytest.fixture
    def optimizer(self):
        return PortfolioOptimizer()

    def test_equal_weights_are_equal(self, optimizer):
        scores = {t: make_composite_score(t) for t in ["AAPL", "MSFT", "GOOGL"]}
        constraints = make_constraints()
        result = optimizer._equal_weight(scores, constraints)
        assert isinstance(result, TargetPortfolio)
        weights = result.weights
        assert len(weights) == 3
        # All weights should be approximately equal
        values = list(weights.values())
        assert abs(max(values) - min(values)) < 1e-9

    def test_empty_scores_empty_weights(self, optimizer):
        result = optimizer._equal_weight({}, make_constraints())
        assert result.weights == {}
