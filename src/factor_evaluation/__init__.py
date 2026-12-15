"""Cross-sectional equity factor evaluation library (v1.0)."""

from __future__ import annotations

from factor_evaluation.performance import summarize_portfolios
from factor_evaluation.portfolios import factor_portfolios
from factor_evaluation.results import (
    EvaluationParameters,
    EvaluationResult,
    EvaluationSummary,
    PortfolioParameters,
    PortfolioResult,
)
from factor_evaluation.statistics import evaluate

__all__ = [
    "evaluate",
    "factor_portfolios",
    "summarize_portfolios",
    "EvaluationResult",
    "EvaluationParameters",
    "EvaluationSummary",
    "PortfolioResult",
    "PortfolioParameters",
]
