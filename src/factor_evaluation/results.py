"""Frozen parameter and result containers plus canonical table schemas."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

METHOD_VERSION: str = "1.0"

# Canonical column orders
DAILY_COLUMNS: tuple[str, ...] = (
    "n_eligible",
    "n_factor",
    "n_pairs",
    "n_unique",
    "factor_coverage",
    "label_coverage",
    "factor_mean",
    "factor_std",
    "p01",
    "p50",
    "p99",
    "ic",
    "spread",
    "monotonicity",
    "ic_reason",
    "spread_reason",
    "monotonicity_reason",
)

BY_GROUP_COLUMNS: tuple[str, ...] = (
    "n_members",
    "n_returns",
    "mean_return",
    "reason",
)

SCHEDULE_COLUMNS: tuple[str, ...] = (
    "execution_date",
    "reason",
)

GROUPS_COLUMNS: tuple[str, ...] = (
    "start_value",
    "pre_trade_value",
    "gross_return",
    "buy_value",
    "sell_value",
    "buy_ratio",
    "sell_ratio",
    "traded_ratio",
    "fee",
    "fee_rate",
    "net_return",
    "gross_nav",
    "net_nav",
    "n_selected",
    "n_held",
    "cash_weight",
    "reason",
)

REBALANCES_COLUMNS: tuple[str, ...] = (
    "decision_date",
    "pre_value",
    "target_weight",
    "post_value",
    "trade_value",
    "fee",
)

RELATIVE_COLUMNS: tuple[str, ...] = (
    "benchmark_return",
    "benchmark_nav",
    "high_active",
    "low_active",
    "selected_active",
    "selected_relative_nav",
    "high_minus_low",
    "reason",
)

ISSUES_COLUMNS: tuple[str, ...] = ("reason",)

PORTFOLIO_SUMMARY_COLUMNS: tuple[str, ...] = (
    "n_periods",
    "cash_periods",
    "gross_total_return",
    "total_return",
    "cagr",
    "volatility",
    "max_drawdown",
    "sharpe",
    "benchmark_total_return",
    "active_total_difference",
    "relative_total_return",
    "tracking_error",
    "information_ratio",
    "traded_ratio_sum",
    "fee_sum",
    "cost_drag",
    "path_reason",
    "annual_reason",
    "sharpe_reason",
    "relative_reason",
    "ir_reason",
)


@dataclass(frozen=True, slots=True)
class EvaluationParameters:
    """Immutable record of explicit statistical evaluation parameters."""

    entry_shift: int
    horizon: int
    method: Literal["rank", "pearson"]
    min_observations: int
    min_dates: int
    groups: int
    nw_lags: int
    method_version: str = METHOD_VERSION


@dataclass(frozen=True, slots=True)
class EvaluationSummary:
    """Immutable summary statistics and availability reasons for ``evaluate``."""

    n_dates: int
    n_ic: int
    n_spread: int
    ic_mean: float
    ic_std: float
    ic_ir: float
    ic_positive_ratio: float
    nw_t: float
    nw_p: float
    spread_mean: float
    ic_reason: str | None
    ir_reason: str | None
    nw_reason: str | None
    spread_reason: str | None


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Immutable container returned by ``evaluate``."""

    parameters: EvaluationParameters
    daily: pd.DataFrame
    by_group: pd.DataFrame
    summary: EvaluationSummary


@dataclass(frozen=True, slots=True)
class PortfolioParameters:
    """Immutable record of explicit portfolio path parameters."""

    decision_dates: tuple[pd.Timestamp, ...]
    entry_shift: int
    groups: int
    min_members: int
    direction: Literal["high", "low"]
    buy_cost_bps: float
    sell_cost_bps: float
    first_execution: pd.Timestamp | None
    end_date: pd.Timestamp
    method_version: str = METHOD_VERSION


@dataclass(frozen=True, slots=True)
class PortfolioResult:
    """Immutable container returned by ``factor_portfolios``."""

    parameters: PortfolioParameters
    schedule: pd.DataFrame
    groups: pd.DataFrame
    rebalances: pd.DataFrame
    relative: pd.DataFrame
    issues: pd.DataFrame


def empty_groups_frame() -> pd.DataFrame:
    """Create an empty ``groups`` table with canonical index and dtypes."""
    index = pd.MultiIndex(
        levels=[
            pd.DatetimeIndex([], dtype="datetime64[ns]"),
            pd.Index([], dtype="int64"),
        ],
        codes=[[], []],
        names=["date", "group"],
    )
    data: dict[str, pd.Series] = {}
    for col in GROUPS_COLUMNS:
        if col in ("n_selected", "n_held"):
            data[col] = pd.Series(dtype="Int64", index=index)
        elif col == "reason":
            data[col] = pd.Series(dtype="string", index=index)
        else:
            data[col] = pd.Series(dtype="float64", index=index)
    return pd.DataFrame(data, index=index)


def empty_rebalances_frame() -> pd.DataFrame:
    """Create an empty ``rebalances`` table with canonical index and dtypes."""
    index = pd.MultiIndex(
        levels=[
            pd.DatetimeIndex([], dtype="datetime64[ns]"),
            pd.Index([], dtype="int64"),
            pd.Index([], dtype="object"),
        ],
        codes=[[], [], []],
        names=["date", "group", "symbol"],
    )
    data: dict[str, pd.Series] = {
        "decision_date": pd.Series(dtype="datetime64[ns]", index=index),
        "pre_value": pd.Series(dtype="float64", index=index),
        "target_weight": pd.Series(dtype="float64", index=index),
        "post_value": pd.Series(dtype="float64", index=index),
        "trade_value": pd.Series(dtype="float64", index=index),
        "fee": pd.Series(dtype="float64", index=index),
    }
    return pd.DataFrame(data, index=index)


def empty_relative_frame() -> pd.DataFrame:
    """Create an empty ``relative`` table with canonical index and dtypes."""
    index = pd.DatetimeIndex([], dtype="datetime64[ns]", name="date")
    data: dict[str, pd.Series] = {}
    for col in RELATIVE_COLUMNS:
        if col == "reason":
            data[col] = pd.Series(dtype="string", index=index)
        else:
            data[col] = pd.Series(dtype="float64", index=index)
    return pd.DataFrame(data, index=index)


def empty_issues_frame() -> pd.DataFrame:
    """Create an empty ``issues`` table with canonical index and dtypes."""
    index = pd.MultiIndex(
        levels=[
            pd.DatetimeIndex([], dtype="datetime64[ns]"),
            pd.Index([], dtype="int64"),
            pd.Index([], dtype="object"),
        ],
        codes=[[], [], []],
        names=["date", "group", "symbol"],
    )
    return pd.DataFrame(
        {"reason": pd.Series(dtype="string", index=index)},
        index=index,
    )
