"""Unit tests for factor_portfolios() and summarize_portfolios() (P01-P10, architecture)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from factor_evaluation import factor_portfolios, summarize_portfolios
from factor_evaluation.results import (
    GROUPS_COLUMNS,
    ISSUES_COLUMNS,
    PORTFOLIO_SUMMARY_COLUMNS,
    REBALANCES_COLUMNS,
    RELATIVE_COLUMNS,
    SCHEDULE_COLUMNS,
)


def _simple_setup():
    days = pd.bdate_range("2024-01-02", periods=5, name="date")
    syms = pd.Index(list("ABCD"), name="symbol")
    x = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]] * 5, index=days, columns=syms)
    r1 = pd.DataFrame(
        [
            [np.nan, np.nan, np.nan, np.nan],
            [0.01, 0.02, 0.03, 0.04],
            [0.02, -0.01, 0.01, 0.03],
            [-0.01, 0.01, 0.02, 0.00],
            [0.00, 0.01, -0.01, 0.02],
        ],
        index=days,
        columns=syms,
    )
    elig = pd.DataFrame(True, index=days, columns=syms)
    bench = pd.Series([np.nan, 0.01, 0.01, 0.005, 0.005], index=days)
    return x, r1, elig, bench


def test_p01_entry_shift_zero_vs_one_and_schedule_boundaries():
    days = pd.bdate_range("2024-01-02", periods=3, name="date")
    syms = pd.Index(["A", "B"], name="symbol")
    # Prices: 100 -> 110 (+10%) -> 99 (-10%) for B; flat for A
    prices = pd.DataFrame({"A": [100.0, 100.0, 100.0], "B": [100.0, 110.0, 99.0]}, index=days)
    r1 = prices.pct_change(fill_method=None)
    x = pd.DataFrame([[1.0, 2.0]] * 3, index=days, columns=syms)
    elig = pd.DataFrame(True, index=days, columns=syms)
    bench = pd.Series([np.nan, 0.0, 0.0], index=days)

    # s=1: decide on day 0, enter at close of day 1, earn day 2 (-10%), never earn day 1 (+10%)
    p1 = factor_portfolios(
        x,
        asset_returns=r1,
        eligible=elig,
        decision_dates=days,
        entry_shift=1,
        groups=2,
        min_members=1,
        direction="high",
        benchmark_returns=bench,
        buy_cost_bps=0.0,
        sell_cost_bps=0.0,
    )
    assert list(p1.schedule["reason"]) == [pd.NA, "NO_HOLDING_PERIOD", "OUT_OF_RANGE"]
    assert pd.isna(p1.schedule.loc[days[2], "execution_date"])
    g2 = p1.groups.xs(2, level="group")
    assert list(g2.index) == [days[1], days[2]]
    np.testing.assert_allclose(g2["net_return"], [0.0, -0.10], atol=1e-12)
    np.testing.assert_allclose(g2["net_nav"], [1.0, 0.90], atol=1e-12)

    # s=0: enter on day 0, earn +10% on day 1 and -10% on day 2
    p0 = factor_portfolios(
        x,
        asset_returns=r1,
        eligible=elig,
        decision_dates=days[:1],
        entry_shift=0,
        groups=2,
        min_members=1,
        direction="high",
        benchmark_returns=bench,
        buy_cost_bps=0.0,
        sell_cost_bps=0.0,
    )
    g2_s0 = p0.groups.xs(2, level="group")
    np.testing.assert_allclose(g2_s0["net_nav"], [1.0, 1.10, 0.99], atol=1e-12)


def test_p03_p04_asymmetric_costs_conservation_and_drift():
    days = pd.bdate_range("2024-01-02", periods=4, name="date")
    syms = pd.Index(["Z", "A", "M", "B"], name="symbol")  # intentionally unsorted columns
    x = pd.DataFrame(
        [
            [1.0, 2.0, 3.0, 4.0],  # day 0: g1={Z,A}, g2={M,B}
            [1.0, 2.0, 3.0, 4.0],  # day 1: same members after drift
            [4.0, 3.0, 2.0, 1.0],  # day 2: full rotation
            [4.0, 3.0, 2.0, 1.0],
        ],
        index=days,
        columns=syms,
    )
    r1 = pd.DataFrame(
        [
            [np.nan] * 4,
            [0.0, 0.0, 0.20, 0.0],  # M rises 20%, B flat -> drift
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        index=days,
        columns=syms,
    )
    elig = pd.DataFrame(True, index=days, columns=syms)
    bench = pd.Series([np.nan, 0.0, 0.0, 0.0], index=days)

    p = factor_portfolios(
        x,
        asset_returns=r1,
        eligible=elig,
        decision_dates=days[:3],
        entry_shift=0,
        groups=2,
        min_members=2,
        direction="high",
        benchmark_returns=bench,
        buy_cost_bps=10.0,
        sell_cost_bps=25.0,
    )

    # Check schemas and ascending symbol sort order in rebalances
    assert list(p.schedule.columns) == list(SCHEDULE_COLUMNS)
    assert list(p.groups.columns) == list(GROUPS_COLUMNS)
    assert list(p.rebalances.columns) == list(REBALANCES_COLUMNS)
    assert list(p.relative.columns) == list(RELATIVE_COLUMNS)
    assert list(p.issues.columns) == list(ISSUES_COLUMNS)
    assert p.rebalances.index.is_monotonic_increasing

    # Verify per-day conservation equations on every group and day
    for (dt, g), row in p.groups.iterrows():
        np.testing.assert_allclose(
            row["gross_return"] - row["net_return"],
            row["fee"] / row["start_value"],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            row["net_nav"], row["pre_trade_value"] - row["fee"], atol=1e-12
        )
        # Rebalance detail fees sum to daily group fee
        if (dt, g) in p.rebalances.index:
            sub = p.rebalances.loc[(dt, g)]
            np.testing.assert_allclose(sub["fee"].sum(), row["fee"], atol=1e-12)
            np.testing.assert_allclose(
                sub["post_value"].sum() + row["net_nav"] * row["cash_weight"],
                row["net_nav"],
                atol=1e-12,
            )


def test_p05_below_min_members_and_recovery_to_equity():
    days = pd.bdate_range("2024-01-02", periods=5, name="date")
    syms = pd.Index(list("ABCD"), name="symbol")
    x = pd.DataFrame(
        [
            [1.0, 2.0, 3.0, 4.0],        # day 0: g1=2, g2=2 -> invest
            [1.0, 2.0, np.nan, 4.0],     # day 1: g1=1 (< min_members=2) -> g1 goes to cash, g2=2
            [1.0, 2.0, 3.0, 4.0],        # day 2: g2 recovers -> re-enter with buy cost
            [1.0, 2.0, 3.0, 4.0],
            [1.0, 2.0, 3.0, 4.0],
        ],
        index=days,
        columns=syms,
    )
    r1 = pd.DataFrame(0.0, index=days, columns=syms)
    elig = pd.DataFrame(True, index=days, columns=syms)
    bench = pd.Series(0.0, index=days)

    p = factor_portfolios(
        x,
        asset_returns=r1,
        eligible=elig,
        decision_dates=days[:3],
        entry_shift=0,
        groups=2,
        min_members=2,
        direction="high",
        benchmark_returns=bench,
        buy_cost_bps=10.0,
        sell_cost_bps=20.0,
    )
    g1 = p.groups.xs(1, level="group")
    assert g1.loc[days[1], "reason"] == "BELOW_MIN_MEMBERS"
    assert g1.loc[days[1], "n_selected"] == 1
    assert g1.loc[days[1], "n_held"] == 0
    assert g1.loc[days[1], "cash_weight"] == 1.0
    # Day 2: holding period 1->2 was cash (gross_return = 0), then re-entered with buy fee
    assert g1.loc[days[2], "gross_return"] == 0.0
    assert g1.loc[days[2], "n_held"] == 2
    assert g1.loc[days[2], "fee"] > 0.0

    summ = summarize_portfolios(p, periods_per_year=252, risk_free_annual=0.0, min_periods=2)
    assert list(summ.columns) == list(PORTFOLIO_SUMMARY_COLUMNS)
    assert summ.loc[1, "n_periods"] == 4
    assert summ.loc[1, "cash_periods"] == 1
    assert pd.isna(summ.loc[1, "path_reason"])


def test_p06_missing_held_vs_unheld_return():
    x, r1, elig, bench = _simple_setup()
    # Day 2: C (held by group 2) has NaN return, even on a rebalance day that would sell C
    r_bad = r1.copy()
    r_bad.loc[x.index[2], "C"] = np.nan

    p = factor_portfolios(
        x,
        asset_returns=r_bad,
        eligible=elig,
        decision_dates=x.index[:3],
        entry_shift=0,
        groups=2,
        min_members=2,
        direction="high",
        benchmark_returns=bench,
        buy_cost_bps=0.0,
        sell_cost_bps=0.0,
    )
    g2 = p.groups.xs(2, level="group")
    assert g2.loc[x.index[2], "reason"] == "MISSING_HELD_RETURN"
    assert g2.loc[x.index[3], "reason"] == "TERMINATED"
    assert g2.loc[x.index[4], "reason"] == "TERMINATED"
    assert pd.notna(g2.loc[x.index[2], "start_value"])
    assert pd.isna(g2.loc[x.index[2], "pre_trade_value"])
    assert (x.index[2], 2, "C") in p.issues.index
    assert p.relative.loc[x.index[2], "reason"] == "PATH_INCOMPLETE"

    # Group 1 (holds A, B) is completely unaffected
    g1 = p.groups.xs(1, level="group")
    assert g1["reason"].isna().all()

    summ = summarize_portfolios(p, periods_per_year=252, risk_free_annual=0.0, min_periods=2)
    assert summ.loc[2, "path_reason"] == "MISSING_HELD_RETURN"
    assert summ.loc[2, "n_periods"] == 1
    assert pd.isna(summ.loc[2, "total_return"])
    assert pd.isna(summ.loc[1, "path_reason"])
    assert pd.notna(summ.loc[1, "total_return"])


def test_p07_single_asset_zero_vs_full_group_insolvency():
    x, r1, elig, bench = _simple_setup()
    r_crash = r1.copy()
    # Single asset C goes to -100% on day 1 -> group 2 survives on D
    r_crash.loc[x.index[1], "C"] = -1.0
    # Both A and B go to -100% on day 2 -> group 1 becomes insolvent
    r_crash.loc[x.index[2], ["A", "B"]] = -1.0

    p = factor_portfolios(
        x,
        asset_returns=r_crash,
        eligible=elig,
        decision_dates=x.index[:1],
        entry_shift=0,
        groups=2,
        min_members=2,
        direction="high",
        benchmark_returns=bench,
        buy_cost_bps=0.0,
        sell_cost_bps=0.0,
    )
    g2 = p.groups.xs(2, level="group")
    assert g2["reason"].isna().all()
    assert g2.loc[x.index[1], "n_held"] == 1  # C is zero, D remains positive

    g1 = p.groups.xs(1, level="group")
    assert g1.loc[x.index[2], "reason"] == "INSOLVENT"
    assert g1.loc[x.index[2], "net_return"] == -1.0
    assert g1.loc[x.index[2], "net_nav"] == 0.0
    assert g1.loc[x.index[2], "n_held"] == 0
    assert pd.isna(g1.loc[x.index[2], "cash_weight"])
    assert g1.loc[x.index[3], "reason"] == "TERMINATED"

    summ = summarize_portfolios(p, periods_per_year=252, risk_free_annual=0.0, min_periods=2)
    assert summ.loc[1, "path_reason"] == "INSOLVENT"
    assert summ.loc[1, "total_return"] == -1.0
    assert summ.loc[1, "max_drawdown"] == -1.0
    assert pd.isna(summ.loc[1, "cagr"])
    assert summ.loc[1, "annual_reason"] == "INSOLVENT"


def test_p08_benchmark_gaps_and_zero_tracking_error():
    x, r1, elig, bench = _simple_setup()
    bench_gap = bench.copy()
    bench_gap.iloc[2] = np.nan

    p = factor_portfolios(
        x,
        asset_returns=r1,
        eligible=elig,
        decision_dates=x.index[:1],
        entry_shift=0,
        groups=2,
        min_members=2,
        direction="high",
        benchmark_returns=bench_gap,
        buy_cost_bps=0.0,
        sell_cost_bps=0.0,
    )
    # Day 2 active is NaN, day 3 active recovers, cumulative benchmark_nav stays NaN from day 2 onward
    assert pd.isna(p.relative.loc[x.index[2], "high_active"])
    assert pd.notna(p.relative.loc[x.index[3], "high_active"])
    assert pd.isna(p.relative.loc[x.index[2], "benchmark_nav"])
    assert pd.isna(p.relative.loc[x.index[3], "benchmark_nav"])
    assert p.relative.loc[x.index[2], "reason"] == "BENCHMARK_GAP"

    summ = summarize_portfolios(p, periods_per_year=252, risk_free_annual=0.0, min_periods=2)
    assert summ.loc[2, "relative_reason"] == "BENCHMARK_GAP"
    assert summ.loc[2, "ir_reason"] == "BENCHMARK_GAP"
    assert pd.notna(summ.loc[2, "total_return"])
    assert pd.isna(summ.loc[2, "information_ratio"])

    # Zero tracking error when benchmark == portfolio returns
    p_same = factor_portfolios(
        x,
        asset_returns=r1,
        eligible=elig,
        decision_dates=x.index[:1],
        entry_shift=0,
        groups=2,
        min_members=2,
        direction="high",
        benchmark_returns=p.groups.xs(2, level="group")["net_return"].reindex(x.index),
        buy_cost_bps=0.0,
        sell_cost_bps=0.0,
    )
    summ_same = summarize_portfolios(
        p_same, periods_per_year=252, risk_free_annual=0.0, min_periods=2
    )
    assert summ_same.loc[2, "tracking_error"] == 0.0
    assert pd.isna(summ_same.loc[2, "information_ratio"])
    assert summ_same.loc[2, "ir_reason"] == "ZERO_TRACKING_ERROR"


def test_p09_direction_switch_and_entry_cost_zero_price_vol():
    x, _, elig, bench = _simple_setup()
    r_flat = pd.DataFrame(0.0, index=x.index, columns=x.columns)

    p_high = factor_portfolios(
        x,
        asset_returns=r_flat,
        eligible=elig,
        decision_dates=x.index[:1],
        entry_shift=0,
        groups=2,
        min_members=2,
        direction="high",
        benchmark_returns=bench * 0.0,
        buy_cost_bps=10.0,
        sell_cost_bps=0.0,
    )
    p_low = factor_portfolios(
        x,
        asset_returns=r_flat,
        eligible=elig,
        decision_dates=x.index[:1],
        entry_shift=0,
        groups=2,
        min_members=2,
        direction="low",
        benchmark_returns=bench * 0.0,
        buy_cost_bps=10.0,
        sell_cost_bps=0.0,
    )
    # Groups table identical regardless of direction
    pd.testing.assert_frame_equal(p_high.groups, p_low.groups)
    # Initial fee folded into first holding period (u[0] = 1/1.001 - 1, u[1:] = 0) -> n_periods = 4, not 5
    summ = summarize_portfolios(p_high, periods_per_year=252, risk_free_annual=0.0, min_periods=2)
    assert summ.loc[2, "n_periods"] == 4
    expected_nav = 1.0 / 1.001
    np.testing.assert_allclose(summ.loc[2, "total_return"], expected_nav - 1.0, atol=1e-12)
    np.testing.assert_allclose(summ.loc[2, "max_drawdown"], expected_nav - 1.0, atol=1e-12)
    np.testing.assert_allclose(summ.loc[2, "cagr"], expected_nav ** (252 / 4) - 1.0, atol=1e-12)


def test_p10_all_executions_out_of_range_returns_empty_schemas():
    x, r1, elig, bench = _simple_setup()
    p = factor_portfolios(
        x,
        asset_returns=r1,
        eligible=elig,
        decision_dates=x.index[-2:],
        entry_shift=1,
        groups=3,
        min_members=1,
        direction="high",
        benchmark_returns=bench,
        buy_cost_bps=0.0,
        sell_cost_bps=0.0,
    )
    assert p.parameters.first_execution is None
    assert p.groups.empty and list(p.groups.columns) == list(GROUPS_COLUMNS)
    assert p.rebalances.empty and list(p.rebalances.columns) == list(REBALANCES_COLUMNS)
    assert p.relative.empty and list(p.relative.columns) == list(RELATIVE_COLUMNS)
    assert p.issues.empty and list(p.issues.columns) == list(ISSUES_COLUMNS)
    summ = summarize_portfolios(p, periods_per_year=252, risk_free_annual=0.0, min_periods=2)
    assert len(summ) == 3
    assert (summ["path_reason"] == "NO_EXECUTION").all()


def test_private_modules_never_import_root_package():
    src_dir = Path(__file__).resolve().parents[2] / "src" / "factor_evaluation"
    for path in src_dir.glob("_*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "factor_evaluation":
                raise AssertionError(f"{path.name} imports from root package factor_evaluation")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "factor_evaluation":
                        raise AssertionError(f"{path.name} imports root package factor_evaluation")
