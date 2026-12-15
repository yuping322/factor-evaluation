"""Unit tests for evaluate() statistics, reason priorities, ties, gaps, and isolation (C02-C07, E01)."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from factor_evaluation import (
    EvaluationParameters,
    EvaluationResult,
    EvaluationSummary,
    evaluate,
)
from factor_evaluation.results import BY_GROUP_COLUMNS, DAILY_COLUMNS


def _make_panels():
    days = pd.bdate_range("2024-01-02", periods=4, name="date")
    syms = pd.Index(list("ABCD"), name="symbol")
    x = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]] * 4, index=days, columns=syms)
    y = (
        pd.DataFrame(
            [[1, 2, 3, 4], [4, 3, 2, 1], [1, 3, 2, 4], [np.nan] * 4],
            index=days,
            columns=syms,
        )
        / 100.0
    )
    return x, y, x.notna()


def test_schema_dtypes_and_frozen_containers():
    x, y, pool = _make_panels()
    res = evaluate(
        x,
        forward_returns=y,
        eligible=pool,
        entry_shift=0,
        horizon=1,
        method="rank",
        min_observations=4,
        min_dates=3,
        groups=2,
        nw_lags=0,
    )
    assert isinstance(res, EvaluationResult)
    assert isinstance(res.parameters, EvaluationParameters)
    assert isinstance(res.summary, EvaluationSummary)
    assert list(res.daily.columns) == list(DAILY_COLUMNS)
    assert list(res.by_group.columns) == list(BY_GROUP_COLUMNS)
    assert res.daily.index.name == "date"
    assert list(res.by_group.index.names) == ["date", "group"]
    assert res.daily["n_eligible"].dtype == np.dtype("int64")
    assert res.daily["ic"].dtype == np.dtype("float64")
    assert res.daily["ic_reason"].dtype == pd.StringDtype()
    assert res.by_group["n_members"].dtype == np.dtype("int64")
    assert res.by_group["mean_return"].dtype == np.dtype("float64")
    assert res.by_group["reason"].dtype == pd.StringDtype()

    with pytest.raises(FrozenInstanceError):
        res.summary.ic_mean = 0.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        res.parameters.groups = 5  # type: ignore[misc]


def test_c02_no_eligible_no_factor_too_few_pairs():
    days = pd.bdate_range("2024-01-02", periods=3, name="date")
    syms = pd.Index(list("ABCD"), name="symbol")
    x = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]] * 3, index=days, columns=syms)
    y = pd.DataFrame([[0.01, 0.02, 0.03, 0.04]] * 3, index=days, columns=syms)
    pool = pd.DataFrame(True, index=days, columns=syms)

    # Row 0: no eligible; Row 1: no factor; Row 2: all returns missing
    pool.iloc[0] = False
    x.iloc[1] = np.nan
    y.iloc[2] = np.nan

    res = evaluate(
        x,
        forward_returns=y,
        eligible=pool,
        entry_shift=0,
        horizon=1,
        method="rank",
        min_observations=2,
        min_dates=2,
        groups=2,
        nw_lags=0,
    )
    assert list(res.daily["ic_reason"]) == ["NO_ELIGIBLE", "NO_FACTOR", "TOO_FEW_PAIRS"]
    assert np.isnan(res.daily.loc[days[0], "factor_coverage"])
    assert np.isnan(res.daily.loc[days[0], "label_coverage"])
    assert res.daily.loc[days[1], "factor_coverage"] == 0.0
    assert np.isnan(res.daily.loc[days[1], "label_coverage"])
    assert res.daily.loc[days[2], "factor_coverage"] == 1.0
    assert res.daily.loc[days[2], "label_coverage"] == 0.0
    assert res.summary.ic_reason == "TOO_FEW_DATES"
    assert res.summary.spread_reason == "TOO_FEW_DATES"


def test_c03_constant_returns_constant_factor_and_exact_threshold():
    days = pd.bdate_range("2024-01-02", periods=3, name="date")
    syms = pd.Index(list("ABCD"), name="symbol")
    x = pd.DataFrame(
        [[1.0, 2.0, 3.0, 4.0], [5.0, 5.0, 5.0, 5.0], [1.0, 1.0 + 1e-16, 1.0 + 2e-16, 1.0]],
        index=days,
        columns=syms,
    )
    y = pd.DataFrame(
        [[0.02, 0.02, 0.02, 0.02], [0.01, 0.02, 0.03, 0.04], [0.01, 0.02, 0.03, 0.04]],
        index=days,
        columns=syms,
    )
    pool = pd.DataFrame(True, index=days, columns=syms)

    res = evaluate(
        x,
        forward_returns=y,
        eligible=pool,
        entry_shift=0,
        horizon=1,
        method="rank",
        min_observations=4,  # exact match to 4 symbols
        min_dates=2,
        groups=2,
        nw_lags=0,
    )
    # Day 0: constant returns -> IC is CONSTANT_INPUT, but spread is valid 0.0 and monotonicity is CONSTANT_GROUP_RETURNS
    assert res.daily.loc[days[0], "ic_reason"] == "CONSTANT_INPUT"
    assert np.isnan(res.daily.loc[days[0], "ic"])
    assert res.daily.loc[days[0], "spread"] == 0.0
    assert pd.isna(res.daily.loc[days[0], "spread_reason"])
    assert res.daily.loc[days[0], "monotonicity_reason"] == "CONSTANT_GROUP_RETURNS"

    # Day 1 & Day 2: constant and near-constant factor -> no groups formed
    for d in (days[1], days[2]):
        assert res.daily.loc[d, "ic_reason"] == "CONSTANT_INPUT"
        assert res.daily.loc[d, "spread_reason"] == "CONSTANT_INPUT"
        assert (res.by_group.loc[d, "n_members"] == 0).all()


def test_c04_column_shuffle_ties_and_out_of_pool_extremes():
    x, y, pool = _make_panels()
    x.iloc[0] = [1.0, 2.0, 2.0, 3.0]
    # Add out-of-pool extreme security
    x["OUT"] = [1e9, -1e9, 1e9, 0.0]
    y["OUT"] = [5.0, -0.9, 2.0, np.nan]
    pool["OUT"] = False

    base = evaluate(
        x.iloc[:, :4],
        forward_returns=y.iloc[:, :4],
        eligible=pool.iloc[:, :4],
        entry_shift=0,
        horizon=1,
        method="rank",
        min_observations=4,
        min_dates=3,
        groups=2,
        nw_lags=0,
    )
    perm = ["OUT", "C", "A", "D", "B"]
    shuffled = evaluate(
        x[perm],
        forward_returns=y[perm],
        eligible=pool[perm],
        entry_shift=0,
        horizon=1,
        method="rank",
        min_observations=4,
        min_dates=3,
        groups=2,
        nw_lags=0,
    )
    pd.testing.assert_frame_equal(base.daily, shuffled.daily)
    pd.testing.assert_frame_equal(base.by_group, shuffled.by_group)
    assert (base.summary.n_dates, base.summary.n_ic, base.summary.n_spread) == (
        shuffled.summary.n_dates,
        shuffled.summary.n_ic,
        shuffled.summary.n_spread,
    )
    np.testing.assert_allclose(
        [
            base.summary.ic_mean,
            base.summary.ic_std,
            base.summary.ic_ir,
            base.summary.ic_positive_ratio,
            base.summary.nw_t,
            base.summary.nw_p,
            base.summary.spread_mean,
        ],
        [
            shuffled.summary.ic_mean,
            shuffled.summary.ic_std,
            shuffled.summary.ic_ir,
            shuffled.summary.ic_positive_ratio,
            shuffled.summary.nw_t,
            shuffled.summary.nw_p,
            shuffled.summary.spread_mean,
        ],
        rtol=1e-9,
        atol=1e-12,
        equal_nan=True,
    )


def test_c05_internal_gap_vs_leading_trailing_gaps():
    days = pd.bdate_range("2024-01-02", periods=5, name="date")
    syms = pd.Index(list("ABCD"), name="symbol")
    x = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]] * 5, index=days, columns=syms)
    y = pd.DataFrame(
        [
            [np.nan] * 4,           # leading gap (stripped)
            [0.01, 0.02, 0.03, 0.04],  # IC = +1
            [np.nan] * 4,           # internal gap!
            [0.01, 0.03, 0.02, 0.04],  # IC = +0.8
            [np.nan] * 4,           # trailing gap (stripped)
        ],
        index=days,
        columns=syms,
    )
    pool = pd.DataFrame(True, index=days, columns=syms)

    res = evaluate(
        x,
        forward_returns=y,
        eligible=pool,
        entry_shift=0,
        horizon=1,
        method="rank",
        min_observations=4,
        min_dates=2,
        groups=2,
        nw_lags=0,
    )
    assert res.summary.n_ic == 2
    assert res.summary.ic_reason is None
    assert res.summary.ir_reason is None
    assert res.summary.nw_reason == "IC_GAP"
    assert math.isnan(res.summary.nw_t) and math.isnan(res.summary.nw_p)

    # Leading & trailing gaps ONLY (no internal gap) -> NW succeeds
    y_no_internal = y.copy()
    y_no_internal.iloc[2] = [0.04, 0.03, 0.02, 0.01]
    res2 = evaluate(
        x,
        forward_returns=y_no_internal,
        eligible=pool,
        entry_shift=0,
        horizon=1,
        method="rank",
        min_observations=4,
        min_dates=2,
        groups=2,
        nw_lags=0,
    )
    assert res2.summary.nw_reason is None
    assert math.isfinite(res2.summary.nw_t) and math.isfinite(res2.summary.nw_p)


def test_c06_zero_ic_std_lags_too_long_and_non_degenerate_zero_mean():
    days = pd.bdate_range("2024-01-02", periods=4, name="date")
    syms = pd.Index(list("ABCD"), name="symbol")
    x = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]] * 4, index=days, columns=syms)
    pool = pd.DataFrame(True, index=days, columns=syms)

    # Constant IC = 1.0 every day -> ZERO_IC_STD
    y_const_ic = pd.DataFrame([[0.01, 0.02, 0.03, 0.04]] * 4, index=days, columns=syms)
    res_const = evaluate(
        x,
        forward_returns=y_const_ic,
        eligible=pool,
        entry_shift=0,
        horizon=1,
        method="rank",
        min_observations=4,
        min_dates=3,
        groups=2,
        nw_lags=0,
    )
    assert res_const.summary.ic_reason is None
    assert np.isclose(res_const.summary.ic_mean, 1.0)
    assert res_const.summary.ir_reason == "ZERO_IC_STD"
    assert res_const.summary.nw_reason == "ZERO_IC_STD"

    # Lags too long (n_ic = 4, nw_lags = 3 -> n_ic <= nw_lags + 1)
    y_var = pd.DataFrame(
        [
            [0.01, 0.02, 0.03, 0.04],
            [0.04, 0.03, 0.02, 0.01],
            [0.01, 0.02, 0.03, 0.04],
            [0.04, 0.03, 0.02, 0.01],
        ],
        index=days,
        columns=syms,
    )
    res_lags = evaluate(
        x,
        forward_returns=y_var,
        eligible=pool,
        entry_shift=0,
        horizon=1,
        method="rank",
        min_observations=4,
        min_dates=2,
        groups=2,
        nw_lags=3,
    )
    assert res_lags.summary.nw_reason == "LAGS_TOO_LONG"

    # Non-degenerate zero-mean IC (+1, -1, +1, -1) with L=0 -> valid t=0.0, p=1.0
    res_zero = evaluate(
        x,
        forward_returns=y_var,
        eligible=pool,
        entry_shift=0,
        horizon=1,
        method="rank",
        min_observations=4,
        min_dates=2,
        groups=2,
        nw_lags=0,
    )
    assert res_zero.summary.nw_reason is None
    assert np.isclose(res_zero.summary.nw_t, 0.0)
    assert np.isclose(res_zero.summary.nw_p, 1.0)


def test_c07_rank_vs_pearson_and_sign_flip():
    x, y, pool = _make_panels()
    x_exp = np.exp(x)
    opts = {
        "forward_returns": y,
        "eligible": pool,
        "entry_shift": 0,
        "horizon": 1,
        "min_observations": 4,
        "min_dates": 3,
        "groups": 2,
        "nw_lags": 0,
    }
    r1 = evaluate(x, method="rank", **opts)
    r2 = evaluate(x_exp, method="rank", **opts)
    p1 = evaluate(x, method="pearson", **opts)
    p2 = evaluate(x_exp, method="pearson", **opts)
    r_neg = evaluate(-x, method="rank", **opts)

    np.testing.assert_allclose(r1.daily["ic"], r2.daily["ic"], equal_nan=True)
    assert not np.allclose(p1.daily["ic"].dropna(), p2.daily["ic"].dropna())
    np.testing.assert_allclose(r1.daily["ic"], -r_neg.daily["ic"], equal_nan=True)


def test_e01_concurrency_and_result_mutation_isolation():
    x, y, pool = _make_panels()
    opts = {
        "forward_returns": y,
        "eligible": pool,
        "entry_shift": 0,
        "horizon": 1,
        "method": "rank",
        "min_observations": 4,
        "min_dates": 3,
        "groups": 2,
        "nw_lags": 0,
    }
    ref = evaluate(x, **opts)
    # Mutate returned tables aggressively
    ref.daily["ic"] = -999.0
    ref.by_group["mean_return"] = -999.0

    def _run(_):
        return evaluate(x, **opts)

    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_run, range(12)))

    first = results[0]
    for r in results[1:]:
        pd.testing.assert_frame_equal(first.daily, r.daily)
        pd.testing.assert_frame_equal(first.by_group, r.by_group)
        assert first.summary == r.summary
    assert not (first.daily["ic"] == -999.0).any()
