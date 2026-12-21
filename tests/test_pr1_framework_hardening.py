"""Regression and framework-invariant tests for PR #1 audit fixes."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

import factor_evaluation as fe
from factor_evaluation._validate import descending_score_key
from factor_evaluation.overfit import _shift_placebo_summary
from factor_evaluation.portfolios import _project_capped_weights, _solve_constrained_weights


def test_unified_constrained_weights_randomized_invariants() -> None:
    """Simultaneous sell_blocked + buy_blocked + max_weight + max_industry_weight never conflict."""
    rng = np.random.default_rng(2026)
    for _ in range(80):
        n = int(rng.integers(3, 15))
        raw_w = rng.uniform(0.0, 10.0, size=n) * (rng.random(n) > 0.2)
        a_pre = rng.uniform(0.0, 1.0, size=n) * (rng.random(n) > 0.4)
        v_pre = float(a_pre.sum()) + float(rng.uniform(0.0, 0.5))
        if v_pre <= 0.0:
            v_pre = 1.0
        prev_w = a_pre / v_pre
        sb = rng.random(n) < 0.25
        bb = rng.random(n) < 0.25
        max_w = float(rng.choice([0.15, 0.25, 0.4, 1.0]))
        max_iw = float(rng.choice([0.25, 0.4, 0.6]))
        ind = rng.choice(["Tech", "Fin", "Health", "__MISSING__"], size=n)

        lb = np.where(sb & (prev_w > 0.0), prev_w, 0.0)
        ub = np.full(n, max_w, dtype=np.float64)
        ub = np.where(bb, np.minimum(ub, prev_w), ub)
        eff_raw = np.where(bb & (prev_w <= 0.0), 0.0, raw_w)

        w = _solve_constrained_weights(
            eff_raw, lb=lb, ub=ub, industry_codes=ind, max_industry_weight=max_iw
        )
        assert np.all(w >= lb - 1e-12)
        assert np.all(w <= np.maximum(ub, lb) + 1e-12)
        assert float(w.sum()) <= 1.0 + 1e-11
        for c in np.unique(ind):
            cm = ind == c
            c_lb = float(lb[cm].sum())
            assert float(w[cm].sum()) <= max(max_iw, c_lb) + 1e-11


def test_project_capped_weights_respects_industry_cap_even_when_infeasible() -> None:
    """Single-name redistribution and infeasible single-name caps must still respect industry caps."""
    raw = np.array([1.0, 1.0, 1.0])
    ind = np.array(["Tech", "Tech", "Fin"])
    w = _project_capped_weights(raw, max_weight=0.20, industry_codes=ind, max_industry_weight=0.30)
    assert np.all(w <= 0.20 + 1e-12)
    assert float(w[ind == "Tech"].sum()) <= 0.30 + 1e-12
    assert float(w[ind == "Fin"].sum()) <= 0.20 + 1e-12


def test_sell_blocked_preserved_under_fees_and_no_selection() -> None:
    """Sell-blocked holdings must have trade_value >= 0 even under fees and NO_SELECTION."""
    dates = pd.date_range("2024-01-01", periods=4, freq="B")
    cols = ["A", "B", "C", "D"]
    fac = pd.DataFrame(
        [
            [4.0, 3.0, 2.0, 1.0],
            [1.0, 2.0, 3.0, 4.0],
            [np.nan, np.nan, np.nan, np.nan],  # NO_SELECTION
            [1.0, 2.0, 3.0, 4.0],
        ],
        index=dates,
        columns=cols,
    )
    ret = pd.DataFrame(0.0, index=dates, columns=cols)
    elig = pd.DataFrame(True, index=dates, columns=cols)
    bm = pd.Series(0.0, index=dates)
    sb = pd.DataFrame(False, index=dates, columns=cols)
    sb.loc[dates[1], "A"] = True
    sb.loc[dates[2], "A"] = True

    res = fe.factor_portfolios(
        fac,
        asset_returns=ret,
        eligible=elig,
        decision_dates=dates,
        entry_shift=0,
        groups=2,
        min_members=1,
        direction="high",
        benchmark_returns=bm,
        buy_cost_bps=100.0,
        sell_cost_bps=100.0,
        sell_blocked=sb,
    )
    top_reb = res.rebalances.xs(2, level="group")
    for dt in (dates[1], dates[2]):
        row_a = top_reb.loc[(dt, "A")]
        assert float(row_a["trade_value"]) >= -1e-12
        assert float(row_a["post_value"]) >= float(row_a["pre_value"]) - 1e-12


def test_portfolios_mixed_int_nan_industry_and_tie_invariant_rank_buffer() -> None:
    """Integer+NaN industry must not warn/crash, and rank_buffer must be permutation-invariant."""
    dates = pd.date_range("2024-01-01", periods=3, freq="B")
    cols = ["A", "B", "C", "D", "E", "F"]
    fac = pd.DataFrame(
        [
            [10.0, 9.0, 5.0, 4.0, 3.0, 1.0],
            [10.0, 5.0, 5.0, 5.0, 5.0, 1.0],
            [10.0, 5.0, 5.0, 5.0, 5.0, 1.0],
        ],
        index=dates,
        columns=cols,
    )
    ret = pd.DataFrame(0.0, index=dates, columns=cols)
    elig = pd.DataFrame(True, index=dates, columns=cols)
    bm = pd.Series(0.0, index=dates)
    ind = pd.DataFrame([[1.0, 1.0, 2.0, 2.0, np.nan, 3.0]] * 3, index=dates, columns=cols)

    res1 = fe.factor_portfolios(
        fac,
        asset_returns=ret,
        eligible=elig,
        decision_dates=dates,
        entry_shift=0,
        groups=3,
        min_members=1,
        direction="high",
        benchmark_returns=bm,
        buy_cost_bps=0.0,
        sell_cost_bps=0.0,
        industry=ind,
        max_industry_weight=0.60,
        rank_buffer=1,
    )
    perm = list(reversed(cols))
    res2 = fe.factor_portfolios(
        fac[perm],
        asset_returns=ret[perm],
        eligible=elig[perm],
        decision_dates=dates,
        entry_shift=0,
        groups=3,
        min_members=1,
        direction="high",
        benchmark_returns=bm,
        buy_cost_bps=0.0,
        sell_cost_bps=0.0,
        industry=ind[perm],
        max_industry_weight=0.60,
        rank_buffer=1,
    )
    w1 = res1.rebalances.xs(3, level="group").loc[dates[1]]["target_weight"].sort_index()
    w2 = res2.rebalances.xs(3, level="group").loc[dates[1]]["target_weight"].sort_index()
    assert w1.equals(w2)


def test_descending_score_key_and_inf_priority() -> None:
    """+inf must rank FIRST, finite descending, -inf after finite, and NaN last."""
    items = [("nan_f", math.nan), ("neg_inf", -math.inf), ("fin_2", 2.0), ("pos_inf", math.inf)]
    ordered = [nm for nm, _ in sorted(items, key=lambda kv: descending_score_key(kv[1], kv[0]))]
    assert ordered == ["pos_inf", "fin_2", "neg_inf", "nan_f"]

    dates = pd.date_range("2024-01-01", periods=30, freq="B")
    ic_df = pd.DataFrame(
        {"weak": np.arange(30, dtype=float), "perfect": np.arange(30, dtype=float)}, index=dates
    )
    dedup = fe.cluster_deduplicate(
        ic_df, scores={"weak": 1.0, "perfect": math.inf}, mode="ic_series", corr_threshold=0.7
    )
    assert dedup.kept_factors == ("perfect",)


def test_overfit_shift_placebo_z_score_and_override() -> None:
    """_shift_placebo_summary must use signed z-score and shift placebos honor observed_override."""
    sp = _shift_placebo_summary("circular_time", -0.05, [-0.051, -0.049, -0.050, -0.052, -0.048], 5)
    assert abs(sp.z_score) < 1e-9

    rng = np.random.default_rng(7)
    dates = pd.date_range("2024-01-01", periods=30, freq="B")
    cols = [f"S{i}" for i in range(10)]
    fac = pd.DataFrame(rng.normal(size=(30, 10)), index=dates, columns=cols)
    fwd = pd.DataFrame(rng.normal(size=(30, 10)), index=dates, columns=cols)
    r_hi = fe.circular_shift_placebo(
        fac, fwd, n_shifts=10, min_shift=2, min_cross_section=5, observed_override=0.99
    )
    r_lo = fe.circular_shift_placebo(
        fac, fwd, n_shifts=10, min_shift=2, min_cross_section=5, observed_override=0.0001
    )
    assert r_hi.p_value < r_lo.p_value


def test_hygiene_pit_truncation_inf_and_pooled_zero_ratio() -> None:
    """audit_pit_truncation must handle +/-inf cleanly; detect_zero_inflation exposes pooled ratio."""
    dates = pd.date_range("2024-01-01", periods=4, freq="B")
    df_a = pd.DataFrame({"A": [1.0, math.inf, -math.inf, math.nan]}, index=dates)
    ok = fe.audit_pit_truncation(df_a, df_a.copy())
    assert ok.passes and ok.max_abs_diff == 0.0 and ok.n_changed_cells == 0

    df_b = df_a.copy()
    df_b.iloc[1, 0] = -math.inf
    bad = fe.audit_pit_truncation(df_a, df_b)
    assert not bad.passes and math.isinf(bad.max_abs_diff) and bad.n_changed_cells == 1

    z_df = pd.DataFrame(
        [
            [0.0, np.nan, np.nan, np.nan, np.nan],
            [1.0, 2.0, 3.0, 4.0, 5.0],
        ],
        index=pd.date_range("2024-01-01", periods=2, freq="B"),
    )
    zi = fe.detect_zero_inflation(z_df, min_cross_section=1)
    assert abs(zi.pooled_zero_ratio - (1.0 / 6.0)) < 1e-12


def test_orthogonality_single_factor_n_dates_and_public_spearman_1d() -> None:
    """Single-factor correlation matrix must report valid n_dates > 0 and spearman_1d is public."""
    dates = pd.date_range("2024-01-01", periods=5, freq="B")
    cols = [f"S{i}" for i in range(6)]
    f = pd.DataFrame(np.arange(30, dtype=float).reshape(5, 6), index=dates, columns=cols)
    res = fe.factor_correlation_matrix({"f1": f}, min_cross_section=3)
    assert res.n_dates == 5
    assert res.correlation_matrix.loc["f1", "f1"] == 1.0
    assert abs(fe.spearman_1d(np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 2.0, 3.0, 4.0])) - 1.0) < 1e-12


def test_unified_scale_invariant_2d_correlations_across_modules() -> None:
    """statistics, overfit, and orthogonality must agree on tiny-scale and large-offset constant inputs."""
    from factor_evaluation.overfit import _fast_panel_ic_mean
    from factor_evaluation.statistics import _vectorized_masked_corr

    rng = np.random.default_rng(123)
    mask = np.ones((15, 10), dtype=bool)
    x_tiny = np.tile(np.arange(1, 11, dtype=float) * 1e-8, (15, 1))
    ic_overfit = _fast_panel_ic_mean(x_tiny, x_tiny.copy(), mask, min_cross_section=5, method="pearson")
    ic_stats = _vectorized_masked_corr(x_tiny, x_tiny.copy(), mask, method="pearson")
    assert math.isfinite(ic_overfit) and abs(ic_overfit - 1.0) < 1e-9
    assert np.allclose(ic_stats, 1.0)

    x_const = np.full((15, 10), 1e10, dtype=float)
    x_const[:, 0] += 1e-5
    y_rand = rng.normal(0.0, 0.01, (15, 10))
    assert math.isnan(_fast_panel_ic_mean(x_const, y_rand, mask, min_cross_section=5, method="pearson"))
    assert np.all(np.isnan(_vectorized_masked_corr(x_const, y_rand, mask, method="pearson")))

    dates = pd.date_range("2024-01-01", periods=30, freq="B")
    a = np.full(30, 1e10)
    a[0] += 1e-5
    b = rng.normal(size=30)
    ic_df = pd.DataFrame({"a": a, "b": b}, index=dates)
    for m in ("spearman", "pearson"):
        dedup = fe.cluster_deduplicate(ic_df, mode="ic_series", method=m, corr_threshold=0.7, min_periods=5)
        assert math.isnan(float(dedup.correlation_matrix.loc["a", "b"]))
