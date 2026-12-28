"""Differential tests against independent SciPy/formula references and frozen analysis_v2 baselines."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from factor_evaluation import evaluate, factor_portfolios, summarize_portfolios

scipy_stats = pytest.importorskip("scipy.stats")


def _explicit_newey_west(ic: np.ndarray, nw_lags: int) -> tuple[float, float]:
    """Independent expanded Newey-West HAC formula using SciPy Student-t survival function."""
    n = ic.size
    mean_ic = float(np.mean(ic))
    u = ic - mean_ic
    var_hat = float(np.sum(u * u) / n)
    for k in range(1, nw_lags + 1):
        gamma_k = float(np.sum(u[k:] * u[:-k]) / n)
        var_hat += 2.0 * (1.0 - k / (nw_lags + 1)) * gamma_k
    t_stat = mean_ic / math.sqrt(var_hat / n)
    p_val = float(2.0 * scipy_stats.t.sf(abs(t_stat), df=n - 1))
    return t_stat, p_val


def test_differential_against_scipy_spearman_pearson_and_nw():
    rng = np.random.default_rng(20261215)
    n_days, n_syms = 30, 25
    days = pd.bdate_range("2024-01-02", periods=n_days, name="date")
    syms = pd.Index([f"S{i:02d}" for i in range(n_syms)], name="symbol")

    # Include ties on several days
    f_arr = np.round(rng.normal(size=(n_days, n_syms)), 1)
    r_arr = rng.normal(scale=0.025, size=(n_days, n_syms)).clip(-0.3, 0.3)
    f_arr[rng.random((n_days, n_syms)) < 0.08] = np.nan
    r_arr[rng.random((n_days, n_syms)) < 0.08] = np.nan
    e_arr = rng.random((n_days, n_syms)) > 0.1

    f_df = pd.DataFrame(f_arr, index=days, columns=syms)
    r_df = pd.DataFrame(r_arr, index=days, columns=syms)
    e_df = pd.DataFrame(e_arr, index=days, columns=syms)

    for method in ("rank", "pearson"):
        res = evaluate(
            f_df,
            forward_returns=r_df,
            eligible=e_df,
            entry_shift=1,
            horizon=5,
            method=method,
            min_observations=10,
            min_dates=10,
            groups=5,
            nw_lags=4,
        )
        expected_ics = []
        for i in range(n_days):
            mask = e_arr[i] & ~np.isnan(f_arr[i]) & ~np.isnan(r_arr[i])
            if mask.sum() < 10:
                expected_ics.append(np.nan)
            elif method == "rank":
                expected_ics.append(float(scipy_stats.spearmanr(f_arr[i, mask], r_arr[i, mask]).statistic))
            else:
                expected_ics.append(float(scipy_stats.pearsonr(f_arr[i, mask], r_arr[i, mask]).statistic))

        np.testing.assert_allclose(
            res.daily["ic"].to_numpy(),
            np.asarray(expected_ics, dtype=float),
            rtol=1e-9,
            atol=1e-12,
            equal_nan=True,
        )

        valid_ic = res.daily["ic"].dropna().to_numpy()
        ref_t, ref_p = _explicit_newey_west(valid_ic, nw_lags=4)
        np.testing.assert_allclose(res.summary.nw_t, ref_t, rtol=1e-9, atol=1e-12)
        assert abs(res.summary.nw_p - ref_p) <= 1e-10


def test_differential_extreme_tail_p_value_accuracy():
    """Verify p-value tail accuracy against SciPy t.sf when p < 1e-10 (Section 5.3)."""
    rng = np.random.default_rng(77)
    n_days, n_syms = 60, 20
    days = pd.bdate_range("2024-01-02", periods=n_days, name="date")
    syms = pd.Index([f"S{i:02d}" for i in range(n_syms)], name="symbol")

    base = np.arange(1.0, n_syms + 1.0)
    f_df = pd.DataFrame(np.tile(base, (n_days, 1)), index=days, columns=syms)
    # Strong positive correlation with small noise so std > 0 and t-stat is very large
    r_df = pd.DataFrame(
        0.001 * np.tile(base, (n_days, 1)) + rng.normal(scale=0.002, size=(n_days, n_syms)),
        index=days,
        columns=syms,
    )
    e_df = pd.DataFrame(True, index=days, columns=syms)

    res = evaluate(
        f_df,
        forward_returns=r_df,
        eligible=e_df,
        entry_shift=0,
        horizon=1,
        method="rank",
        min_observations=10,
        min_dates=20,
        groups=5,
        nw_lags=0,
    )
    valid_ic = res.daily["ic"].dropna().to_numpy()
    ref_t, ref_p = _explicit_newey_west(valid_ic, nw_lags=0)
    assert ref_p < 1e-10
    np.testing.assert_allclose(res.summary.nw_t, ref_t, rtol=1e-9, atol=1e-12)
    assert abs(res.summary.nw_p - ref_p) <= 1e-10


def test_frozen_analysis_v2_differential_baseline_zero_unknown():
    """Frozen M0 baseline captured from analysis_v2/core/ic_core.py (zero runtime dependency on analysis_v2)."""
    days = pd.bdate_range("2024-01-02", periods=6, name="date")
    syms = pd.Index([f"S{i:02d}" for i in range(10)], name="symbol")
    rng = np.random.default_rng(20240102)
    factor = pd.DataFrame(rng.normal(size=(6, 10)), index=days, columns=syms)
    fwd = pd.DataFrame(rng.normal(scale=0.02, size=(6, 10)), index=days, columns=syms)
    elig = pd.DataFrame(True, index=days, columns=syms)

    # Frozen outputs from analysis_v2/analysis_v2/core/ic_core.py (commit 869f4701)
    legacy_rank_ic = np.array(
        [
            -0.296969696969697,
            0.030303030303030304,
            0.3575757575757576,
            0.45454545454545453,
            0.4303030303030303,
            -0.15151515151515152,
        ]
    )
    legacy_pearson_ic = np.array(
        [
            -0.3989549057817746,
            0.08261833717915644,
            0.28318108861259517,
            0.47402337695825214,
            0.3823564416821892,
            -0.20895510845689655,
        ]
    )
    legacy_ir = 0.426606129303166
    legacy_nw_t_lag1 = 1.0305159688255692  # divided lag-k cov by (n - k) instead of n

    res_rank = evaluate(
        factor, forward_returns=fwd, eligible=elig,
        entry_shift=0, horizon=1, method="rank",
        min_observations=5, min_dates=3, groups=5, nw_lags=1,
    )
    res_pearson = evaluate(
        factor, forward_returns=fwd, eligible=elig,
        entry_shift=0, horizon=1, method="pearson",
        min_observations=5, min_dates=3, groups=5, nw_lags=1,
    )

    # Classify every differential item: MATCH or documented intentional change (zero UNKNOWN)
    classifications: list[str] = []

    if np.allclose(res_rank.daily["ic"].to_numpy(), legacy_rank_ic, rtol=1e-9, atol=1e-12):
        classifications.append("MATCH")
    else:
        classifications.append("UNKNOWN")

    if np.allclose(res_pearson.daily["ic"].to_numpy(), legacy_pearson_ic, rtol=1e-9, atol=1e-12):
        classifications.append("MATCH")
    else:
        classifications.append("UNKNOWN")

    if math.isclose(res_rank.summary.ic_ir, legacy_ir, rel_tol=1e-9, abs_tol=1e-12):
        classifications.append("MATCH")
    else:
        classifications.append("UNKNOWN")

    # Newey-West lag=1 differs solely due to HAC_DENOMINATOR (1/n vs 1/(n-k))
    ref_new_t, _ = _explicit_newey_west(legacy_rank_ic, nw_lags=1)
    assert not math.isclose(res_rank.summary.nw_t, legacy_nw_t_lag1, rel_tol=1e-4)
    if math.isclose(res_rank.summary.nw_t, ref_new_t, rel_tol=1e-9, abs_tol=1e-12):
        classifications.append("HAC_DENOMINATOR")
    else:
        classifications.append("UNKNOWN")

    assert "UNKNOWN" not in classifications
    assert classifications == ["MATCH", "MATCH", "MATCH", "HAC_DENOMINATOR"]


def test_differential_portfolio_summary_against_direct_formulas():
    """Cross-check summarize_portfolios metrics against direct closed-form arithmetic."""
    days = pd.bdate_range("2024-01-02", periods=6, name="date")
    syms = pd.Index(["A", "B", "C", "D"], name="symbol")
    x = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]] * 6, index=days, columns=syms)
    r1 = pd.DataFrame(
        [
            [np.nan] * 4,
            [0.01, 0.02, 0.03, 0.05],
            [-0.02, 0.00, 0.01, -0.01],
            [0.03, 0.01, 0.02, 0.04],
            [0.00, -0.01, -0.03, 0.01],
            [0.02, 0.02, 0.01, 0.03],
        ],
        index=days,
        columns=syms,
    )
    elig = pd.DataFrame(True, index=days, columns=syms)
    bench = pd.Series([np.nan, 0.01, -0.005, 0.015, -0.01, 0.012], index=days)

    path = factor_portfolios(
        x, asset_returns=r1, eligible=elig,
        decision_dates=days[:1], entry_shift=0,
        groups=2, min_members=2, direction="high",
        benchmark_returns=bench, buy_cost_bps=10.0, sell_cost_bps=15.0,
    )
    ppy = 252
    rf = 0.02
    summ = summarize_portfolios(path, periods_per_year=ppy, risk_free_annual=rf, min_periods=3)

    g2 = path.groups.xs(2, level="group")
    nav = g2["net_nav"].to_numpy()
    u = np.concatenate(([nav[1] - 1.0], g2["net_return"].iloc[2:].to_numpy()))
    v = bench.iloc[1:].to_numpy()
    n = len(u)
    m_end = float(np.prod(1.0 + v))
    n_end = float(nav[-1])

    np.testing.assert_allclose(summ.loc[2, "total_return"], n_end - 1.0, atol=1e-12)
    np.testing.assert_allclose(summ.loc[2, "cagr"], n_end ** (ppy / n) - 1.0, atol=1e-12)
    np.testing.assert_allclose(summ.loc[2, "volatility"], np.std(u, ddof=1) * math.sqrt(ppy), atol=1e-12)
    np.testing.assert_allclose(
        summ.loc[2, "sharpe"],
        np.mean(u - rf / ppy) / np.std(u, ddof=1) * math.sqrt(ppy),
        atol=1e-12,
    )
    np.testing.assert_allclose(summ.loc[2, "benchmark_total_return"], m_end - 1.0, atol=1e-12)
    np.testing.assert_allclose(summ.loc[2, "active_total_difference"], n_end - m_end, atol=1e-12)
    np.testing.assert_allclose(summ.loc[2, "relative_total_return"], n_end / m_end - 1.0, atol=1e-12)
    np.testing.assert_allclose(
        summ.loc[2, "tracking_error"], np.std(u - v, ddof=1) * math.sqrt(ppy), atol=1e-12
    )
    np.testing.assert_allclose(
        summ.loc[2, "information_ratio"],
        np.mean(u - v) / np.std(u - v, ddof=1) * math.sqrt(ppy),
        atol=1e-12,
    )
