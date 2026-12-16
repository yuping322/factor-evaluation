"""Unit tests for factor_evaluation.research (Chapter 3 research helpers)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from quant_core.evaluation import forward_returns

from factor_evaluation import factor_portfolios
from factor_evaluation.research import (
    ablation_compare,
    adjust_pvalues,
    capacity_stress,
    discrete_half_life,
    evaluate_horizons,
    neutralize_cross_section,
    signal_quality,
)


def _research_market(n_days: int = 45, n_syms: int = 24, seed: int = 101):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2024-01-02", periods=n_days, name="date")
    syms = pd.Index([f"S{i:02d}" for i in range(n_syms)], name="symbol")
    rets = rng.normal(loc=0.0003, scale=0.015, size=(n_days, n_syms)).clip(-0.1, 0.1)
    prices = pd.DataFrame(100.0 * np.cumprod(1.0 + rets, axis=0), index=days, columns=syms)
    r1 = prices.pct_change(fill_method=None)
    fwd1 = forward_returns(prices, 1, entry_shift=1)
    fwd5 = forward_returns(prices, 5, entry_shift=1)
    base = pd.DataFrame(rng.normal(size=(n_days, n_syms)), index=days, columns=syms)
    cand = base + 0.5 * fwd1.fillna(0.0) * 20.0
    elig = pd.DataFrame(True, index=days, columns=syms)
    bench = r1.mean(axis=1)
    return prices, r1, fwd1, fwd5, base, cand, elig, bench


def test_signal_quality_and_discrete_half_life():
    _, _, _, _, base, _, elig, _ = _research_market(n_days=10, n_syms=10)
    q = signal_quality(base, eligible=elig)
    assert list(q.columns) == [
        "n_eligible",
        "n_factor",
        "coverage",
        "n_unique",
        "unique_ratio",
        "autocorr",
        "unchanged_ratio",
    ]
    assert (q["coverage"] == 1.0).all()
    assert math.isnan(q.iloc[0]["autocorr"])
    assert q["autocorr"].iloc[1:].notna().all()

    hl_ok = discrete_half_life({1: 0.08, 2: 0.06, 3: 0.039, 4: 0.02}, direction=1)
    assert hl_ok.half_life == 3 and hl_ok.reason is None

    hl_neg = discrete_half_life({1: -0.08, 2: -0.03}, direction=-1)
    assert hl_neg.half_life == 2 and hl_neg.reason is None

    hl_bad_start = discrete_half_life({1: -0.02, 2: 0.05}, direction=1)
    assert hl_bad_start.half_life is None and hl_bad_start.reason == "NO_POSITIVE_START"

    hl_gap = discrete_half_life({1: 0.05, 3: 0.02}, direction=1)
    assert hl_gap.half_life is None and hl_gap.reason == "SEQUENCE_GAP"

    hl_not_reached = discrete_half_life({1: 0.05, 2: 0.04, 3: 0.03}, direction=1)
    assert hl_not_reached.half_life is None and hl_not_reached.reason == "NOT_REACHED"


def test_evaluate_horizons_full_and_common():
    _, _, fwd1, fwd5, base, _, elig, _ = _research_market(n_days=40, n_syms=20)
    df = evaluate_horizons(
        base,
        forward_returns_by_horizon={1: fwd1, 5: fwd5},
        eligible=elig,
        entry_shift=1,
        method="rank",
        min_observations=10,
        min_dates=10,
        groups=5,
    )
    assert len(df) == 4
    full_1 = df[(df["horizon"] == 1) & (df["sample_scope"] == "full")].iloc[0]
    comm_1 = df[(df["horizon"] == 1) & (df["sample_scope"] == "common")].iloc[0]
    comm_5 = df[(df["horizon"] == 5) & (df["sample_scope"] == "common")].iloc[0]
    assert full_1["n_ic"] > comm_1["n_ic"]
    assert comm_1["n_ic"] == comm_5["n_ic"]


def test_neutralize_cross_section_ols_and_rank_deficiency():
    rng = np.random.default_rng(7)
    days = pd.bdate_range("2024-01-02", periods=3, name="date")
    syms = pd.Index([f"S{i:02d}" for i in range(12)], name="symbol")
    elig = pd.DataFrame(True, index=days, columns=syms)
    ind = pd.DataFrame([["Tech"] * 6 + ["Bank"] * 6] * 3, index=days, columns=syms)
    cap = pd.DataFrame(
        np.exp(rng.normal(loc=22.0, scale=1.0, size=(3, 12))), index=days, columns=syms
    )
    # Factor = pure linear combination of industry + log(cap) + noise
    log_cap = np.log(cap)
    z_cap = log_cap.sub(log_cap.mean(axis=1), axis=0).div(log_cap.std(axis=1, ddof=0), axis=0)
    fac = (ind == "Tech").astype(float) * 2.0 + z_cap * 1.5 + pd.DataFrame(
        rng.normal(scale=0.1, size=(3, 12)), index=days, columns=syms
    )

    # Collinear extra exposure on day 2
    collinear = (ind == "Tech").astype(float)
    resid, diag = neutralize_cross_section(
        fac, eligible=elig, industry=ind, market_cap=cap
    )
    assert diag["reason"].isna().all()
    assert resid.notna().all().all()
    # Residual mean per day is ~0 and orthogonal to log(cap)
    for i in range(3):
        np.testing.assert_allclose(resid.iloc[i].mean(), 0.0, atol=1e-12)
        np.testing.assert_allclose(np.corrcoef(resid.iloc[i], z_cap.iloc[i])[0, 1], 0.0, atol=1e-12)

    resid_bad, diag_bad = neutralize_cross_section(
        fac,
        eligible=elig,
        industry=ind,
        market_cap=cap,
        extra_exposures={"collinear": collinear},
    )
    assert (diag_bad["reason"] == "RANK_DEFICIENT").all()
    assert resid_bad.isna().all().all()


def test_ablation_compare_adjust_pvalues_and_capacity_stress():
    prices, r1, fwd1, _, base, cand, elig, bench = _research_market(n_days=40, n_syms=20)
    ab = ablation_compare(
        base,
        cand,
        forward_returns=fwd1,
        eligible=elig,
        entry_shift=1,
        horizon=1,
        method="rank",
        min_observations=10,
        min_dates=10,
        groups=5,
        nw_lags=0,
        block_size=4,
        n_bootstrap=100,
        seed=42,
    )
    assert ab.n_common_dates > 10
    assert math.isfinite(ab.paired_ic_diff_mean)
    assert ab.paired_ic_diff_ci_low <= ab.paired_ic_diff_ci_high

    adj = adjust_pvalues({"h1": 0.01, "h2": 0.04, "h3": 0.03, "h4": None}, method="BY")
    assert adj.loc[adj["hypothesis_id"] == "h4", "is_placeholder"].iloc[0]
    assert adj.loc[adj["hypothesis_id"] == "h4", "adjusted_p"].iloc[0] == 1.0

    path = factor_portfolios(
        cand,
        asset_returns=r1,
        eligible=elig,
        decision_dates=prices.index[:-2:5],
        entry_shift=1,
        groups=5,
        min_members=2,
        direction="high",
        benchmark_returns=bench,
        buy_cost_bps=5.0,
        sell_cost_bps=10.0,
    )
    adv = pd.DataFrame(1e7, index=prices.index, columns=prices.columns)
    stress = capacity_stress(path.rebalances, adv=adv, capital=1e6, participation_limit=0.05)
    assert stress["n_trades"] > 0
    assert stress["adv_coverage"] == 1.0
    assert stress["implied_capital_cap"] > 0.0

    with pytest.raises(ValueError, match="method"):
        adjust_pvalues({"h1": 0.05}, method="BONF")  # type: ignore[arg-type]


def test_discrete_half_life_allow_interpolation():
    """Sparse lags starting at 1 can interpolate crossing when allow_interpolation=True."""
    sparse = {1: 0.04, 5: 0.02, 10: 0.01}
    assert discrete_half_life(sparse, direction=1).reason == "SEQUENCE_GAP"
    hl_exact = discrete_half_life(sparse, direction=1, allow_interpolation=True)
    assert hl_exact.reason == "INTERPOLATED"
    assert hl_exact.half_life == 5.0

    sparse_mid = {1: 0.04, 5: 0.00}
    hl_mid = discrete_half_life(sparse_mid, direction=1, allow_interpolation=True)
    assert hl_mid.reason == "INTERPOLATED"
    assert abs(hl_mid.half_life - 3.0) < 1e-12

    # Still rejects if lag 1 is missing even with allow_interpolation=True
    assert discrete_half_life({2: 0.04, 5: 0.01}, allow_interpolation=True).reason == "SEQUENCE_GAP"
