"""Tests for conditional slice evaluation, Delta-IC comparison, and causal effectiveness gating."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import factor_evaluation as fe


def _build_heterogeneous_pool_data(
    n_dates: int = 80,
    n_stocks: int = 30,
    seed: int = 123,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n_dates)
    cols = [f"S{i:02d}" for i in range(n_stocks)]

    factor = pd.DataFrame(rng.normal(0.0, 1.0, size=(n_dates, n_stocks)), index=dates, columns=cols)
    noise = rng.normal(0.0, 0.04, size=(n_dates, n_stocks))

    half = n_stocks // 2
    fwd = np.empty((n_dates, n_stocks), dtype=np.float64)
    # Pool A (first half): strongly positive alpha; Pool B (second half): strongly negative alpha
    fwd[:, :half] = np.clip(0.06 * factor.iloc[:, :half].to_numpy() + noise[:, :half], -0.9, 2.0)
    fwd[:, half:] = np.clip(-0.06 * factor.iloc[:, half:].to_numpy() + noise[:, half:], -0.9, 2.0)
    fwd_df = pd.DataFrame(fwd, index=dates, columns=cols)

    eligible = pd.DataFrame(True, index=dates, columns=cols)
    pool_a = pd.DataFrame(False, index=dates, columns=cols)
    pool_a.iloc[:, :half] = True
    pool_b = ~pool_a
    return factor, fwd_df, eligible, pool_a, pool_b


def test_evaluate_slices_uncovers_opposite_pool_alpha_and_paired_diff() -> None:
    factor, fwd_df, eligible, pool_a, pool_b = _build_heterogeneous_pool_data()

    res = fe.evaluate_slices(
        factor,
        forward_returns=fwd_df,
        eligible=eligible,
        slices={"global": eligible, "pool_a": pool_a, "pool_b": pool_b},
        entry_shift=0,
        horizon=1,
        method="rank",
        min_observations=8,
        min_dates=15,
        groups=5,
        nw_lags=0,
        fdr_method="BY",
        compare_pairs=[("pool_a", "pool_b")],
        compare_mode="auto",
    )

    summ = res.summary.set_index("slice")
    # Global IC cancels out near zero, while pool_a (+) and pool_b (-) are highly significant
    assert abs(float(summ.loc["global", "ic_mean"])) < 0.15
    assert float(summ.loc["pool_a", "ic_mean"]) > 0.50
    assert float(summ.loc["pool_b", "ic_mean"]) < -0.50
    assert float(summ.loc["pool_a", "adjusted_p"]) < 1e-6
    assert float(summ.loc["pool_b", "adjusted_p"]) < 1e-6

    assert len(res.comparisons) == 1
    comp = res.comparisons.iloc[0]
    assert comp["mode"] == "paired"
    assert float(comp["mean_diff"]) > 1.0
    assert float(comp["t_stat"]) > 10.0
    assert float(comp["p_value"]) < 1e-6
    assert comp["reason"] is None


def test_compare_slices_welch_for_disjoint_regimes() -> None:
    factor, fwd_df, eligible, _, _ = _build_heterogeneous_pool_data(n_dates=90)
    # Disjoint time regimes: first 45 dates positive, last 45 dates negative
    regime_hi = pd.DataFrame(False, index=eligible.index, columns=eligible.columns)
    regime_hi.iloc[:45] = True
    regime_lo = ~regime_hi

    fwd_reg = fwd_df.copy()
    rng1 = np.random.default_rng(1)
    rng2 = np.random.default_rng(2)
    fwd_reg.iloc[:45] = np.clip(0.06 * factor.iloc[:45] + 0.03 * rng1.normal(size=(45, factor.shape[1])), -0.9, 2.0)
    fwd_reg.iloc[45:] = np.clip(-0.04 * factor.iloc[45:] + 0.03 * rng2.normal(size=(45, factor.shape[1])), -0.9, 2.0)

    res = fe.evaluate_slices(
        factor,
        forward_returns=fwd_reg,
        eligible=eligible,
        slices={"regime_hi": regime_hi, "regime_lo": regime_lo},
        min_observations=8,
        min_dates=15,
        compare_pairs=[("regime_hi", "regime_lo")],
        compare_mode="auto",
    )
    comp = res.comparisons.iloc[0]
    assert comp["mode"] == "welch"
    assert float(comp["mean_diff"]) > 0.8
    assert float(comp["p_value"]) < 1e-6


def test_dynamic_effectiveness_gate_strictly_causal_and_validates_lag() -> None:
    dates = pd.bdate_range("2021-01-01", periods=40)
    ic = pd.Series([0.05] * 20 + [-0.08] * 20, index=dates)

    gate = fe.dynamic_effectiveness_gate(ic, window=6, min_periods=3, lag=1, threshold=0.0)
    assert bool(gate.iloc[19]) is True
    assert bool(gate.iloc[20]) is True  # lag=1 means day 20 still sees days 14..19 (all +0.05)
    assert bool(gate.iloc[30]) is False

    # Perturbing ic[t] must NOT affect gate[t]
    ic_pert = ic.copy()
    ic_pert.iloc[20:] = 0.99
    gate_pert = fe.dynamic_effectiveness_gate(ic_pert, window=6, min_periods=3, lag=1, threshold=0.0)
    pd.testing.assert_series_equal(gate.iloc[:21], gate_pert.iloc[:21])

    with pytest.raises(ValueError, match="lag"):
        fe.dynamic_effectiveness_gate(ic, lag=0)
