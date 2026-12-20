"""Tests for slow shrunk-IR governance and anti-overfitting red-line audits."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import factor_evaluation as fe
from factor_evaluation import (
    block_bootstrap_stress,
    parameter_plateau_check,
    placebo_test,
    shrunk_ir_weights,
)


def test_shrunk_ir_weights_causality_and_bounds() -> None:
    dates = pd.date_range("2020-01-31", periods=36, freq="ME")
    rng = np.random.default_rng(7)
    ic_df = pd.DataFrame(
        {
            "strong": rng.normal(0.10, 0.05, size=36),
            "medium": rng.normal(0.05, 0.06, size=36),
            "weak": rng.normal(-0.02, 0.05, size=36),
            "steady": rng.normal(0.07, 0.04, size=36),
        },
        index=dates,
    )

    with pytest.raises(ValueError, match="lag must be >= 1"):
        shrunk_ir_weights(ic_df, lag=0)

    w_base = shrunk_ir_weights(ic_df, max_weight=0.40, min_weight=0.05, lag=1)
    assert w_base.shape == ic_df.shape
    np.testing.assert_allclose(w_base.sum(axis=1).to_numpy(), 1.0, atol=1e-9)
    assert (w_base.to_numpy() >= 0.05 - 1e-9).all()
    assert (w_base.to_numpy() <= 0.40 + 1e-9).all()
    assert float(w_base["strong"].iloc[-1]) > float(w_base["weak"].iloc[-1])

    # Strict zero-lookahead check: perturbing future IC after index 20 must not affect <= 20
    ic_perturbed = ic_df.copy()
    ic_perturbed.iloc[20:] = -9.0
    w_pert = shrunk_ir_weights(ic_perturbed, max_weight=0.40, min_weight=0.05, lag=1)
    np.testing.assert_allclose(w_base.iloc[:21].to_numpy(), w_pert.iloc[:21].to_numpy(), atol=1e-12)


def test_placebo_test_distinguishes_alpha_from_noise() -> None:
    dates = pd.bdate_range("2022-01-03", periods=260)
    rng = np.random.default_rng(123)
    asset_ret = pd.DataFrame(
        rng.normal(0.0002, 0.02, size=(260, 40)),
        index=dates,
        columns=[f"S{i:02d}" for i in range(40)],
    )
    elig = pd.DataFrame(True, index=dates, columns=asset_ret.columns)
    rebal = dates[::20]

    # Genuine positive alpha series beats random selection with p < 0.05
    alpha_ret = pd.Series(asset_ret.mean(axis=1).to_numpy() + 0.0020, index=dates)
    res = placebo_test(alpha_ret, asset_ret, elig, rebal, n_holdings=10, n_trials=100, seed=99)
    assert res.p_value_cagr < 0.05
    assert res.p_value_sharpe < 0.05

    # Deterministic repeatability
    res2 = placebo_test(alpha_ret, asset_ret, elig, rebal, n_holdings=10, n_trials=100, seed=99)
    assert res == res2


def test_block_bootstrap_and_plateau_check() -> None:
    dates = pd.bdate_range("2021-01-04", periods=500)
    rng = np.random.default_rng(42)
    r = pd.Series(rng.normal(0.0008, 0.008, size=500), index=dates)

    bb1 = block_bootstrap_stress(r, block_length=20, n_paths=200, seed=11)
    bb2 = block_bootstrap_stress(r, block_length=20, n_paths=200, seed=11)
    assert bb1 == bb2
    assert bb1.p95_mdd <= bb1.p90_mdd <= bb1.p50_mdd <= 0.0
    assert 0.5 < bb1.prob_positive_sharpe <= 1.0

    plat_ok = parameter_plateau_check([0.85, 0.90, 0.88, 0.92, 0.86], [0.12, 0.13, 0.125, 0.135, 0.122])
    assert plat_ok.is_stable is True

    plat_bad = parameter_plateau_check([0.10, 0.95, 0.15, 0.20, 0.05], [0.02, 0.18, 0.03, 0.04, 0.01])
    assert plat_bad.is_stable is False


def test_deflated_sharpe_and_pbo_red_lines() -> None:
    rng = np.random.default_rng(77)
    dates = pd.bdate_range("2018-01-01", periods=1000)

    # Genuine strong alpha survives DSR even with 100 trials
    alpha_ret = pd.Series(rng.normal(0.0012, 0.008, len(dates)), index=dates)
    dsr_good = fe.deflated_sharpe_ratio(alpha_ret, num_trials=100, periods_per_year=252)
    assert dsr_good.dsr_probability > 0.95
    assert dsr_good.passes_red_line is True

    # Weak noise fails DSR when adjusted for 200 trials
    weak_ret = pd.Series(rng.normal(0.0001, 0.01, len(dates)), index=dates)
    dsr_weak = fe.deflated_sharpe_ratio(weak_ret, num_trials=200, periods_per_year=252)
    assert dsr_weak.passes_red_line is False

    # PBO: one true leader + 9 noise variants should yield low PBO
    mat = pd.DataFrame(
        {f"noise_{i}": rng.normal(0.0, 0.01, len(dates)) for i in range(9)},
        index=dates,
    )
    mat["true_alpha"] = alpha_ret
    pbo_res = fe.probability_of_backtest_overfitting(mat, n_partitions=8, periods_per_year=252)
    assert pbo_res.n_combinations == 70
    assert pbo_res.pbo < 0.10
    assert pbo_res.passes_red_line is True
