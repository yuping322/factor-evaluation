"""Framework-level adversarial regression tests (Round 6 unified-contract audit)."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd
import pytest

import factor_evaluation as fe


def _make_panel(n_dates: int = 150, n_assets: int = 25, seed: int = 7):
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    syms = [f"S{i:02d}" for i in range(n_assets)]
    rng = np.random.default_rng(seed)
    factor = pd.DataFrame(rng.normal(size=(n_dates, n_assets)), index=dates, columns=syms)
    close = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, size=(n_dates, n_assets)), axis=0)),
        index=dates,
        columns=syms,
    )
    fwd = close.pct_change(5).shift(-5)
    rets = close.pct_change().fillna(0.0)
    elig = pd.DataFrame(True, index=dates, columns=syms)
    ic_s = pd.Series(rng.normal(0.03, 0.05, size=n_dates), index=dates)
    return dates, syms, factor, close, fwd, rets, elig, ic_s


def test_unified_time_series_index_contract_rejects_duplicates_and_tz() -> None:
    dates, syms, _factor, _close, _fwd, rets, elig, ic_s = _make_panel()
    dup_dates = pd.DatetimeIndex(list(dates[:50]) + [dates[49]] + list(dates[50:60]))
    dup_s = pd.Series(np.linspace(-0.01, 0.05, len(dup_dates)), index=dup_dates)
    tz_s = pd.Series(ic_s.to_numpy(), index=dates.tz_localize("UTC"))
    reb = pd.DatetimeIndex(dates[::10])

    with pytest.raises(ValueError, match="duplicate"):
        fe.block_bootstrap_stress(dup_s, n_paths=50)
    with pytest.raises(ValueError, match="timezone"):
        fe.block_bootstrap_stress(tz_s, n_paths=50)

    b_sorted = fe.block_bootstrap_stress(ic_s, n_paths=100, seed=42)
    b_rev = fe.block_bootstrap_stress(ic_s.iloc[::-1], n_paths=100, seed=42)
    assert b_sorted.p50_mdd == b_rev.p50_mdd
    assert b_sorted.p95_mdd == b_rev.p95_mdd

    with pytest.raises(ValueError, match="duplicate"):
        fe.placebo_test(dup_s, rets, elig, reb, n_holdings=5, n_trials=20)
    with pytest.raises(ValueError, match="duplicate"):
        fe.deflated_sharpe_ratio(dup_s, num_trials=10)
    with pytest.raises(ValueError, match="timezone"):
        fe.deflated_sharpe_ratio(tz_s, num_trials=10)
    with pytest.raises(ValueError, match="duplicate"):
        fe.evaluate_factor_lifecycle(dup_s)
    with pytest.raises(ValueError, match="timezone"):
        fe.evaluate_factor_lifecycle(tz_s)
    with pytest.raises(ValueError, match="duplicate"):
        fe.evaluate_factor_robustness(dup_s, factor_name="dup_f")
    with pytest.raises(ValueError, match="timezone"):
        fe.evaluate_factor_robustness(tz_s, factor_name="tz_f")

    rec = fe.evaluate_factor_robustness(ic_s, factor_name="a")
    sdf = fe.apply_screening_gates([rec])
    dup_mat = pd.DataFrame(np.ones((10, 2)), index=dates[:10], columns=["a", "a"])
    with pytest.raises(ValueError, match="duplicate"):
        fe.cluster_and_deduplicate(dup_mat, sdf)


def test_pbo_exact_tie_handling_does_not_claim_zero_overfitting() -> None:
    dates, _syms, _factor, _close, _fwd, _rets, _elig, ic_s = _make_panel()
    tie_df = pd.DataFrame({f"s{i}": ic_s.to_numpy() for i in range(6)}, index=dates)
    res = fe.probability_of_backtest_overfitting(tie_df, n_partitions=6)
    assert math.isclose(res.pbo, 1.0, abs_tol=1e-12)
    assert math.isclose(res.median_logit, 0.0, abs_tol=1e-12)
    assert res.passes_red_line is False


def test_placebo_test_rejects_all_nan_universe_and_uses_phipson_smyth() -> None:
    dates, syms, _factor, _close, _fwd, rets, elig, ic_s = _make_panel()
    reb = pd.DatetimeIndex(dates[::10])
    nan_assets = pd.DataFrame(np.nan, index=dates, columns=syms)
    with pytest.raises(ValueError):
        fe.placebo_test(ic_s, nan_assets, elig, reb, n_holdings=5, n_trials=20)

    res = fe.placebo_test(ic_s, rets, elig, reb, n_holdings=5, n_trials=50, seed=42)
    assert res.p_value_cagr >= 1.0 / 51.0
    assert res.p_value_sharpe >= 1.0 / 51.0


def test_lifecycle_constant_positive_ic_remains_active_and_causal() -> None:
    d520 = pd.bdate_range("2020-01-01", periods=520)
    const_ic = pd.Series(0.05, index=d520)
    res = fe.evaluate_factor_lifecycle(const_ic)
    assert res.current_state == "ACTIVE"

    rng = np.random.default_rng(11)
    ic_full = pd.Series(rng.normal(0.03, 0.04, size=520), index=d520)
    ic_pert = ic_full.copy()
    ic_pert.iloc[300:] = -0.50
    lc1 = fe.evaluate_factor_lifecycle(ic_full.iloc[:300])
    lc2 = fe.evaluate_factor_lifecycle(ic_pert)
    assert lc1.state_history.tolist() == lc2.state_history.iloc[:300].tolist()


def test_pure_factor_returns_rejects_negative_weights() -> None:
    dates, syms, factor, _close, fwd, _rets, elig, _ic_s = _make_panel()
    neg_w = pd.DataFrame(-1.0, index=dates, columns=syms)
    with pytest.raises(ValueError, match="negative|>= 0|minimum"):
        fe.pure_factor_returns(factor, fwd, weights=neg_w, eligible=elig)


def test_factor_crowding_metrics_strict_causality() -> None:
    _dates, _syms, factor, _close, _fwd, rets, elig, _ic_s = _make_panel()
    cm_base = fe.factor_crowding_metrics(
        factor, returns=rets, eligible=elig, z_window=30, min_cross_section=10
    )
    f_spike = factor.copy()
    f_spike.iloc[80] = f_spike.iloc[80] * 100.0
    cm_spike = fe.factor_crowding_metrics(
        f_spike, returns=rets, eligible=elig, z_window=30, min_cross_section=10
    )
    past_diff = (cm_base.crowding_score.iloc[:80] - cm_spike.crowding_score.iloc[:80]).abs().max()
    assert pd.isna(past_diff) or past_diff < 1e-12


def test_strict_bool_and_1d_guards_across_framework() -> None:
    _dates, _syms, factor, close, fwd, _rets, elig, _ic_s = _make_panel()

    with pytest.raises(TypeError):
        fe.parameter_plateau_check([0.5, 0.6], [0.1, 0.12], max_sharpe_cv=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="1D"):
        fe.parameter_plateau_check([[0.5, 0.6]], [[0.1, 0.12]])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="1D"):
        fe.deflated_sharpe_ratio(np.ones((20, 2)), num_trials=10)

    with pytest.raises(ValueError, match="1 or -1"):
        fe.discrete_half_life({1: 0.05, 2: 0.02}, direction=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        fe.discrete_half_life({True: 0.05})  # type: ignore[dict-item]

    with pytest.raises(TypeError):
        fe.adjust_pvalues({"a": True})  # type: ignore[dict-item]
    adj32 = fe.adjust_pvalues({"a": np.float32(np.nan), "b": 0.01})
    assert bool(adj32.loc[0, "is_placeholder"]) is True

    with pytest.raises(TypeError):
        fe.orthogonalize_factors({"a": factor, "b": factor + 0.1}, min_cross_section=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="1 or -1"):
        fe.audit_factor_batch({"a": factor}, close, eligible=elig, directions={"a": True})  # type: ignore[dict-item]

    ev_kw = {
        "entry_shift": 0,
        "horizon": 5,
        "method": "rank",
        "min_observations": 5,
        "min_dates": 10,
        "groups": 5,
        "nw_lags": 5,
    }
    with pytest.raises(ValueError, match="1 or -1"):
        fe.ablation_compare(
            factor,
            factor.copy(),
            forward_returns=fwd,
            eligible=elig,
            baseline_direction=True,  # type: ignore[arg-type]
            **ev_kw,
        )

    with pytest.raises(ValueError, match="fdr_method"):
        fe.ScreeningConfig(fdr_method="BAD")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        fe.ScreeningConfig(nw_lags=True)  # type: ignore[arg-type]


def test_all_exported_dataclasses_are_frozen_and_slotted() -> None:
    for name in fe.__all__:
        obj = getattr(fe, name)
        if isinstance(obj, type) and dataclasses.is_dataclass(obj):
            assert obj.__dataclass_params__.frozen is True, f"{name} is not frozen"
            assert hasattr(obj, "__slots__"), f"{name} is missing slots=True"


def test_unified_real_numeric_dtype_contract_rejects_booleans() -> None:
    dates, _syms, _factor, _close, _fwd, _rets, _elig, _ic_s = _make_panel(n_dates=120)
    bool_s = pd.Series([True, False] * 60, index=dates)
    bool_df = pd.DataFrame({"a": bool_s, "b": ~bool_s}, index=dates)

    with pytest.raises(TypeError, match="real numeric|boolean"):
        fe.deflated_sharpe_ratio(bool_s, num_trials=5)
    with pytest.raises(TypeError, match="real numeric|boolean"):
        fe.deflated_sharpe_ratio(np.array([True, False] * 10), num_trials=5)
    with pytest.raises(TypeError, match="real numeric|boolean"):
        fe.evaluate_factor_lifecycle(bool_s)
    with pytest.raises(TypeError, match="real numeric|boolean"):
        fe.evaluate_factor_robustness(bool_s, factor_name="bool_f")
    with pytest.raises(TypeError, match="real numeric|boolean"):
        fe.shrunk_ir_weights(bool_df, max_weight=0.6)
    with pytest.raises(TypeError, match="real numeric|boolean"):
        fe.probability_of_backtest_overfitting(bool_df, n_partitions=4)
    with pytest.raises(TypeError, match="real numeric|boolean"):
        fe.dynamic_effectiveness_gate(bool_s)
    with pytest.raises(TypeError, match="real numeric|boolean"):
        fe.parameter_plateau_check([True, False], [0.1, 0.2])  # type: ignore[list-item]
    with pytest.raises(TypeError, match="real number"):
        fe.cluster_capped_weights({"a": True, "b": 1.0}, {"a": "c1", "b": "c2"}, max_cluster_weight=0.6)  # type: ignore[dict-item]


def test_evaluate_constant_broadcast_large_cross_section_no_fpe() -> None:
    """Real Full-A regression: 5,237-stock constant broadcast factor (1-ULP std ~ 1.77e-15)."""
    dates = pd.date_range("2026-01-05", periods=40, freq="B")
    cols = [f"S{i:04d}" for i in range(5237)]
    const_val = 15.658536585365853
    factor = pd.DataFrame(const_val, index=dates, columns=cols, dtype="float64")
    rng = np.random.default_rng(42)
    fwd = pd.DataFrame(rng.normal(0.0, 0.02, size=(40, 5237)), index=dates, columns=cols)
    elig = pd.DataFrame(True, index=dates, columns=cols)

    res = fe.evaluate(
        factor,
        forward_returns=fwd,
        eligible=elig,
        entry_shift=1,
        horizon=5,
        method="rank",
        min_observations=30,
        min_dates=5,
        groups=5,
        nw_lags=4,
    )
    assert res.daily["ic"].isna().all()
    assert (res.daily["ic_reason"].dropna() == "CONSTANT_INPUT").all()


def test_cluster_and_deduplicate_partial_ic_matrix_no_future_warning() -> None:
    """Real Full-A regression: factors absent from ic_matrix must not trigger pandas fillna FutureWarning."""
    dates = pd.date_range("2020-01-02", periods=260, freq="B")
    rng = np.random.default_rng(7)
    ic_a = pd.Series(rng.normal(0.03, 0.05, size=len(dates)), index=dates)
    ic_b = pd.Series(rng.normal(0.02, 0.05, size=len(dates)), index=dates)
    cfg = fe.ScreeningConfig(min_obs=100, min_years=1)
    recs = [
        fe.evaluate_factor_robustness(ic_a, factor_name="f_a", coverage=0.95, config=cfg),
        fe.evaluate_factor_robustness(ic_b, factor_name="f_b", coverage=0.95, config=cfg),
        fe.evaluate_factor_robustness(pd.Series(dtype=float), factor_name="f_empty", coverage=0.0, config=cfg),
    ]
    screened = fe.apply_screening_gates(recs, config=cfg)
    ic_mat = pd.DataFrame({"f_a": ic_a, "f_b": ic_b})
    dedup = fe.cluster_and_deduplicate(ic_mat, screened, corr_threshold=0.7, min_periods=50)
    assert dedup["is_cluster_rep"].dtype == bool
    assert not bool(dedup.loc[dedup["factor"] == "f_empty", "is_cluster_rep"].iloc[0])
