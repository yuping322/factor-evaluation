"""Regression tests and repo-wide AST invariant guards from quantitative engineering audit."""

from __future__ import annotations

import ast
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import factor_evaluation as fe
from factor_evaluation._settlement import solve_rebalance
from factor_evaluation._validate import (
    parse_datetime_index,
    validate_and_sort_time_series,
    validate_naive_timestamp,
)
from factor_evaluation.admission import (
    _compact_panel_frame,
    _deserialize_admission_result,
)
from factor_evaluation.attribution import _zscore_1d
from factor_evaluation.cli import _load_wide_frame
from factor_evaluation.hygiene import PitTruncationAuditResult
from factor_evaluation.overfit import _annualized_cagr_sharpe

# ---------------------------------------------------------------------------
# 1. Numerical Robustness & Catastrophic Cancellation Guards
# ---------------------------------------------------------------------------


def test_pbo_constant_positive_strategy_no_cancellation() -> None:
    """PBO must not suffer one-pass variance cancellation on constant-return strategies."""
    dates = pd.bdate_range("2020-01-02", periods=160)
    rng = np.random.default_rng(7)
    # Constant +5% strategy has zero true variance (+inf Sharpe) and must beat a noisy loser
    # on every CSCV split (pbo == 0.0) without float64 cancellation turning std into ~1e-9.
    df = pd.DataFrame(
        {
            "const_winner": np.full(160, 0.05, dtype=np.float64),
            "noisy_loser": rng.normal(-0.01, 0.02, 160),
        },
        index=dates,
    )
    res = fe.probability_of_backtest_overfitting(df, n_partitions=8)
    assert res.pbo == 0.0
    assert res.passes_red_line is True

    # Two identical constant strategies must tie symmetrically (median_logit == 0.0).
    df_tie = pd.DataFrame(
        {
            "c1": np.full(160, 0.05, dtype=np.float64),
            "c2": np.full(160, 0.05, dtype=np.float64),
        },
        index=dates,
    )
    res_tie = fe.probability_of_backtest_overfitting(df_tie, n_partitions=8)
    assert abs(res_tie.median_logit) < 1e-12


def test_overfit_and_active_decomp_no_overflow_runtime_warnings() -> None:
    """Extreme positive returns must not trigger float64 prod/cumprod overflow RuntimeWarnings."""
    dates = pd.bdate_range("2020-01-02", periods=500)
    big = pd.Series(np.full(500, 10.0, dtype=np.float64), index=dates)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        cagr, sharpe = _annualized_cagr_sharpe(np.full(1000, 10.0, dtype=np.float64), 252)
        assert math.isfinite(cagr) or math.isinf(cagr)
        assert sharpe == math.inf

        bs = fe.block_bootstrap_stress(big, n_paths=50, block_length=5, seed=42)
        assert bs.n_paths == 50
        assert bs.p95_mdd == 0.0

        dar = fe.decompose_active_return(big, big * 0.5, big * 0.8)
        assert dar["n_obs"] == 500.0
        assert math.isfinite(dar["total_active_ann"])


def test_attribution_zscore_1d_scale_invariance() -> None:
    """_zscore_1d must preserve valid tiny-scale signals and zero out constant signals."""
    tiny = np.array([1e-13, 2e-13, 3e-13, 4e-13], dtype=np.float64)
    z_tiny = _zscore_1d(tiny)
    assert math.isclose(float(np.std(z_tiny, ddof=0)), 1.0, rel_tol=1e-9)

    const_huge = np.full(6, 1e10, dtype=np.float64)
    z_const = _zscore_1d(const_huge)
    assert np.all(z_const == 0.0)


# ---------------------------------------------------------------------------
# 2. Staggered Portfolio & Performance Consistency Guards
# ---------------------------------------------------------------------------


def test_summarize_portfolios_extended_fractional_n_held_consistency() -> None:
    """summarize_portfolios_extended must count fractional n_held (e.g. 0.25) as active."""
    dates = pd.bdate_range("2020-01-02", periods=30)
    syms = ["A", "B", "C", "D"]
    ret = pd.DataFrame(0.01, index=dates, columns=syms)
    elig = pd.DataFrame(True, index=dates, columns=syms)
    bench = pd.Series(0.005, index=dates)

    fac = pd.DataFrame(np.nan, index=dates, columns=syms)
    for i in range(4):
        fac.iloc[i] = [1.0, 2.0, 3.0, 4.0]

    stag = fe.staggered_factor_portfolios(
        fac,
        asset_returns=ret,
        eligible=elig,
        rebalance_every=4,
        n_tranches=4,
        groups=4,
        min_members=1,
        benchmark_returns=bench,
    )
    s_basic = fe.summarize_portfolios(stag, periods_per_year=252, risk_free_annual=0.0, min_periods=5)
    s_ext = fe.summarize_portfolios_extended(stag, periods_per_year=252, min_periods=5)

    for g in range(1, 5):
        expected_active = int(s_basic.loc[g, "n_periods"] - s_basic.loc[g, "cash_periods"])
        assert int(s_ext.loc[g, "active_periods"]) == expected_active


def test_staggered_portfolios_validates_asset_returns_axes() -> None:
    """staggered_factor_portfolios must validate asset_returns index upfront."""
    dates = pd.bdate_range("2020-01-02", periods=10)
    fac = pd.DataFrame(1.0, index=dates, columns=["A", "B"])
    bad_ret = pd.DataFrame(0.01, index=range(10), columns=["A", "B"])
    elig = pd.DataFrame(True, index=dates, columns=["A", "B"])
    bench = pd.Series(0.0, index=dates)

    with pytest.raises((TypeError, ValueError), match="DatetimeIndex"):
        fe.staggered_factor_portfolios(
            fac,
            asset_returns=bad_ret,
            eligible=elig,
            rebalance_every=2,
            n_tranches=2,
            groups=2,
            min_members=1,
            benchmark_returns=bench,
        )


def test_summarize_portfolios_benchmark_nav_zero_no_zerodiv() -> None:
    """summarize_portfolios must flag benchmark_nav <= 0.0 as BENCHMARK_GAP without ZeroDivisionError."""
    dates = pd.bdate_range("2020-01-02", periods=50)
    syms = ["A", "B", "C", "D"]
    fac = pd.DataFrame(
        np.tile([1.0, 2.0, 3.0, 4.0], (len(dates), 1)),
        index=dates,
        columns=syms,
    )
    ret = pd.DataFrame(0.01, index=dates, columns=syms)
    elig = pd.DataFrame(True, index=dates, columns=syms)
    bench = pd.Series(-0.999999999, index=dates)  # underflows float64 benchmark_nav to 0.0

    pf = fe.factor_portfolios(
        fac,
        asset_returns=ret,
        eligible=elig,
        decision_dates=dates[::3],
        entry_shift=1,
        groups=2,
        min_members=1,
        direction="high",
        benchmark_returns=bench,
        buy_cost_bps=0.0,
        sell_cost_bps=0.0,
    )
    summary = fe.summarize_portfolios(pf, periods_per_year=252, risk_free_annual=0.0, min_periods=2)
    assert (summary["relative_reason"] == "BENCHMARK_GAP").all()


def test_settlement_cash_after_strictly_non_negative() -> None:
    """settle_rebalance with min_post_values must keep cash_after >= 0.0 when weights slightly exceed 1.0."""
    pre_vals = np.array([0.4, 0.4, 0.2], dtype=np.float64)
    target_w = np.array([0.4, 0.3 + 5e-13, 0.3], dtype=np.float64)
    floor_vals = np.array([0.4, 0.0, 0.0], dtype=np.float64)
    out = solve_rebalance(
        a_pre=pre_vals,
        cash_before=0.0,
        target_weights=target_w,
        buy_rate=0.001,
        sell_rate=0.001,
        min_post_values=floor_vals,
    )
    assert out.cash_after >= 0.0
    assert out.post_values[0] >= floor_vals[0] - 1e-12


# ---------------------------------------------------------------------------
# 3. Date Parsing, Nullable Dtype & Admission Contract Guards
# ---------------------------------------------------------------------------


def test_validate_naive_timestamp_and_parse_datetime_index_reject_numeric(tmp_path: Path) -> None:
    """Centralized date validators must reject numeric/bool inputs instead of epoch-ns coercion."""
    for bad in (True, False, 0, 123, 1.5, np.int64(42), np.float64(3.14)):
        with pytest.raises(ValueError):
            validate_naive_timestamp(bad, "ts")

    with pytest.raises(ValueError, match="numeric/boolean"):
        parse_datetime_index(pd.Index([0, 1, 2]), "int_idx")

    tz_idx = pd.date_range("2020-01-01", periods=3, tz="UTC")
    with pytest.raises(ValueError, match="timezone-naive"):
        parse_datetime_index(tz_idx, "tz_idx")

    # cli._load_wide_frame must reject integer-indexed CSV files via parse_datetime_index
    bad_csv = tmp_path / "int_index.csv"
    pd.DataFrame({"A": [1.0, 2.0]}, index=[0, 1]).to_csv(bad_csv)
    with pytest.raises(ValueError, match="numeric/boolean"):
        _load_wide_frame(bad_csv)


def test_nullable_float64_validation_and_compaction() -> None:
    """validate_and_sort_time_series and _compact_panel_frame must handle pandas Float64 with pd.NA."""
    dates = pd.bdate_range("2020-01-02", periods=4)
    s = pd.Series([1.0, pd.NA, 3.0, 4.0], index=dates, dtype="Float64")
    out_s = validate_and_sort_time_series(s, "nullable_s")
    assert len(out_s) == 4

    df = pd.DataFrame({"A": [1.0, pd.NA, 3.0, 4.0]}, index=dates, dtype="Float64")
    comp = _compact_panel_frame(df)
    assert comp.dtypes["A"] == np.float32
    assert math.isnan(float(comp.iloc[1, 0]))


def test_admission_gate0_nat_cutoff_and_bool_factor_and_checkpoint_validation() -> None:
    """Gate 0 must handle NaT cutoff_date; factor bools must fail fast; checkpoint must fail closed."""
    dates = pd.bdate_range("2020-01-02", periods=30)
    syms = [f"S{i:02d}" for i in range(10)]
    close = pd.DataFrame(10.0, index=dates, columns=syms)
    elig = pd.DataFrame(True, index=dates, columns=syms)

    # Boolean factor must be rejected upfront
    bool_fac = pd.DataFrame(True, index=dates, columns=syms)
    with pytest.raises(TypeError):
        fe.audit_factor_admission("bool_f", bool_fac, close, eligible=elig, require_long_only=False)

    # NaT cutoff_date in precomputed PitAuditResult must not raise ValueError("NaTType does not support date")
    rng = np.random.default_rng(1)
    num_fac = pd.DataFrame(rng.normal(size=(len(dates), len(syms))), index=dates, columns=syms)
    nat_pit = PitTruncationAuditResult(
        cutoff_date=pd.NaT,
        max_abs_diff=0.0,
        n_changed_cells=0,
        n_compared_cells=0,
        passes=False,
    )
    res = fe.audit_factor_admission(
        "nat_pit_f",
        num_fac,
        close,
        eligible=elig,
        require_pit_audit=True,
        pit_audit_result=nat_pit,
        require_long_only=False,
    )
    g0 = [g for g in res.gates if g.name == "gate0_pit_causality"][0]
    assert g0.passed is False
    assert "cutoff=NaT" in g0.detail

    # _deserialize_admission_result must fail closed on bad route or bool effective_direction
    base_obj = {
        "factor_name": "f1",
        "admitted": True,
        "route": "MAIN_POOL",
        "gates": [],
        "lifecycle_state": "ACTIVE",
        "effective_direction": 1,
    }
    with pytest.raises(ValueError, match="route"):
        _deserialize_admission_result({**base_obj, "route": "INVALID_ROUTE"})
    with pytest.raises(ValueError, match="effective_direction"):
        _deserialize_admission_result({**base_obj, "effective_direction": True})
    with pytest.raises(ValueError, match="effective_direction"):
        _deserialize_admission_result({**base_obj, "effective_direction": 0})
    with pytest.raises(ValueError, match="lifecycle_state"):
        _deserialize_admission_result({**base_obj, "lifecycle_state": ""})


# ---------------------------------------------------------------------------
# 4. Repo-Wide AST Static Invariant Guards
# ---------------------------------------------------------------------------


def test_ast_guard_unified_date_parsing() -> None:
    """All pd.to_datetime / pd.Timestamp calls in src/factor_evaluation must be centralized in _validate.py."""
    src_dir = Path(__file__).resolve().parents[1] / "src" / "factor_evaluation"
    violations: list[str] = []
    for py in sorted(src_dir.glob("*.py")):
        if py.name == "_validate.py":
            continue
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                attr = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
                if attr in ("to_datetime", "Timestamp"):
                    violations.append(f"{py.name}:{node.lineno} calls {attr}()")
    assert not violations, f"Date parsing calls found outside _validate.py: {violations}"


def test_ast_guard_strict_json_serialization() -> None:
    """All json.dumps must enforce allow_nan=False and all json.loads must enforce parse_constant."""
    src_dir = Path(__file__).resolve().parents[1] / "src" / "factor_evaluation"
    violations: list[str] = []
    for py in sorted(src_dir.glob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "json"
            ):
                kw = {k.arg: k.value for k in node.keywords if k.arg}
                if node.func.attr == "dumps":
                    allow_nan = kw.get("allow_nan")
                    if not (isinstance(allow_nan, ast.Constant) and allow_nan.value is False):
                        violations.append(f"{py.name}:{node.lineno} json.dumps missing allow_nan=False")
                elif node.func.attr == "loads":
                    if "parse_constant" not in kw:
                        violations.append(f"{py.name}:{node.lineno} json.loads missing parse_constant")
    assert not violations, f"Non-strict JSON calls found: {violations}"


def test_ast_guard_no_bare_except() -> None:
    """Zero bare except: clauses are allowed in src/factor_evaluation."""
    src_dir = Path(__file__).resolve().parents[1] / "src" / "factor_evaluation"
    violations: list[str] = []
    for py in sorted(src_dir.glob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                violations.append(f"{py.name}:{node.lineno} bare except:")
    assert not violations, f"Bare except clauses found: {violations}"


def test_sqrt_cap_weighting_ignores_negative_market_cap_without_runtime_warning() -> None:
    """weighting='sqrt_cap' must not emit RuntimeWarning when market_cap has negative cells."""
    dates = pd.bdate_range("2020-01-02", periods=15)
    syms = [f"S{i:02d}" for i in range(6)]
    rng = np.random.default_rng(11)
    fac = pd.DataFrame(rng.normal(size=(len(dates), len(syms))), index=dates, columns=syms)
    ret = pd.DataFrame(0.005, index=dates, columns=syms)
    elig = pd.DataFrame(True, index=dates, columns=syms)
    elig.iloc[:, 0] = False
    mcap = pd.DataFrame(1e9, index=dates, columns=syms)
    mcap.iloc[:, 0] = -500.0
    bench = pd.Series(0.002, index=dates)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        pf = fe.factor_portfolios(
            fac,
            asset_returns=ret,
            eligible=elig,
            decision_dates=dates[::5],
            entry_shift=1,
            groups=2,
            min_members=2,
            direction="high",
            benchmark_returns=bench,
            buy_cost_bps=0.0,
            sell_cost_bps=0.0,
            weighting="sqrt_cap",
            market_cap=mcap,
        )
    assert not pf.groups.empty


def test_evaluate_slices_rejects_non_mapping_with_type_error() -> None:
    """evaluate_slices must raise a clear TypeError (not ambiguous Series truth value) for non-mapping."""
    dates = pd.bdate_range("2020-01-02", periods=10)
    syms = ["A", "B", "C", "D"]
    fac = pd.DataFrame(1.0, index=dates, columns=syms)
    ret = pd.DataFrame(0.01, index=dates, columns=syms)
    elig = pd.DataFrame(True, index=dates, columns=syms)
    bad_slices = pd.Series(["bull"] * len(dates), index=dates)

    with pytest.raises(TypeError, match="mapping"):
        fe.evaluate_slices(
            fac,
            forward_returns=ret,
            eligible=elig,
            slices=bad_slices,  # type: ignore[arg-type]
            entry_shift=1,
            horizon=1,
            method="rank",
            min_observations=2,
            min_dates=2,
            groups=2,
            nw_lags=0,
        )


def test_pbo_extreme_scale_no_overflow_runtime_warning() -> None:
    """PBO must not overflow float64 squaring on extreme-magnitude return streams (e.g. 1e160)."""
    dates = pd.bdate_range("2020-01-02", periods=120)
    df = pd.DataFrame(
        {
            "const_huge": np.full(120, 1e160, dtype=np.float64),
            "ramp_huge": np.linspace(0.0, 1e160, 120, dtype=np.float64),
        },
        index=dates,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res = fe.probability_of_backtest_overfitting(df, n_partitions=6)
    assert res.pbo == 0.0


def test_deserialize_admission_result_rejects_string_bool_coercion() -> None:
    """Checkpoint deserialization must reject non-bool 'admitted' / 'passed' (e.g. 'false' -> True trap)."""
    base = {
        "factor_name": "f1",
        "admitted": True,
        "route": "MAIN_POOL",
        "gates": [{"name": "g1", "passed": True, "metric_value": 0.5, "threshold": 0.3}],
        "lifecycle_state": "ACTIVE",
        "effective_direction": 1,
    }
    with pytest.raises(ValueError, match="admitted"):
        _deserialize_admission_result({**base, "admitted": "false"})
    with pytest.raises(ValueError, match="passed"):
        _deserialize_admission_result(
            {**base, "gates": [{"name": "g1", "passed": "false", "metric_value": 0.5, "threshold": 0.3}]}
        )
    with pytest.raises(ValueError, match="gates"):
        _deserialize_admission_result({**base, "gates": "not_a_list"})


# ---------------------------------------------------------------------------
# Round 5: Extreme-scale overflow guards, strict checkpoint numeric/bool
# parsing, and batch/stream priority parity on errored/no-overlap candidates
# ---------------------------------------------------------------------------


def test_deflated_sharpe_ratio_extreme_scale_no_overflow_warning() -> None:
    from factor_evaluation.overfit import _annualized_cagr_sharpe, deflated_sharpe_ratio

    rng = np.random.default_rng(2026)
    idx = pd.date_range("2020-01-01", periods=80, freq="B")
    base = rng.normal(0.01, 0.02, size=80)
    scaled = base * 1e160

    r_base = deflated_sharpe_ratio(pd.Series(base, index=idx), num_trials=5)
    r_scaled = deflated_sharpe_ratio(pd.Series(scaled, index=idx), num_trials=5)
    assert math.isfinite(r_scaled.observed_sharpe)
    assert math.isfinite(r_scaled.skewness)
    assert math.isfinite(r_scaled.kurtosis)
    assert math.isclose(r_scaled.observed_sharpe, r_base.observed_sharpe, rel_tol=1e-10)
    assert math.isclose(r_scaled.skewness, r_base.skewness, rel_tol=1e-10)
    assert math.isclose(r_scaled.kurtosis, r_base.kurtosis, rel_tol=1e-10)

    cagr_s, sh_s = _annualized_cagr_sharpe(scaled, 252)
    _, sh_b = _annualized_cagr_sharpe(base, 252)
    assert math.isfinite(sh_s)
    assert math.isclose(sh_s, sh_b, rel_tol=1e-10)
    assert cagr_s == math.inf or math.isfinite(cagr_s)


def test_attribution_const_safe_sharpe_extreme_scale_no_overflow() -> None:
    from factor_evaluation.attribution import _const_safe_sharpe_and_t

    rng = np.random.default_rng(7)
    base = rng.normal(0.005, 0.02, size=60)
    scaled = base * 1e160

    t_b, sh_b, _ = _const_safe_sharpe_and_t(base, 252)
    t_s, sh_s, _ = _const_safe_sharpe_and_t(scaled, 252)
    assert math.isfinite(t_s) and math.isfinite(sh_s)
    assert math.isclose(t_s, t_b, rel_tol=1e-10)
    assert math.isclose(sh_s, sh_b, rel_tol=1e-10)


def test_tail_crash_correlation_extreme_scale_no_overflow() -> None:
    from factor_evaluation.orthogonality import tail_crash_correlation

    rng = np.random.default_rng(99)
    idx = pd.date_range("2020-01-01", periods=100, freq="B")
    mkt = rng.normal(0.0, 0.02, size=100)
    a = 0.6 * mkt + rng.normal(0.0, 0.01, size=100)
    b = 0.5 * mkt + rng.normal(0.0, 0.01, size=100)

    res_base = tail_crash_correlation(
        pd.Series(a, index=idx),
        pd.Series(b, index=idx),
        market_returns=pd.Series(mkt, index=idx),
    )
    res_big = tail_crash_correlation(
        pd.Series(a * 1e160, index=idx),
        pd.Series(b * 1e160, index=idx),
        market_returns=pd.Series(mkt * 1e160, index=idx),
    )
    for k in ("full_corr", "normal_corr", "tail_corr", "tail_corr_delta"):
        assert math.isfinite(res_big[k])
        assert math.isclose(res_big[k], res_base[k], rel_tol=1e-10, abs_tol=1e-12)


def test_deserialize_admission_result_rejects_bool_and_non_finite_numeric_fields() -> None:
    from factor_evaluation.admission import _deserialize_admission_result

    base_rec: dict[str, object] = {
        "factor_name": "f1",
        "admitted": True,
        "route": "MAIN_POOL",
        "gates": [{"name": "gate1_coverage", "passed": True, "metric_value": 0.9, "threshold": 0.7}],
        "lifecycle_state": "WATCHLIST",
        "effective_direction": 1,
    }
    # Valid baseline succeeds
    ok = _deserialize_admission_result(base_rec)
    assert ok.admitted is True

    # Bool in float/int fields, string "Infinity", and empty lifecycle_state must fail closed
    bad_variants = [
        {**base_rec, "non_overlapping_icir": True},
        {**base_rec, "non_overlapping_icir": "Infinity"},
        {**base_rec, "non_overlapping_n": True},
        {**base_rec, "eval_window_days": False},
        {**base_rec, "lifecycle_state": ""},
        {**base_rec, "gates": [{"name": "g1", "passed": True, "metric_value": "NaN", "threshold": 0.5}]},
        {**base_rec, "group_cagrs": [True]},
        {**base_rec, "group_cagrs": ["Infinity"]},
        {**base_rec, "conditional_icir_by_regime": {"bull": True}},
        {**base_rec, "conditional_icir_by_regime": {"bull": "NaN"}},
    ]
    for bad in bad_variants:
        with pytest.raises(ValueError):
            _deserialize_admission_result(bad)


def test_stream_vs_batch_priority_order_parity_with_no_overlap_and_negative_icir() -> None:
    from factor_evaluation.admission import audit_factor_batch, audit_factor_stream

    rng = np.random.default_rng(11)
    idx = pd.date_range("2020-01-01", periods=60, freq="B")
    cols = [f"S{i}" for i in range(12)]
    ret = pd.DataFrame(rng.normal(0.0005, 0.015, size=(60, 12)), index=idx, columns=cols)
    close = (1.0 + ret).cumprod() * 100.0
    elig = pd.DataFrame(True, index=idx, columns=cols)
    bench = ret.mean(axis=1)

    # Anti-correlated factor (negative ICIR under direction=1) vs no-overlap factor
    fwd5 = close.shift(-6) / close.shift(-1) - 1.0
    neg_fac = -fwd5.fillna(0.0)
    no_ov_fac = pd.DataFrame(
        1.0,
        index=pd.date_range("2010-01-01", periods=10, freq="B"),
        columns=cols,
    )
    cands = {"z_no_overlap": no_ov_fac, "a_neg_icir": neg_fac}

    batch_res = audit_factor_batch(
        cands,
        close,
        eligible=elig,
        benchmark_returns=bench,
        direction=1,
        primary_horizon=5,
        min_cross_section=5,
        isolate_candidate_errors=True,
    )
    stream_res = audit_factor_stream(
        list(cands.keys()),
        lambda k: cands[k],
        close,
        eligible=elig,
        benchmark_returns=bench,
        direction=1,
        primary_horizon=5,
        min_cross_section=5,
        isolate_candidate_errors=True,
    )
    assert list(batch_res.summary["factor_name"]) == list(stream_res.summary["factor_name"])
    assert list(stream_res.summary["factor_name"]) == ["a_neg_icir", "z_no_overlap"]


def test_stream_checkpoint_resume_error_priority_and_bool_no_overlap_parity(tmp_path: Path) -> None:
    from factor_evaluation.admission import audit_factor_batch, audit_factor_stream

    rng = np.random.default_rng(13)
    idx = pd.date_range("2020-01-01", periods=60, freq="B")
    cols = [f"S{i}" for i in range(12)]
    ret = pd.DataFrame(rng.normal(0.0005, 0.015, size=(60, 12)), index=idx, columns=cols)
    close = (1.0 + ret).cumprod() * 100.0
    elig = pd.DataFrame(True, index=idx, columns=cols)
    bench = ret.mean(axis=1)

    fwd5 = close.shift(-6) / close.shift(-1) - 1.0
    noise = pd.DataFrame(rng.normal(0.0, 0.02, size=fwd5.shape), index=idx, columns=cols)
    neg_fac = -fwd5.fillna(0.0) + noise
    bool_no_ov = pd.DataFrame(
        True,
        index=pd.date_range("2010-01-01", periods=10, freq="B"),
        columns=cols,
    )
    cands = {"a_bool_no_ov": bool_no_ov, "b_neg_icir": neg_fac}
    ckpt = tmp_path / "stream_ckpt.jsonl"

    batch_res = audit_factor_batch(
        cands,
        close,
        eligible=elig,
        benchmark_returns=bench,
        direction=1,
        primary_horizon=5,
        min_cross_section=5,
        isolate_candidate_errors=True,
    )
    vers = {k: f"immutable_v1_{k}" for k in cands}
    first_stream = audit_factor_stream(
        list(cands.keys()),
        lambda k: cands[k],
        close,
        eligible=elig,
        benchmark_returns=bench,
        direction=1,
        primary_horizon=5,
        min_cross_section=5,
        isolate_candidate_errors=True,
        checkpoint_path=ckpt,
        factor_versions=vers,
    )
    resumed_stream = audit_factor_stream(
        list(cands.keys()),
        lambda k: (_ for _ in ()).throw(AssertionError("should load from checkpoint")),
        close,
        eligible=elig,
        benchmark_returns=bench,
        direction=1,
        primary_horizon=5,
        min_cross_section=5,
        isolate_candidate_errors=True,
        checkpoint_path=ckpt,
        factor_versions=vers,
    )

    assert batch_res.results["a_bool_no_ov"].gates[0].name == "gate0_data_hygiene"
    assert first_stream.results["a_bool_no_ov"].gates[0].name == "gate0_data_hygiene"
    assert resumed_stream.results["a_bool_no_ov"].gates[0].name == "gate0_data_hygiene"
    assert list(batch_res.summary["factor_name"]) == ["b_neg_icir", "a_bool_no_ov"]
    assert list(first_stream.summary["factor_name"]) == ["b_neg_icir", "a_bool_no_ov"]
    assert list(resumed_stream.summary["factor_name"]) == ["b_neg_icir", "a_bool_no_ov"]

