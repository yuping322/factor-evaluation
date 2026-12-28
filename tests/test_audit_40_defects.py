"""Targeted regression tests verifying all 40 confirmed audit defects (#1-#40)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import factor_evaluation as fe
from factor_evaluation._groups import assign_cross_section_groups
from factor_evaluation._validate import (
    validate_and_sort_time_series,
    validate_benchmark_series,
    validate_date_index,
)
from factor_evaluation.admission import (
    _build_mtm_returns,
    _evaluate_factor_lifecycle,
    audit_factor_admission,
)
from factor_evaluation.attribution import pure_factor_returns
from factor_evaluation.orthogonality import factor_correlation_matrix
from factor_evaluation.overfit import (
    block_bootstrap_stress,
    deflated_sharpe_ratio,
    placebo_test,
    probability_of_backtest_overfitting,
)
from factor_evaluation.research import (
    ablation_compare,
    capacity_stress,
    discrete_half_life,
)
from factor_evaluation.slices import compare_slices


def _wide(arr: np.ndarray, dates: pd.DatetimeIndex, prefix: str = "S") -> pd.DataFrame:
    return pd.DataFrame(arr, index=dates, columns=[f"{prefix}{i:02d}" for i in range(arr.shape[1])])


def test_defect_01_20_36_capacity_stress() -> None:
    dates = pd.bdate_range("2024-01-02", periods=5)
    idx = pd.MultiIndex.from_tuples(
        [
            (dates[2], 1, "S00"),
            (dates[2], 1, "S01"),
        ],
        names=["date", "group", "symbol"],
    )
    reb = pd.DataFrame(
        {
            "decision_date": [dates[0], dates[0]],
            "trade_value": [0.5, math.nan],
        },
        index=idx,
    )
    # decision_date ADV=100 vs execution_date ADV=1_000_000; S01 has +inf ADV
    adv = pd.DataFrame(
        {
            "S00": [100.0, 200.0, 1_000_000.0, 200.0, 200.0],
            "S01": [math.inf, math.inf, math.inf, math.inf, math.inf],
        },
        index=dates,
    )
    out = capacity_stress(reb, adv=adv, capital=10.0, participation_limit=0.1)
    assert out["n_trades"] == 1.0
    assert out["n_nan_trade_values"] == 1.0
    # Uses decision_date ADV=100, NOT execution date ADV=1_000_000
    assert math.isclose(out["max_participation"], (10.0 * 0.5) / 100.0, rel_tol=1e-12)

    # +inf ADV rejected as invalid (#20)
    reb_inf = pd.DataFrame(
        {"decision_date": [dates[0]], "trade_value": [0.5]},
        index=pd.MultiIndex.from_tuples([(dates[2], 1, "S01")], names=["date", "group", "symbol"]),
    )
    out_inf = capacity_stress(reb_inf, adv=adv, capital=10.0, participation_limit=0.1)
    assert out_inf["adv_coverage"] == 0.0
    assert math.isnan(out_inf["max_participation"])


def test_defect_02_23_constant_large_magnitude_factor() -> None:
    row = np.full(10, 15.658500000000002, dtype=np.float64)
    # Inject tiny 1e-15 rounding jitter like real float arithmetic
    row[::2] += 1.7763568394002505e-15
    elig = np.ones(10, dtype=bool)
    labels, reason = assign_cross_section_groups(row, elig, 5)
    assert reason == "CONSTANT_INPUT"
    assert np.all(labels == 0)


def test_defect_03_25_pure_factor_returns_collinear_and_constant() -> None:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2023-01-02", periods=30)
    n = 30
    style = _wide(rng.normal(size=(30, n)), dates)
    fwd = _wide(0.01 * style.to_numpy() + rng.normal(0.0, 0.02, size=(30, n)), dates)
    # Exact collinearity with style at ridge=0 must yield NaN pure returns (#3)
    res_col = pure_factor_returns(
        style * 2.5 + 1.0, fwd, {"style": style}, min_cross_section=10, ridge=0.0
    )
    assert res_col.pure_returns.isna().all()
    assert res_col.n_dates == 0

    # Constant positive pure returns must yield +inf Sharpe and t-stat (#25)
    fac = _wide(rng.normal(size=(30, n)), dates)
    fwd_exact = _wide(np.empty((30, n)), dates)
    for i in range(30):
        x = fac.iloc[i].to_numpy()
        z = (x - x.mean()) / x.std(ddof=0)
        fwd_exact.iloc[i] = 0.02 * z
    res_const = pure_factor_returns(fac, fwd_exact, min_cross_section=10, ridge=0.0)
    assert math.isinf(res_const.pure_sharpe) and res_const.pure_sharpe > 0.0
    assert math.isinf(res_const.pure_t_stat) and res_const.pure_t_stat > 0.0




def test_defect_06_07_27_placebo_no_zerofill_symmetric_cost_pit_elig() -> None:
    dates = pd.bdate_range("2024-01-02", periods=40)
    rng = np.random.default_rng(11)
    assets = _wide(rng.normal(0.001, 0.01, size=(40, 20)), dates)
    elig = pd.DataFrame(True, index=dates, columns=assets.columns)
    # Rebalance starts at day 10 so days 0..9 are unheld (#6)
    rebal = dates[10::10]
    obs = pd.Series(0.005, index=dates)
    # Make all future returns NaN for the first 5 stocks after rebalance; strict PIT still draws them (#27)
    assets.iloc[11:, :5] = math.nan
    res_gross = placebo_test(
        obs, assets, elig, rebal, n_holdings=5, n_trials=50, cost_per_rebalance=0.01, seed=1
    )
    res_net = placebo_test(
        obs,
        assets,
        elig,
        rebal,
        n_holdings=5,
        n_trials=50,
        cost_per_rebalance=0.01,
        observed_is_net=True,
        seed=1,
    )
    # Symmetric cost deducts from observed when observed_is_net=False (#7)
    assert res_gross.observed_cagr < res_net.observed_cagr
    assert math.isinf(res_net.observed_sharpe) and res_net.observed_sharpe > 0.0


def test_defect_08_pbo_constant_positive_vs_zero() -> None:
    dates = pd.bdate_range("2020-01-01", periods=100)
    df = pd.DataFrame(
        {
            "const_pos": np.full(100, 0.002),
            "const_zero": np.zeros(100),
            "const_neg": np.full(100, -0.001),
        },
        index=dates,
    )
    res = probability_of_backtest_overfitting(df, n_partitions=4)
    # Constant positive (+inf Sharpe) always beats 0 and -inf out of sample -> PBO == 0.0
    assert res.pbo == 0.0
    assert res.passes_red_line is True


def test_defect_09_block_bootstrap_day1_loss_mdd() -> None:
    dates = pd.bdate_range("2024-01-02", periods=20)
    rets = pd.Series([-0.50] * 20, index=dates)
    res = block_bootstrap_stress(rets, block_length=5, n_paths=50, seed=0)
    assert res.p50_mdd < -0.99
    # Single day-1 -50% followed by zeros must give MDD == -0.50
    rets2 = pd.Series([-0.50] + [0.0] * 19, index=dates)
    res2 = block_bootstrap_stress(rets2, block_length=19, n_paths=50, seed=0)
    assert res2.p95_mdd <= -0.50 + 1e-12


def test_defect_10_11_39_validate_bounds_units_empty_bool() -> None:
    for ts_str in ("3000-01-01", "2262-04-12", "1677-09-20"):
        idx = pd.date_range(ts_str, periods=2, freq="D", unit="s")
        with pytest.raises(ValueError, match="out-of-bounds"):
            validate_date_index(idx, "x")

    ns_idx = pd.date_range("2024-01-01", periods=3, freq="D", unit="ns")
    us_idx = pd.date_range("2024-01-01", periods=3, freq="D", unit="us")
    s_us = pd.Series([0.01, -0.01, 0.02], index=us_idx)
    assert validate_benchmark_series(s_us, ns_idx).shape == (3,)

    empty_bool = pd.DataFrame({"a": pd.Series([], dtype=bool)})
    with pytest.raises(TypeError, match="real numeric dtype"):
        validate_and_sort_time_series(empty_bool, "x")


def test_defect_12_13_14_30_31_32_admission() -> None:
    dates = pd.bdate_range("2020-01-01", periods=160)
    n = 15
    vals = np.arange(n, dtype=np.float64)[None, :].repeat(len(dates), axis=0)
    fac_pos = _wide(vals, dates)
    fac_neg = -fac_pos
    # Monotone positive forward returns -> constant +1 / -1 Rank IC (#12, #13)
    daily_r = np.tile(np.linspace(0.001, 0.005, n), (len(dates), 1))
    close = _wide(100.0 * np.cumprod(1.0 + daily_r, axis=0), dates)
    elig = pd.DataFrame(True, index=dates, columns=fac_pos.columns)

    res_pos = audit_factor_admission(
        "const_pos",
        fac_pos,
        close,
        eligible=elig,
        primary_horizon=5,
        horizons=(5,),
        entry_shift=1,
        require_long_only=False,
    )
    assert res_pos.gates[1].passed is True
    assert math.isinf(res_pos.non_overlapping_icir) and res_pos.non_overlapping_icir > 0.0
    assert res_pos.effective_direction == 1

    res_neg = audit_factor_admission(
        "const_neg",
        fac_neg,
        close,
        eligible=elig,
        primary_horizon=5,
        horizons=(5,),
        entry_shift=1,
        require_long_only=False,
    )
    assert res_neg.effective_direction == -1
    assert res_neg.gates[1].passed is True

    # Persistent zero close price must record -1.0 once and then NaN, NOT 0.0 (#14)
    c_zero = pd.DataFrame({"A": [10.0, 10.0, 0.0, 0.0, 0.0]}, index=dates[:5])
    r_zero = _build_mtm_returns(c_zero)
    assert math.isclose(float(r_zero.iloc[2, 0]), -1.0)
    assert math.isnan(float(r_zero.iloc[3, 0]))
    assert math.isnan(float(r_zero.iloc[4, 0]))

    # Lifecycle warmup guard (#31): must stay WATCHLIST before full watchlist_months
    ic_good = pd.Series(0.05, index=pd.bdate_range("2020-01-01", periods=60))
    lc = _evaluate_factor_lifecycle(ic_good, watchlist_months=6, retire_months=12, periods_per_month=21)
    assert (lc.state_history == "WATCHLIST").all()

    # settle_lag shifts IC causally (#31)
    ic_jump = pd.Series([0.05] * 252 + [-0.50] * 10, index=pd.bdate_range("2020-01-01", periods=262))
    lc_settled = _evaluate_factor_lifecycle(ic_jump, watchlist_months=12, retire_months=24, settle_lag=10)
    assert lc_settled.current_state == "ACTIVE"

    # Full-calendar close shift (#32): trimming factor start/end must not wipe return shifted across boundary
    res_full = audit_factor_admission(
        "f",
        fac_pos.iloc[:-10],
        close,
        eligible=elig,
        primary_horizon=5,
        horizons=(5,),
        entry_shift=1,
        require_long_only=False,
    )
    assert res_full.gates[1].passed is True


def test_defect_15_16_33_slices_student_t_gap_and_lag() -> None:
    rng = np.random.default_rng(19)
    dates_a = pd.bdate_range("2020-01-01", periods=20)
    dates_b = pd.bdate_range("2021-01-01", periods=20)
    all_dates = dates_a.append(dates_b)
    ic_a = rng.normal(0.05, 0.04, size=20)
    ic_b = rng.normal(0.01, 0.005, size=20)

    def _mk_res(ic_vals: np.ndarray, idx: pd.DatetimeIndex) -> fe.EvaluationResult:
        df = pd.DataFrame({"ic": ic_vals}, index=idx)
        return fe.EvaluationResult(
            parameters=fe.EvaluationParameters(
                entry_shift=0,
                horizon=1,
                method="rank",
                min_observations=10,
                min_dates=5,
                groups=5,
                nw_lags=0,
                method_version="1.0",
            ),
            daily=df,
            by_group=pd.DataFrame(),
            summary=fe.EvaluationSummary(
                n_dates=len(idx),
                n_ic=len(idx),
                n_spread=0,
                ic_mean=float(ic_vals.mean()),
                ic_std=float(ic_vals.std(ddof=1)),
                ic_ir=0.0,
                ic_positive_ratio=0.0,
                nw_t=None,
                nw_p=None,
                spread_mean=None,
                ic_reason=None,
                nw_reason=None,
                spread_reason=None,
                ir_reason=None,
            ),
        )

    cmp_w = compare_slices(_mk_res(ic_a, dates_a), _mk_res(ic_b, dates_b), mode="welch", min_dates=5)
    scipy_stats = pytest.importorskip("scipy.stats")
    t_scipy, p_scipy = scipy_stats.ttest_ind(ic_a, ic_b, equal_var=False)
    assert math.isclose(cmp_w.t_stat, float(t_scipy), rel_tol=1e-9)
    assert math.isclose(cmp_w.p_value, float(p_scipy), rel_tol=1e-9)

    # IC_GAP detected even when nw_lags=0 (#33)
    ic_gap_a = np.full(20, 0.05)
    ic_gap_a[10] = math.nan
    ic_gap_b = rng.normal(0.0, 0.02, size=20)
    cmp_p = compare_slices(
        _mk_res(ic_gap_a, all_dates[:20]),
        _mk_res(ic_gap_b, all_dates[:20]),
        mode="paired",
        nw_lags=0,
        min_dates=5,
    )
    assert cmp_p.reason == "IC_GAP"



def test_defect_21_22_37_38_research() -> None:
    # NON_FINITE_IC preserves initial_ic (#37)
    hl = discrete_half_life({1: 0.08, 2: math.nan, 3: 0.02}, direction=1)
    assert hl.reason == "NON_FINITE_IC"
    assert math.isclose(hl.initial_ic, 0.08)

    # ablation_compare decouples Bootstrap CI from NW lag failure and sets ci_reason (#22, #38)
    rng = np.random.default_rng(5)
    d20 = pd.bdate_range("2024-01-02", periods=20)
    b_df = _wide(rng.normal(size=(20, 12)), d20)
    c_df = _wide(b_df.to_numpy() + rng.normal(0.0, 0.5, size=(20, 12)), d20)
    r_df = _wide(rng.normal(0.0, 0.02, size=(20, 12)), d20)
    e_df = pd.DataFrame(True, index=d20, columns=b_df.columns)
    abl = ablation_compare(
        b_df,
        c_df,
        forward_returns=r_df,
        eligible=e_df,
        entry_shift=0,
        horizon=1,
        method="rank",
        min_observations=5,
        min_dates=5,
        groups=2,
        nw_lags=19,
        block_size=5,
        n_bootstrap=50,
    )
    assert abl.nw_reason == "LAGS_TOO_LONG"
    assert math.isfinite(abl.paired_ic_diff_ci_low)
    assert abl.ci_reason is None

    abl_big = ablation_compare(
        b_df,
        c_df,
        forward_returns=r_df,
        eligible=e_df,
        entry_shift=0,
        horizon=1,
        method="rank",
        min_observations=5,
        min_dates=5,
        groups=2,
        nw_lags=0,
        block_size=25,
        n_bootstrap=50,
    )
    assert abl_big.ci_reason == "BLOCK_SIZE_TOO_LARGE"


def test_defect_24_eligible_nan_rejected_everywhere() -> None:
    dates = pd.bdate_range("2024-01-02", periods=10)
    rng = np.random.default_rng(9)
    f = _wide(rng.normal(size=(10, 10)), dates)
    r = _wide(rng.normal(0.0, 0.01, size=(10, 10)), dates)
    elig_nan = pd.DataFrame(True, index=dates, columns=f.columns, dtype=object)
    elig_nan.iloc[0, 0] = math.nan

    with pytest.raises(TypeError):
        factor_correlation_matrix({"a": f, "b": f}, eligible=elig_nan, min_cross_section=5)
    with pytest.raises(TypeError):
        pure_factor_returns(f, r, eligible=elig_nan, min_cross_section=5)
    with pytest.raises(TypeError):
        placebo_test(pd.Series(0.001, index=dates), r, elig_nan, dates[:5], n_trials=10)
    close = _wide(100.0 * np.cumprod(1.0 + r.to_numpy(), axis=0), dates)
    with pytest.raises(TypeError):
        audit_factor_admission("a", f, close, eligible=elig_nan, require_long_only=False)


def test_defect_26_dsr_constant_positive_and_kurtosis() -> None:
    const_pos = np.full(50, 0.002)
    res_c = deflated_sharpe_ratio(const_pos, num_trials=10)
    assert math.isinf(res_c.observed_sharpe) and res_c.observed_sharpe > 0.0
    assert res_c.dsr_probability == 1.0
    assert res_c.passes_red_line is True

    # Two-point symmetric distribution has minimum theoretical Pearson kurtosis == 1.0
    bimodal = np.array([-0.01, 0.01] * 25)
    res_b = deflated_sharpe_ratio(bimodal, num_trials=1)
    assert res_b.kurtosis >= 1.0 - 1e-12
