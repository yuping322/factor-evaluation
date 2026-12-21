"""Tests for new v1.1 anti-pitfall capabilities, portfolio constraints, and deprecations."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import factor_evaluation as fe


def _panel(arr: np.ndarray, dates: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame(arr, index=dates, columns=[f"S{i:02d}" for i in range(arr.shape[1])])


def test_hygiene_diagnostics() -> None:
    rng = np.random.default_rng(101)
    dates = pd.bdate_range("2023-01-02", periods=60)
    rets = _panel(rng.normal(0.0, 0.02, size=(60, 20)), dates)
    # Factor leaks contemporaneous return (shift=0)
    leaky = rets.copy()
    ll = fe.diagnose_lead_lag(leaky, rets, max_shift=3, min_cross_section=10)
    assert ll.suspect_leakage is True
    assert ll.best_shift == 0

    # Clean causal factor predicts t+1
    causal_f = rets.shift(-1)
    ll_ok = fe.diagnose_lead_lag(causal_f, rets, max_shift=3, min_cross_section=10)
    assert ll_ok.best_shift == 1

    # PIT truncation audit
    full_out = rets.rolling(5).mean()
    trunc_out = rets.iloc[:40].rolling(5).mean()
    assert fe.audit_pit_truncation(full_out, trunc_out).passes is True
    bad_trunc = trunc_out.copy()
    bad_trunc.iloc[10, 0] = 999.0
    assert fe.audit_pit_truncation(full_out, bad_trunc).passes is False

    # Return panel audit
    r_bad = rets.copy()
    r_bad.iloc[0, 0] = 0.0
    r_bad.iloc[1, 0] = 0.80
    r_bad.iloc[2, 0] = math.inf
    aud = fe.audit_return_panel(r_bad, extreme_threshold=0.50)
    assert aud.has_infinite is True
    assert aud.extreme_count >= 1

    # Zero inflation detection
    z_fac = _panel(np.zeros((20, 20)), dates[:20])
    z_fac.iloc[:, :3] = 1.0
    zi = fe.detect_zero_inflation(z_fac, threshold=0.50)
    assert zi.flagged is True

    # Scale exposure detection
    cap = _panel(np.tile(np.arange(1.0, 21.0), (20, 1)), dates[:20])
    se = fe.diagnose_scale_exposure(cap, cap, threshold=0.30)
    assert se.flagged is True
    assert se.mean_corr > 0.99


def test_zero_rng_shift_placebos() -> None:
    rng = np.random.default_rng(202)
    dates = pd.bdate_range("2022-01-03", periods=80)
    fac = _panel(rng.normal(size=(80, 30)), dates)
    fwd = _panel(0.05 * fac.to_numpy() + rng.normal(0.0, 0.02, size=(80, 30)), dates)

    p_time = fe.circular_shift_placebo(fac, fwd, n_shifts=19, min_shift=5, min_cross_section=10)
    p_time_2 = fe.circular_shift_placebo(fac, fwd, n_shifts=19, min_shift=5, min_cross_section=10)
    assert p_time == p_time_2
    assert p_time.p_value <= 0.10

    p_cs = fe.cross_section_shift_placebo(fac, fwd, n_shifts=19, min_cross_section=10)
    assert p_cs.p_value <= 0.10


def test_long_short_neutralization_audit_purged_split_and_tail_corr() -> None:
    rng = np.random.default_rng(303)
    dates = pd.bdate_range("2022-01-03", periods=60)
    fac = _panel(rng.normal(size=(60, 25)), dates)
    fwd = _panel(0.02 * fac.to_numpy() + rng.normal(0.0, 0.01, size=(60, 25)), dates)
    elig = pd.DataFrame(True, index=dates, columns=fac.columns)

    ev = fe.evaluate(
        fac,
        forward_returns=fwd,
        eligible=elig,
        entry_shift=0,
        horizon=1,
        method="rank",
        min_observations=10,
        min_dates=10,
        groups=5,
        nw_lags=0,
    )
    lsa = fe.long_short_attribution(ev, direction=1)
    assert lsa.spread_mean > 0.0
    assert math.isclose(lsa.long_share + lsa.short_share, 1.0, rel_tol=1e-9)

    ind = _panel(np.tile(["A", "B", "C", "D", "E"], (60, 5)), dates)
    cap = _panel(np.exp(np.linspace(0.0, 2.0, 25))[None, :].repeat(60, axis=0), dates)
    raw = fac + 2.0 * np.log(cap)
    resid, _ = fe.neutralize_cross_section(raw, eligible=elig, industry=ind, market_cap=cap)
    naud = fe.neutralization_audit(raw, resid, {"log_cap": np.log(cap)}, eligible=elig)
    assert naud.max_abs_corr_after < 0.05
    assert naud.passes is True

    ps = fe.purged_oos_split(dates, dates[40], horizon=5, entry_shift=1, extra_embargo=2)
    assert len(ps.embargo_dates) == 8
    assert ps.train_dates.max() < ps.embargo_dates.min()
    assert ps.embargo_dates.max() < ps.test_dates.min()

    mkt = pd.Series(rng.normal(0.0, 0.02, size=100), index=pd.bdate_range("2020-01-01", periods=100))
    a = mkt.copy()
    b = mkt.copy()
    tc = fe.tail_crash_correlation(a, b, market_returns=mkt, tail_quantile=0.10, min_tail_obs=5)
    assert math.isclose(tc["tail_corr"], 1.0, rel_tol=1e-9)

    # cluster_deduplicate(mode='ic_series')
    ic_df = pd.DataFrame({"x1": mkt, "x2": mkt * 0.99 + 1e-4, "y": rng.normal(size=100)})
    dedup = fe.cluster_deduplicate(ic_df, mode="ic_series", corr_threshold=0.80, method="pearson")
    assert set(dedup.kept_factors) == {"x1", "y"}


def test_portfolios_constraints_benchmarks_and_extended_summary() -> None:
    rng = np.random.default_rng(404)
    dates = pd.bdate_range("2023-01-02", periods=50)
    cols = [f"S{i:02d}" for i in range(12)]
    fac = pd.DataFrame(rng.normal(size=(50, 12)), index=dates, columns=cols)
    ret = pd.DataFrame(rng.normal(0.001, 0.015, size=(50, 12)), index=dates, columns=cols)
    elig = pd.DataFrame(True, index=dates, columns=cols)
    cap = pd.DataFrame(np.linspace(1e8, 1e10, 12)[None, :].repeat(50, axis=0), index=dates, columns=cols)
    ind = pd.DataFrame(np.tile(["I1", "I1", "I2", "I3"], (50, 3)), index=dates, columns=cols)
    bms = fe.build_pool_benchmarks(ret, elig, market_cap=cap)
    assert {"equal_weight", "cap_weight"}.issubset(bms.columns)

    dec = dates[::10]
    pf = fe.factor_portfolios(
        fac,
        asset_returns=ret,
        eligible=elig,
        decision_dates=dec,
        entry_shift=1,
        groups=2,
        min_members=2,
        direction="high",
        benchmark_returns=bms["equal_weight"],
        buy_cost_bps=10.0,
        sell_cost_bps=15.0,
        weighting="sqrt_cap",
        market_cap=cap,
        max_weight=0.30,
        industry=ind,
        max_industry_weight=0.60,
        rank_buffer=1,
    )
    assert not pf.rebalances.empty
    assert float(pf.rebalances["target_weight"].max()) <= 0.30 + 1e-9

    # Extended summary
    ext = fe.summarize_portfolios_extended(pf, periods_per_year=252, min_periods=5)
    for col in (
        "active_periods",
        "active_ratio",
        "active_sharpe",
        "annualized_turnover",
        "calmar",
        "breakeven_cost_bps",
        "lo_sharpe_se",
        "lo_sharpe_tstat",
        "lo_sharpe_pvalue",
    ):
        assert col in ext.columns

    # Active return decomposition
    decomp = fe.decompose_active_return(
        pf.groups.xs(2, level="group")["net_return"].fillna(0.0),
        bms["cap_weight"].fillna(0.0),
        bms["equal_weight"].fillna(0.0),
    )
    assert math.isclose(
        decomp["total_active_ann"],
        decomp["pool_beta_ann"] + decomp["stock_selection_ann"],
        rel_tol=1e-9,
    )

    # Rebalance phases & cost stress grid
    phases = fe.evaluate_rebalance_phases(
        fac,
        asset_returns=ret,
        eligible=elig,
        horizon=5,
        entry_shift=1,
        groups=2,
        min_members=2,
        benchmark_returns=bms["equal_weight"],
        buy_cost_bps=5.0,
        sell_cost_bps=5.0,
        min_periods=5,
    )
    assert len(phases) == 5

    stress = fe.stress_test_portfolios(
        fac,
        asset_returns=ret,
        eligible=elig,
        decision_dates=dec,
        groups=2,
        min_members=2,
        benchmark_returns=bms["equal_weight"],
        cost_multipliers=(1.0, 2.0),
        entry_shifts=(0, 1),
        min_periods=5,
    )
    assert len(stress) == 4


def test_deprecation_warnings_on_migrated_helpers() -> None:
    dates = pd.bdate_range("2020-01-01", periods=20)
    ic_df = pd.DataFrame({"a": 0.05, "b": 0.02, "c": 0.01}, index=dates)
    with pytest.warns(DeprecationWarning, match="alpha_governor.allocator.weights"):
        fe.shrunk_ir_weights(ic_df, max_weight=0.5, min_weight=0.1, lag=1)

    with pytest.warns(DeprecationWarning, match="alpha_governor.allocator.weights"):
        fe.cluster_capped_weights(
            {"a": 0.8, "b": 0.1, "c": 0.1},
            {"a": "c1", "b": "c2", "c": "c3"},
            max_cluster_weight=0.5,
        )
