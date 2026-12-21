"""Unit tests for 6-gate factor admission funnel, batch deduplication, and lifecycle state machine."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

import factor_evaluation as fe
from factor_evaluation.admission import _compute_robust_half_life


def _make_persistent_panel(seed: int = 202, n_dates: int = 320, n_assets: int = 40):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    assets = [f"A{i:03d}" for i in range(n_assets)]

    latent = np.zeros((n_dates, n_assets))
    for t in range(1, n_dates):
        latent[t] = 0.95 * latent[t - 1] + rng.standard_normal(n_assets)

    daily_ret = 0.0025 * latent + rng.normal(0.0, 0.015, (n_dates, n_assets))
    close = pd.DataFrame(100.0 * np.cumprod(1.0 + daily_ret, axis=0), index=dates, columns=assets)
    good_factor = pd.DataFrame(latent, index=dates, columns=assets)
    noise_factor = pd.DataFrame(rng.standard_normal((n_dates, n_assets)), index=dates, columns=assets)
    elig = pd.DataFrame(True, index=dates, columns=assets)
    return dates, assets, close, good_factor, noise_factor, elig


def _make_hump_panel(seed: int = 404, n_dates: int = 340, n_assets: int = 50):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    assets = [f"S{i:03d}" for i in range(n_assets)]

    latent = np.zeros((n_dates, n_assets))
    for t in range(1, n_dates):
        latent[t] = 0.96 * latent[t - 1] + rng.standard_normal(n_assets)

    daily_ret = np.zeros((n_dates, n_assets))
    for t in range(n_dates):
        q = pd.Series(latent[t]).rank(pct=True).to_numpy()
        drift = np.where(
            q <= 0.20,
            -0.0040,
            np.where(q <= 0.40, 0.0010, np.where(q <= 0.60, 0.0028, np.where(q <= 0.80, 0.0020, -0.0005))),
        )
        daily_ret[t] = drift + rng.normal(0.0, 0.010, n_assets)

    close = pd.DataFrame(100.0 * np.cumprod(1.0 + daily_ret, axis=0), index=dates, columns=assets)
    factor = pd.DataFrame(latent, index=dates, columns=assets)
    elig = pd.DataFrame(True, index=dates, columns=assets)
    return close, factor, elig


def test_factor_lifecycle_transitions_and_horizon_scaling() -> None:
    rng = np.random.default_rng(101)
    dates = pd.bdate_range("2018-01-01", periods=21 * 36)
    # Strong first 12m, then dead/negative for 24m
    ic_good = rng.normal(0.05, 0.03, 21 * 12)
    ic_dead = rng.normal(-0.02, 0.03, 21 * 24)
    ic = pd.Series(np.concatenate([ic_good, ic_dead]), index=dates)

    lc = fe.evaluate_factor_lifecycle(ic, watchlist_months=12, retire_months=24, periods_per_month=21)
    assert lc.state_history.iloc[21 * 12 - 1] == "ACTIVE"
    assert lc.current_state == "RETIRED"
    assert lc.consecutive_weak_months >= 12

    # Overlapping 20d IC must scale IR by 1 / sqrt(20), not inflate by sqrt(20)
    lc_h20 = fe.evaluate_factor_lifecycle(
        ic, watchlist_months=12, retire_months=24, periods_per_month=21, horizon=20
    )
    assert math.isclose(lc_h20.trailing_12m_ir, lc.trailing_12m_ir / math.sqrt(20.0), rel_tol=1e-9)
    assert math.isclose(lc_h20.trailing_24m_ir, lc.trailing_24m_ir / math.sqrt(20.0), rel_tol=1e-9)


def test_audit_factor_admission_main_vs_reject() -> None:
    _, _, close, good_factor, noise_factor, elig = _make_persistent_panel(seed=202)

    res_good = fe.audit_factor_admission(
        "persistent_alpha",
        good_factor,
        close,
        eligible=elig,
        existing_library={"noise": noise_factor},
        min_icir=0.45,
    )
    assert res_good.admitted is True
    assert res_good.route == "MAIN_POOL"
    assert len(res_good.gates) == 6
    assert all(g.passed for g in res_good.gates)
    assert res_good.top_active_excess > 0.0
    assert res_good.long_short_spread > 0.0
    assert res_good.quantile_monotonicity >= 0.50
    assert np.isfinite(res_good.non_overlapping_tstat)
    assert 0.0 <= res_good.non_overlapping_pvalue <= 1.0

    # Redundant clone should be rejected by Gate 4
    res_dup = fe.audit_factor_admission(
        "clone_alpha",
        good_factor * 1.05,
        close,
        eligible=elig,
        existing_library={"persistent_alpha": good_factor},
        max_library_corr=0.75,
    )
    assert res_dup.admitted is False
    assert res_dup.route == "REJECT"
    assert res_dup.gates[3].passed is False


def test_audit_explicit_direction_enforced_in_gate2() -> None:
    """Explicit direction=1 must reject a strongly negatively correlated factor."""
    _, _, close, good_factor, _, elig = _make_persistent_panel(seed=303)
    inverted = -good_factor

    res_wrong_dir = fe.audit_factor_admission(
        "inverted_alpha",
        inverted,
        close,
        eligible=elig,
        direction=1,
        min_icir=0.45,
    )
    assert res_wrong_dir.admitted is False
    assert res_wrong_dir.route == "REJECT"
    assert res_wrong_dir.gates[1].passed is False
    assert res_wrong_dir.effective_direction == 1

    # With explicit direction=-1, it passes cleanly
    res_right_dir = fe.audit_factor_admission(
        "inverted_alpha",
        inverted,
        close,
        eligible=elig,
        direction=-1,
        min_icir=0.45,
    )
    assert res_right_dir.admitted is True
    assert res_right_dir.route == "MAIN_POOL"
    assert res_right_dir.effective_direction == -1


def test_entry_shift_blocks_untradable_day1_illusion() -> None:
    """A signal that only predicts t->t+1 (untradable at entry_shift=1) must be rejected."""
    rng = np.random.default_rng(606)
    n_dates, n_assets = 300, 40
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    assets = [f"E{i:03d}" for i in range(n_assets)]

    raw_ret = rng.normal(0.0, 0.015, (n_dates, n_assets))
    close = pd.DataFrame(100.0 * np.cumprod(1.0 + raw_ret, axis=0), index=dates, columns=assets)
    # Factor peeks strictly at next-day return r[t+1] (tradable ONLY at entry_shift=0, zero skill at shift=1)
    day1_only = pd.DataFrame(raw_ret, index=dates, columns=assets).shift(-1).fillna(0.0)
    elig = pd.DataFrame(True, index=dates, columns=assets)

    res_shift1 = fe.audit_factor_admission(
        "day1_illusion",
        day1_only,
        close,
        eligible=elig,
        entry_shift=1,
        direction=1,
        min_icir=0.45,
    )
    assert res_shift1.admitted is False
    assert res_shift1.route == "REJECT"
    assert res_shift1.gates[1].passed is False


def test_gate6_survives_single_stock_suspension_nan() -> None:
    """A mid-holding-period stock suspension (NaN close) must not kill the entire quintile portfolio."""
    _, _, close, good_factor, _, elig = _make_persistent_panel(seed=202)
    close_susp = close.copy()
    elig_susp = elig.copy()
    # Suspend 3 stocks for 5 days right in the middle of a holding period
    close_susp.iloc[65:70, 0:3] = np.nan
    elig_susp.iloc[65:70, 0:3] = False

    res = fe.audit_factor_admission(
        "persistent_with_suspension",
        good_factor,
        close_susp,
        eligible=elig_susp,
        direction=1,
        min_icir=0.45,
    )
    assert res.route == "MAIN_POOL"
    assert res.admitted is True
    assert all(np.isfinite(x) for x in res.group_cagrs)


def test_delayed_onset_slow_factor_half_life() -> None:
    """Noisy lag=1 <= 0 with strong positive lag=5,10,20 must not collapse half-life to 0."""
    delayed = {1: -0.001, 5: 0.012, 10: 0.015, 20: 0.014}
    hl = _compute_robust_half_life(delayed, direction=1)
    assert hl == 20.0

    # Genuine fast decay from lag=1 still yields short half-life
    fast = {1: 0.030, 5: 0.004, 10: 0.001, 20: 0.000}
    hl_fast = _compute_robust_half_life(fast, direction=1)
    assert hl_fast < 5.0


def test_gate6_routes_hump_short_avoidance_factor_to_gate_only() -> None:
    """A hump-shaped factor (Q1 crashes, Q3 peaks, Q5 lags benchmark) must route to GATE_ONLY."""
    close, factor, elig = _make_hump_panel(seed=404)

    # Legacy 5-gate mode (require_long_only=False) would admit it to MAIN_POOL
    res_legacy = fe.audit_factor_admission(
        "hump_landmine",
        factor,
        close,
        eligible=elig,
        direction=1,
        require_long_only=False,
    )
    assert res_legacy.route == "MAIN_POOL"

    # Upgraded 6-gate mode catches Q5 negative active excess and routes to GATE_ONLY
    res_v6 = fe.audit_factor_admission(
        "hump_landmine",
        factor,
        close,
        eligible=elig,
        direction=1,
        require_long_only=True,
    )
    assert res_v6.gates[5].name == "gate6_long_only_tradability"
    assert res_v6.gates[5].passed is False
    assert res_v6.top_active_excess < 0.0
    assert res_v6.bottom_active_excess < -0.03
    assert res_v6.route == "GATE_ONLY"
    assert res_v6.admitted is True


def test_audit_factor_batch_greedy_dedup_gate_only_and_fdr() -> None:
    """Batch audit deduplicates MAIN_POOL & GATE_ONLY clones, supports per-factor directions & FDR."""
    _, _, close, good_factor, _, elig = _make_persistent_panel(seed=505)
    rng = np.random.default_rng(506)
    near_dup = good_factor + pd.DataFrame(
        rng.normal(0.0, 0.05, good_factor.shape),
        index=good_factor.index,
        columns=good_factor.columns,
    )
    # Regime-flipping factor: positive in H1, inverted in H2 -> must be rejected
    mid = len(good_factor) // 2
    unstable_flip = good_factor.copy()
    unstable_flip.iloc[mid:] = -unstable_flip.iloc[mid:]

    # Inverted good factor with explicit per-factor direction=-1 -> competes with alpha_primary
    batch = fe.audit_factor_batch(
        {
            "alpha_primary": good_factor,
            "alpha_clone": near_dup,
            "unstable_flip": unstable_flip,
        },
        close,
        eligible=elig,
        directions={"alpha_primary": 1, "alpha_clone": 1, "unstable_flip": 1},
        min_icir=0.45,
        max_library_corr=0.75,
        fdr_alpha=0.10,
    )

    assert len(batch.main_pool) == 1
    assert batch.main_pool[0] in ("alpha_primary", "alpha_clone")
    other = "alpha_clone" if batch.main_pool[0] == "alpha_primary" else "alpha_primary"
    assert other in batch.rejected
    assert batch.results[other].gates[3].passed is False
    assert "unstable_flip" in batch.rejected
    assert batch.results["unstable_flip"].gates[1].passed is False
    assert {"raw_p", "fdr_q", "non_overlapping_tstat"}.issubset(set(batch.summary.columns))

    # Duplicate GATE_ONLY candidates must also be deduplicated
    h_close, h_factor, h_elig = _make_hump_panel(seed=404)
    h_dup = h_factor + pd.DataFrame(
        rng.normal(0.0, 0.05, h_factor.shape),
        index=h_factor.index,
        columns=h_factor.columns,
    )
    gate_batch = fe.audit_factor_batch(
        {"hump_a": h_factor, "hump_b": h_dup},
        h_close,
        eligible=h_elig,
        direction=1,
        max_library_corr=0.75,
    )
    assert len(gate_batch.gate_only) == 1
    assert len(gate_batch.rejected) == 1

    # Empty batch returns clean empty structure
    empty_batch = fe.audit_factor_batch({}, close, eligible=elig)
    assert empty_batch.main_pool == ()
    assert empty_batch.summary.empty


def test_leading_warmup_nan_rows_trimmed_cleanly() -> None:
    """Natural leading rolling-warmup NaNs must not trigger false Gate 1/Gate 6 failure."""
    _, _, close, good_factor, _, elig = _make_persistent_panel(seed=707, n_dates=360, n_assets=40)
    warmed = good_factor.copy()
    # Simulate a 120-day rolling warmup (first 120 rows all NaN)
    warmed.iloc[:120, :] = np.nan

    res = fe.audit_factor_admission(
        "rolling_120d_alpha",
        warmed,
        close,
        eligible=elig,
        direction=1,
        min_coverage=0.90,
        min_icir=0.45,
    )
    assert res.gates[0].passed is True
    assert res.gates[0].metric_value >= 0.99
    assert res.route == "MAIN_POOL"
    assert res.admitted is True

    # Genuine mid-sample missingness (50% missing after warmup) must still fail Gate 1
    sparse = warmed.copy()
    sparse.iloc[120:, :20] = np.nan
    res_sparse = fe.audit_factor_admission(
        "sparse_after_warmup",
        sparse,
        close,
        eligible=elig,
        direction=1,
        min_coverage=0.70,
    )
    assert res_sparse.gates[0].passed is False
    assert res_sparse.route == "REJECT"


def test_cross_module_adversarial_edge_cases() -> None:
    """Verify non-positive close sanitization, ineligible-inf masking, collinear WLS, and screening dedup guard."""
    import pytest

    from factor_evaluation import screening

    _, _, close, good_factor, _, elig = _make_persistent_panel(seed=808, n_dates=300, n_assets=35)

    # 1. Non-positive close bad tick (0.0) must not crash with inf
    close_bad = close.copy()
    close_bad.iloc[40, 0] = 0.0
    res_bad = fe.audit_factor_admission("bad_tick", good_factor, close_bad, eligible=elig, direction=1)
    assert res_bad.route == "MAIN_POOL"

    # 2. inf on ineligible cell is masked cleanly, while inf on eligible cell raises ValueError
    fac_inelig_inf = good_factor.copy()
    elig_mask = elig.copy()
    elig_mask.iloc[20, 0] = False
    fac_inelig_inf.iloc[20, 0] = np.inf
    res_inelig = fe.audit_factor_admission("inelig_inf", fac_inelig_inf, close, eligible=elig_mask, direction=1)
    assert res_inelig.route == "MAIN_POOL"

    fac_elig_inf = good_factor.copy()
    fac_elig_inf.iloc[20, 0] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        fe.audit_factor_admission("elig_inf", fac_elig_inf, close, eligible=elig, direction=1)

    # 3. Empty horizons raises clear ValueError
    with pytest.raises(ValueError, match="horizons"):
        fe.audit_factor_admission("empty_h", good_factor, close, eligible=elig, horizons=())

    # 4. pure_factor_returns with collinear styles and ridge=0.0 flags unidentifiable slope (NaN, no LinAlgError)
    ret = close.pct_change(fill_method=None).iloc[1:]
    f_sub = good_factor.iloc[1:]
    pfr = fe.pure_factor_returns(f_sub, ret, {"s1": f_sub, "s2": f_sub * 2.0}, ridge=0.0)
    assert pfr.n_dates == 0
    assert pfr.pure_returns.isna().all()

    # 5. apply_screening_gates rejects duplicate factor names
    ic_s = pd.Series(np.random.default_rng(1).normal(0.02, 0.03, len(close)), index=close.index)
    r1 = screening.evaluate_factor_robustness(ic_s, factor_name="dup_fac")
    r2 = screening.evaluate_factor_robustness(ic_s * 0.5, factor_name="dup_fac")
    with pytest.raises(ValueError, match="Duplicate"):
        screening.apply_screening_gates([r1, r2])


def test_framework_level_hygiene_invariants() -> None:
    """Verify NaN-safe sorting, unsorted/inf time-series hygiene, fail-fast validation, and top-level exports."""
    import pytest

    _, _, close, good_factor, _, elig = _make_persistent_panel(seed=909, n_dates=260, n_assets=30)
    dates = close.index

    # 1. evaluate_factor_lifecycle sorts unsorted dates and strips +/-inf without RuntimeWarning
    ic_unsorted = pd.Series([0.05, np.inf, 0.04, -0.02, -0.03, 0.05], index=dates[[5, 4, 3, 2, 1, 0]])
    lc = fe.evaluate_factor_lifecycle(ic_unsorted)
    assert lc.state_history.index.is_monotonic_increasing
    assert len(lc.state_history) == 5

    # 2. screening.evaluate_factor_robustness exported at top-level and strips +/-inf
    ic_inf = pd.Series([0.02, 0.03, np.inf, 0.01] * 15, index=dates[:60])
    rec = fe.evaluate_factor_robustness(ic_inf, factor_name="inf_cleaned")
    assert np.isfinite(rec.full_mean_ic)
    assert rec.n_obs == 45

    # 3. cluster_deduplicate NaN score never beats a valid finite score
    dedup = fe.cluster_deduplicate(
        {"nan_fac": good_factor, "strong_fac": good_factor * 1.01},
        scores={"nan_fac": float("nan"), "strong_fac": 2.5},
        eligible=elig,
    )
    assert dedup.kept_factors == ("strong_fac",)

    # 4. Fail-fast parameter validation across admission, attribution, and governance
    with pytest.raises(ValueError, match="max_library_corr"):
        fe.audit_factor_admission("x", good_factor, close, eligible=elig, max_library_corr=0.0)
    with pytest.raises(ValueError, match="rebalance_every"):
        fe.audit_factor_admission("x", good_factor, close, eligible=elig, rebalance_every=0)
    with pytest.raises(ValueError, match="fdr_alpha"):
        fe.audit_factor_batch({"x": good_factor}, close, eligible=elig, fdr_alpha=0.0)
    with pytest.raises(ValueError, match="ridge"):
        fe.pure_factor_returns(good_factor.iloc[1:], close.pct_change(fill_method=None).iloc[1:], ridge=-1.0)
    with pytest.raises(ValueError, match="periods_per_year"):
        fe.deflated_sharpe_ratio(close.pct_change(fill_method=None).iloc[1:, 0], num_trials=10, periods_per_year=0)


def test_round3_framework_invariants() -> None:
    """Verify canonical axis validation, vectorized rank-IC/exit alignment, and finite weight/plateau guards."""
    import math

    import pytest

    _, _, close, good_factor, _, elig = _make_persistent_panel(seed=919, n_dates=260, n_assets=30)

    # 1. Duplicate dates rejected cleanly by canonical validate_wide_frame_axes
    dup_factor = pd.concat([good_factor, good_factor.iloc[:1]])
    with pytest.raises(ValueError, match="duplicate"):
        fe.audit_factor_admission("dup_single", dup_factor, close, eligible=elig)
    with pytest.raises(ValueError, match="duplicate"):
        fe.audit_factor_batch({"dup_batch": dup_factor}, close, eligible=elig)
    with pytest.raises(ValueError, match="duplicate"):
        fe.factor_correlation_matrix({"a": good_factor, "b": dup_factor})

    # 2. Scale, sign-flip, and column-permutation invariance under vectorized _daily_rank_ic
    base = fe.audit_factor_admission("base", good_factor, close, eligible=elig, direction=1)
    scaled = fe.audit_factor_admission("scaled", good_factor * 1234.5 + 99.0, close, eligible=elig, direction=1)
    flipped = fe.audit_factor_admission("flipped", -good_factor, close, eligible=elig, direction=-1)
    perm_cols = list(reversed(close.columns))
    permed = fe.audit_factor_admission(
        "permed", good_factor[perm_cols], close[perm_cols], eligible=elig[perm_cols], direction=1
    )
    assert base.route == scaled.route == flipped.route == permed.route == "MAIN_POOL"
    assert math.isclose(base.non_overlapping_icir, scaled.non_overlapping_icir, rel_tol=1e-9)
    assert math.isclose(base.non_overlapping_icir, -flipped.non_overlapping_icir, rel_tol=1e-9)
    assert math.isclose(base.non_overlapping_icir, permed.non_overlapping_icir, rel_tol=1e-9)
    assert math.isclose(base.top_group_cagr, scaled.top_group_cagr, rel_tol=1e-9)
    assert math.isclose(base.top_group_cagr, flipped.top_group_cagr, rel_tol=1e-9)
    assert math.isclose(base.top_group_cagr, permed.top_group_cagr, rel_tol=1e-9)

    # 3. cluster_capped_weights rejects NaN, inf, and negative weights instead of redistributing them
    for bad_w in ({"a": float("nan"), "b": 0.5}, {"a": float("inf"), "b": 0.5}, {"a": -0.1, "b": 0.5}):
        with pytest.raises(ValueError, match="finite and non-negative"):
            fe.cluster_capped_weights(bad_w, {"a": "c1", "b": "c2"}, max_cluster_weight=0.6)

    # 4. parameter_plateau_check rejects NaN / inf variant metrics and negative max_sharpe_cv
    with pytest.raises(ValueError, match="finite"):
        fe.parameter_plateau_check([0.5, float("nan"), 0.7], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="finite"):
        fe.parameter_plateau_check([0.5, 0.6, 0.7], [0.1, float("inf"), 0.3])
    with pytest.raises(ValueError, match="max_sharpe_cv"):
        fe.parameter_plateau_check([0.5, 0.6], [0.1, 0.2], max_sharpe_cv=-0.1)


def test_round5_unified_framework_contract() -> None:
    """Verify unified _validate contract: NaN/bool parameter rejection, z_window<20, unsorted causality, inf-safe screening."""
    import pytest

    _, _, close, good_factor, _, elig = _make_persistent_panel(seed=929, n_dates=260, n_assets=30)
    ret = close.pct_change(fill_method=None).iloc[1:]
    f_sub = good_factor.iloc[1:]
    e_sub = elig.iloc[1:]

    # 1. IEEE-754 NaN & bool-as-int parameter bypasses are uniformly rejected across all modules
    with pytest.raises(ValueError, match="finite"):
        fe.audit_factor_admission("nan_icir", good_factor, close, eligible=elig, min_icir=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        fe.audit_factor_admission("nan_cost", good_factor, close, eligible=elig, buy_cost_bps=float("nan"))
    with pytest.raises(TypeError, match="integer"):
        fe.audit_factor_admission("bool_shift", good_factor, close, eligible=elig, entry_shift=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        fe.cluster_capped_weights({"a": 0.5, "b": 0.5}, {"a": "c1", "b": "c2"}, max_cluster_weight=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        fe.shrunk_ir_weights(
            pd.DataFrame({"a": [0.02] * 20, "b": [0.01] * 20}, index=close.index[:20]),
            min_weight=float("nan"),
            max_weight=0.6,
        )
    with pytest.raises(ValueError, match="finite"):
        fe.deflated_sharpe_ratio(ret.iloc[:, 0], num_trials=10, trial_sharpe_std=float("nan"))
    with pytest.raises(ValueError, match="> 0.0"):
        fe.deflated_sharpe_ratio(ret.iloc[:, 0], num_trials=10, trial_sharpe_std=0.0)
    with pytest.raises(ValueError, match="finite"):
        fe.factor_crowding_metrics(f_sub, returns=ret, eligible=e_sub, crowding_threshold=float("nan"))

    # 2. factor_crowding_metrics works cleanly for 2 <= z_window < 20 (no min_periods > window crash)
    crowd_short = fe.factor_crowding_metrics(f_sub.iloc[:40], returns=ret.iloc[:40], eligible=e_sub.iloc[:40], z_window=10)
    assert len(crowd_short.crowding_score) == 40

    # 3. shrunk_ir_weights sorts unsorted ic_frame chronologically (zero future leak)
    ic_sorted = pd.DataFrame(
        {"a": np.linspace(0.01, 0.08, 30), "b": np.linspace(0.05, -0.02, 30)},
        index=close.index[:30],
    )
    ic_rev = ic_sorted.iloc[::-1]
    w_sorted = fe.shrunk_ir_weights(ic_sorted, max_weight=0.7, min_weight=0.1)
    w_rev = fe.shrunk_ir_weights(ic_rev, max_weight=0.7, min_weight=0.1)
    pd.testing.assert_frame_equal(w_sorted, w_rev)

    # 4. pure_factor_returns rejects duplicate dates cleanly
    f_dup = pd.concat([f_sub, f_sub.iloc[:1]])
    with pytest.raises(ValueError, match="duplicate"):
        fe.pure_factor_returns(f_dup, ret, eligible=e_sub)

    # 5. screening.cluster_and_deduplicate strips +/-inf before corr so duplicates still cluster
    ic_base = pd.Series(np.random.default_rng(77).normal(0.03, 0.02, len(close)), index=close.index)
    ic_copy = ic_base.copy()
    ic_copy.iloc[10] = np.inf
    r1 = fe.evaluate_factor_robustness(ic_base, factor_name="f_orig")
    r2 = fe.evaluate_factor_robustness(ic_copy, factor_name="f_inf_dup")
    screened = fe.apply_screening_gates([r1, r2])
    clustered = fe.cluster_and_deduplicate(
        pd.DataFrame({"f_orig": ic_base, "f_inf_dup": ic_copy}),
        screened,
        corr_threshold=0.70,
        min_periods=50,
    )
    assert int(clustered["cluster_id"].nunique()) == 1


def test_round6_staggered_and_disjoint_library_gate4() -> None:
    """Verify Gate 4 pairwise correlation handles disjoint & staggered library histories without crash or truncation."""
    _, _, close, good_factor, _, elig = _make_persistent_panel(seed=939, n_dates=260, n_assets=30)

    # 1. Disjoint library dates (2015) do not crash Gate 4
    old_dates = pd.bdate_range("2015-01-01", periods=60)
    lib_old = pd.DataFrame(
        np.random.default_rng(1).standard_normal((60, close.shape[1])),
        index=old_dates,
        columns=close.columns,
    )
    res_disjoint = fe.audit_factor_admission(
        "cand_disjoint", good_factor, close, eligible=elig, existing_library={"old": lib_old}, direction=1
    )
    assert res_disjoint.route == "MAIN_POOL"
    assert res_disjoint.max_library_corr == 0.0

    # 2. Staggered library where lib1 (first half) and lib2 (second half) are mutually disjoint
    #    still catches high correlation with lib2 without crashing or truncating!
    mid = len(close) // 2
    lib1 = pd.DataFrame(
        np.random.default_rng(2).standard_normal((mid, close.shape[1])),
        index=close.index[:mid],
        columns=close.columns,
    )
    lib2 = good_factor.iloc[mid:].copy()
    res_staggered = fe.audit_factor_admission(
        "cand_staggered",
        good_factor,
        close,
        eligible=elig,
        existing_library={"lib1": lib1, "lib2": lib2},
        direction=1,
    )
    assert res_staggered.route == "REJECT"
    assert res_staggered.max_library_corr > 0.99


def test_round7_tz_svd_and_batch_isolation() -> None:
    """Verify strict tz-naive screening contract, ridge=0 SVD stability, and zero-overlap batch isolation."""
    import pytest

    _, _, close, good_factor, _, elig = _make_persistent_panel(seed=949, n_dates=260, n_assets=30)

    # 1. evaluate_factor_robustness strictly rejects timezone-aware DatetimeIndex per unified contract
    tz_dates = pd.bdate_range("2020-01-01", periods=60, tz="Asia/Shanghai")
    ic_tz = pd.Series(np.random.default_rng(7).normal(0.02, 0.03, 60), index=tz_dates)
    with pytest.raises(ValueError, match="timezone"):
        fe.evaluate_factor_robustness(ic_tz, factor_name="tz_fac")

    # 2. audit_factor_batch isolates zero-overlap candidates as REJECT without crashing valid candidates
    old_dates = pd.bdate_range("2010-01-01", periods=40)
    disjoint_cand = pd.DataFrame(
        np.random.default_rng(8).standard_normal((40, close.shape[1])),
        index=old_dates,
        columns=close.columns,
    )
    batch = fe.audit_factor_batch(
        {"good": good_factor, "disjoint": disjoint_cand},
        close,
        eligible=elig,
        directions={"good": 1, "disjoint": 1},
    )
    assert batch.results["good"].route == "MAIN_POOL"
    assert batch.results["disjoint"].route == "REJECT"
    assert batch.results["disjoint"].gates[0].name == "gate1_coverage"
    assert not batch.results["disjoint"].gates[0].passed


def test_round8_final_contract_closure() -> None:
    """Verify final contract closure: inf close with require_long_only=False, bool batch dir, placebo dupes, screening NaN/dupes."""
    from dataclasses import asdict

    import pytest

    _, _, close, good_factor, _, elig = _make_persistent_panel(seed=959, n_dates=260, n_assets=30)
    ret = close.pct_change(fill_method=None).iloc[1:]

    # 1. close containing +inf rejected upfront even when require_long_only=False
    c_inf = close.copy()
    c_inf.iloc[10, 0] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        fe.audit_factor_admission("c_inf", good_factor, c_inf, eligible=elig, require_long_only=False)
    with pytest.raises(ValueError, match="infinite"):
        fe.audit_factor_batch({"c_inf": good_factor}, c_inf, eligible=elig, require_long_only=False)

    # 2. audit_factor_batch rejects bool in directions dict
    with pytest.raises(ValueError, match="directions"):
        fe.audit_factor_batch({"a": good_factor}, close, eligible=elig, directions={"a": True})  # type: ignore[dict-item]

    # 3. placebo_test rejects duplicate observed_returns index
    obs = ret.iloc[:, 0]
    obs_dup = pd.concat([obs, obs.iloc[:1]])
    with pytest.raises(ValueError, match="duplicate"):
        fe.placebo_test(obs_dup, ret, elig.iloc[1:], ret.index[::20], n_trials=20)

    # 4. screening: NaN n_obs degrades cleanly to SHORT_HISTORY; cluster_and_deduplicate rejects duplicate factors
    ic_df = pd.DataFrame(
        {"f1": np.random.default_rng(1).normal(0.02, 0.02, 100), "f2": np.random.default_rng(2).normal(0.02, 0.02, 100)},
        index=close.index[:100],
    )
    r1 = fe.evaluate_factor_robustness(ic_df["f1"], factor_name="f1")
    df_nan = pd.DataFrame([asdict(r1)])
    df_nan["n_obs"] = np.nan
    gated = fe.apply_screening_gates(df_nan)
    assert gated.loc[0, "status"] == "REJECT"
    assert "SHORT_HISTORY" in str(gated.loc[0, "reject_reasons"])

    scr_dup = pd.concat([gated, gated], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        fe.cluster_and_deduplicate(ic_df, scr_dup, min_periods=20)
