"""Unit tests for 6-gate factor admission funnel, batch deduplication, and lifecycle state machine."""

from __future__ import annotations

import numpy as np
import pandas as pd

import factor_evaluation as fe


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


def test_factor_lifecycle_transitions() -> None:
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


def test_gate6_routes_hump_short_avoidance_factor_to_gate_only() -> None:
    """A hump-shaped factor (Q1 crashes, Q3 peaks, Q5 lags benchmark) must route to GATE_ONLY."""
    rng = np.random.default_rng(404)
    n_dates, n_assets = 340, 50
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    assets = [f"S{i:03d}" for i in range(n_assets)]

    # Persistent latent score
    latent = np.zeros((n_dates, n_assets))
    for t in range(1, n_dates):
        latent[t] = 0.96 * latent[t - 1] + rng.standard_normal(n_assets)

    # Construct non-linear return response: Q1 (bottom 20%) crashes strongly,
    # Q3 (middle) outperforms, Q5 (top 20%) lags benchmark -> positive linear Rank IC
    # because Q1 is so bad, yet Q5 long-only active excess is negative!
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


def test_audit_factor_batch_greedy_dedup() -> None:
    """Near-duplicate candidates in the same batch must be deduplicated greedily."""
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

    batch = fe.audit_factor_batch(
        {
            "alpha_primary": good_factor,
            "alpha_clone": near_dup,
            "unstable_flip": unstable_flip,
        },
        close,
        eligible=elig,
        min_icir=0.45,
        max_library_corr=0.75,
    )

    assert len(batch.main_pool) == 1
    assert batch.main_pool[0] in ("alpha_primary", "alpha_clone")
    other = "alpha_clone" if batch.main_pool[0] == "alpha_primary" else "alpha_primary"
    assert other in batch.rejected
    assert batch.results[other].gates[3].passed is False
    assert "unstable_flip" in batch.rejected
    assert batch.results["unstable_flip"].gates[1].passed is False
    assert set(batch.summary["factor_name"]) == {"alpha_primary", "alpha_clone", "unstable_flip"}

    # Empty batch returns clean empty structure
    empty_batch = fe.audit_factor_batch({}, close, eligible=elig)
    assert empty_batch.main_pool == ()
    assert empty_batch.summary.empty
