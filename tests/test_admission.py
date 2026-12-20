"""Unit tests for 5-gate factor admission funnel and lifecycle state machine."""

from __future__ import annotations

import numpy as np
import pandas as pd

import factor_evaluation as fe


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
    rng = np.random.default_rng(202)
    dates = pd.bdate_range("2020-01-01", periods=320)
    assets = [f"A{i:03d}" for i in range(40)]

    # Build a persistent alpha factor (AR(1) with phi=0.95) that drives daily returns
    latent = np.zeros((len(dates), len(assets)))
    for t in range(1, len(dates)):
        latent[t] = 0.95 * latent[t - 1] + rng.standard_normal(len(assets))

    daily_ret = 0.0025 * latent + rng.normal(0.0, 0.015, (len(dates), len(assets)))
    close = pd.DataFrame(100.0 * np.cumprod(1.0 + daily_ret, axis=0), index=dates, columns=assets)
    # Factor observed at t predicts t+1..t+20 because latent is persistent
    good_factor = pd.DataFrame(latent, index=dates, columns=assets)
    noise_factor = pd.DataFrame(
        rng.standard_normal((len(dates), len(assets))), index=dates, columns=assets
    )
    elig = pd.DataFrame(True, index=dates, columns=assets)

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
    assert all(g.passed for g in res_good.gates)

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
