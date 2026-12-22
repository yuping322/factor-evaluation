"""Unit tests for the C1-C6 Conditional Regime Admission Protocol and manifest export."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_evaluation import (
    BatchAdmissionResult,
    ConditionalRegimeConfig,
    FactorAdmissionResult,
    evaluate_conditional_regime,
    export_admitted_factors_manifest,
)


def _make_regime_series(n_days: int = 1200) -> pd.Series:
    """Create 5 distinct RISK_ON episodes (~300 active days) interleaved with NEUTRAL/RISK_OFF."""
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    labels = np.array(["NEUTRAL"] * n_days, dtype=object)
    # 5 distinct RISK_ON episodes of 60 days each
    for start in (40, 240, 480, 720, 960):
        labels[start : start + 60] = "RISK_ON"
    # 4 RISK_OFF episodes
    for start in (130, 360, 600, 840):
        labels[start : start + 60] = "RISK_OFF"
    return pd.Series(labels, index=dates)


def test_conditional_regime_admits_strong_specialist() -> None:
    rng = np.random.default_rng(42)
    regimes = _make_regime_series(1200)
    ic = pd.Series(rng.normal(0.002, 0.045, size=len(regimes)), index=regimes.index)
    ic.loc[regimes == "RISK_ON"] = rng.normal(0.032, 0.045, size=int((regimes == "RISK_ON").sum()))

    res = evaluate_conditional_regime(
        "cond_ro_strong",
        ic,
        regimes,
        target_regimes=["RISK_ON"],
        config=ConditionalRegimeConfig(permutation_trials=2000, random_seed=123),
    )
    assert res.admitted is True
    assert res.route == "CONDITIONAL_REGIME"
    assert res.regime_affinity == 1
    assert res.target_regimes == ("RISK_ON",)
    assert res.target_icir_oos >= 0.65
    assert res.interaction_tstat >= 2.50
    assert res.active_days == 300
    assert res.distinct_episodes == 5
    assert res.loeo_min_icir >= 0.40
    assert res.off_regime_mean_ic >= -0.015
    assert res.off_regime_floor_ic >= -0.040
    assert res.permutation_pvalue < 0.01
    assert all(g.passed for g in res.gates)


def test_conditional_regime_rejects_off_regime_blowup() -> None:
    rng = np.random.default_rng(7)
    regimes = _make_regime_series(1200)
    ic = pd.Series(rng.normal(0.0, 0.04, size=len(regimes)), index=regimes.index)
    ic.loc[regimes == "RISK_ON"] = rng.normal(0.035, 0.04, size=int((regimes == "RISK_ON").sum()))
    # Severe blow-up in RISK_OFF violates C4 off_regime_floor_ic >= -0.04
    ic.loc[regimes == "RISK_OFF"] = rng.normal(-0.07, 0.03, size=int((regimes == "RISK_OFF").sum()))

    res = evaluate_conditional_regime(
        "cond_ro_blowup",
        ic,
        regimes,
        target_regimes=["RISK_ON"],
        config=ConditionalRegimeConfig(permutation_trials=500, random_seed=123),
    )
    assert res.admitted is False
    assert res.route == "REJECT"
    gate_map = {g.name: g.passed for g in res.gates}
    assert gate_map["C4_off_regime_safety"] is False


def test_conditional_regime_rejects_single_episode_luck() -> None:
    rng = np.random.default_rng(99)
    dates = pd.bdate_range("2020-01-02", periods=800)
    labels = np.array(["NEUTRAL"] * 800, dtype=object)
    # Only 2 episodes (< min_distinct_episodes=4)
    labels[50:200] = "RISK_OFF"
    labels[400:550] = "RISK_OFF"
    regimes = pd.Series(labels, index=dates)
    ic = pd.Series(rng.normal(0.0, 0.04, size=800), index=dates)
    ic.loc[regimes == "RISK_OFF"] = rng.normal(0.03, 0.04, size=300)

    res = evaluate_conditional_regime(
        "cond_rf_two_episodes",
        ic,
        regimes,
        target_regimes=["RISK_OFF"],
        config=ConditionalRegimeConfig(permutation_trials=500),
    )
    assert res.admitted is False
    assert res.regime_affinity == -1
    gate_map = {g.name: g.passed for g in res.gates}
    assert gate_map["C3_episodes_and_loeo"] is False


def test_conditional_regime_rejects_pure_noise() -> None:
    rng = np.random.default_rng(2026)
    regimes = _make_regime_series(1200)
    ic = pd.Series(rng.normal(0.0, 0.05, size=len(regimes)), index=regimes.index)

    res = evaluate_conditional_regime(
        "cond_noise",
        ic,
        regimes,
        target_regimes=["RISK_ON"],
        config=ConditionalRegimeConfig(permutation_trials=500, random_seed=77),
    )
    assert res.admitted is False
    assert res.route == "REJECT"
    assert res.permutation_pvalue >= 0.01


def test_manifest_export_conditional_regime_backward_compatible() -> None:
    main_res = FactorAdmissionResult(
        factor_name="alpha_main",
        admitted=True,
        route="MAIN_POOL",
        gates=(),
        non_overlapping_icir=1.1,
        first_half_ic=0.04,
        second_half_ic=0.035,
        half_life_days=15.0,
        max_library_corr=0.2,
        lifecycle_state="ACTIVE",
    )
    cond_res = FactorAdmissionResult(
        factor_name="cond_ro_up_vol_skew_20d",
        admitted=True,
        route="CONDITIONAL_REGIME",
        gates=(),
        non_overlapping_icir=0.42,
        first_half_ic=0.02,
        second_half_ic=0.025,
        half_life_days=10.0,
        max_library_corr=0.18,
        lifecycle_state="ACTIVE",
        target_regimes=("RISK_ON",),
        regime_affinity=1,
        conditional_icir_by_regime={"RISK_ON": 0.92, "NEUTRAL": 0.15, "RISK_OFF": -0.05},
        off_regime_floor_ic=-0.004,
        conditional_audit_meta={"active_days": 300, "distinct_episodes": 5, "permutation_pvalue": 0.001},
    )
    batch = BatchAdmissionResult(
        results={"alpha_main": main_res, "cond_ro_up_vol_skew_20d": cond_res},
        summary=pd.DataFrame(),
        main_pool=("alpha_main",),
        gate_only=(),
        entry_overlay=(),
        rejected=(),
    )
    manifest = export_admitted_factors_manifest(batch, generated_at="2026-12-21T00:00:00Z")
    assert manifest["schema_version"] == "factor_manifest/1.0"
    # Existing MAIN_POOL entry has exact 4 keys (backward-compatible)
    assert set(manifest["factors"]["alpha_main"].keys()) == {
        "route",
        "direction",
        "best_horizon",
        "gate6_pass",
    }
    # CONDITIONAL_REGIME entry carries optional conditional metadata
    c_entry = manifest["factors"]["cond_ro_up_vol_skew_20d"]
    assert c_entry["route"] == "CONDITIONAL_REGIME"
    assert c_entry["target_regimes"] == ["RISK_ON"]
    assert c_entry["regime_affinity"] == 1
    assert c_entry["conditional_icir_by_regime"]["RISK_ON"] == pytest.approx(0.92)
    assert c_entry["off_regime_floor_ic"] == pytest.approx(-0.004)
    assert c_entry["conditional_audit_meta"]["distinct_episodes"] == 5
