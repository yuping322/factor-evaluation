"""Tests for opt-in profile='high_attack_sparse' in factor_evaluation.admission."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_evaluation.admission import (
    audit_factor_admission,
    audit_factor_batch,
    export_admitted_factors_manifest,
    validate_factor_manifest,
)


def _make_sparse_gated_panel(n_days: int = 260, n_assets: int = 200, seed: int = 42):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    assets = [f"S{i:03d}" for i in range(n_assets)]
    eligible = pd.DataFrame(True, index=dates, columns=assets)

    # Style control (log market cap proxy) strongly correlated with the sparse gated factor
    style_vals = rng.normal(0.0, 1.0, size=(n_days, n_assets))
    style_df = pd.DataFrame(style_vals, index=dates, columns=assets)

    # Sparse gated signal: only ~18% of assets active each day (fails standard 70% coverage!)
    # Strong right-tail alpha embedded in the active gated subset
    base_ret = rng.normal(0.0002, 0.012, size=(n_days, n_assets))
    signal = np.full((n_days, n_assets), np.nan, dtype=float)
    for t in range(n_days - 25):
        # Gate: top ~18% of style_vals (intentional style tilt)
        active = style_vals[t] > 0.90
        if active.sum() >= 10:
            raw = style_vals[t, active] + rng.normal(0.0, 0.2, size=int(active.sum()))
            signal[t, active] = raw
            # Embed clean monotonic future return over next 20 days for gated names
            r_order = pd.Series(raw).rank(pct=True).to_numpy()
            alpha_boost = (r_order - 0.5) * 0.0045
            base_ret[t + 2 : t + 22, active] += alpha_boost[None, :]

    close = pd.DataFrame(10.0 * np.exp(np.cumsum(base_ret, axis=0)), index=dates, columns=assets)
    factor = pd.DataFrame(signal, index=dates, columns=assets)
    return factor, close, eligible, style_df


def test_sparse_gated_factor_rejected_standard_admitted_high_attack_sparse() -> None:
    factor, close, eligible, style_df = _make_sparse_gated_panel()

    std_res = audit_factor_admission(
        "ha_sparse_alpha",
        factor,
        close,
        eligible=eligible,
        primary_horizon=20,
        rebalance_every=20,
        direction=1,
        style_controls={"size": style_df},
        stress_cost_multiplier=2.0,
        profile="standard",
    )
    assert not std_res.admitted
    assert std_res.route == "REJECT"
    assert std_res.profile == "standard"
    g1_std = next(g for g in std_res.gates if g.name == "gate1_coverage")
    assert not g1_std.passed

    ha_res = audit_factor_admission(
        "ha_sparse_alpha",
        factor,
        close,
        eligible=eligible,
        primary_horizon=20,
        rebalance_every=20,
        direction=1,
        style_controls={"size": style_df},
        profile="high_attack_sparse",
    )
    assert ha_res.admitted
    assert ha_res.route == "MAIN_POOL"
    assert ha_res.profile == "high_attack_sparse"
    g6 = next(g for g in ha_res.gates if g.name == "gate6_long_only_tradability")
    assert g6.passed
    assert "2.0x_stress_active" in g6.detail
    g7 = next(g for g in ha_res.gates if g.name == "gate7_style_neutralization")
    assert g7.passed and "[waived: high_attack_sparse]" in g7.detail


def test_high_attack_sparse_still_rejects_bad_gate6_factor() -> None:
    factor, close, eligible, style_df = _make_sparse_gated_panel(seed=99)
    # Invert direction so Gate 6 long-only tradability & monotonicity fail
    res = audit_factor_admission(
        "ha_sparse_inverted",
        factor,
        close,
        eligible=eligible,
        primary_horizon=20,
        rebalance_every=20,
        direction=-1,
        style_controls={"size": style_df},
        profile="high_attack_sparse",
    )
    assert not res.admitted
    assert res.route == "REJECT"
    g6 = next(g for g in res.gates if g.name == "gate6_long_only_tradability")
    assert not g6.passed


def test_high_attack_sparse_batch_and_manifest_export() -> None:
    factor, close, eligible, style_df = _make_sparse_gated_panel(seed=7)
    batch = audit_factor_batch(
        {"ha_sparse_champ": factor},
        close,
        eligible=eligible,
        directions={"ha_sparse_champ": 1},
        primary_horizon=20,
        rebalance_every=20,
        style_controls={"size": style_df},
        fdr_alpha=0.05,
        profile="high_attack_sparse",
    )
    assert "ha_sparse_champ" in batch.main_pool
    manifest = export_admitted_factors_manifest(batch, include_metrics=True)
    assert validate_factor_manifest(manifest) == []
    entry = manifest["factors"]["ha_sparse_champ"]
    assert entry["route"] == "MAIN_POOL"
    assert entry["profile"] == "high_attack_sparse"
    assert entry["gate6_pass"] is True


def test_invalid_profile_raises() -> None:
    factor, close, eligible, _ = _make_sparse_gated_panel(n_days=80, n_assets=20)
    with pytest.raises(ValueError, match="profile"):
        audit_factor_admission("x", factor, close, eligible=eligible, profile="unknown")  # type: ignore[arg-type]


def test_high_attack_sparse_relaxes_default_min_monotonicity_for_right_tail_spike() -> None:
    """Sparse right-tail event factors (strong Q5, non-monotonic Q1-Q4) pass default min_mono=0.0."""
    rng = np.random.default_rng(123)
    n_days, n_assets = 260, 200
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    assets = [f"S{i:03d}" for i in range(n_assets)]
    eligible = pd.DataFrame(True, index=dates, columns=assets)

    base_ret = rng.normal(0.0002, 0.010, size=(n_days, n_assets))
    signal = np.full((n_days, n_assets), np.nan, dtype=float)
    for t in range(n_days - 25):
        active_idx = rng.choice(n_assets, size=40, replace=False)
        raw = rng.normal(0.0, 1.0, size=40)
        signal[t, active_idx] = raw
        # Non-monotonic Q1-Q4 with strong Q5 right-tail spike:
        # Q2 > Q3 > Q4 slightly inverted, Q5 strongly positive, Q1 negative -> 0 < mono < 0.50
        ranks = pd.Series(raw).rank(pct=True).to_numpy()
        boost = np.zeros(40, dtype=float)
        boost[ranks > 0.80] = 0.0055   # Q5 strong right-tail burst
        boost[(ranks > 0.20) & (ranks <= 0.40)] = 0.0018  # Q2 > Q3/Q4 to break full monotonicity
        boost[(ranks > 0.40) & (ranks <= 0.60)] = 0.0006  # Q3
        boost[(ranks > 0.60) & (ranks <= 0.80)] = -0.0004  # Q4
        boost[ranks <= 0.20] = -0.0010  # Q1
        base_ret[t + 2 : t + 22, active_idx] += boost[None, :]

    close = pd.DataFrame(10.0 * np.exp(np.cumsum(base_ret, axis=0)), index=dates, columns=assets)
    factor = pd.DataFrame(signal, index=dates, columns=assets)

    res_default = audit_factor_admission(
        "ha_right_tail_spike",
        factor,
        close,
        eligible=eligible,
        primary_horizon=20,
        rebalance_every=20,
        direction=1,
        profile="high_attack_sparse",
    )
    g6_default = next(g for g in res_default.gates if g.name == "gate6_long_only_tradability")
    assert "min_mono=0.00" in g6_default.detail
    assert res_default.admitted
    assert res_default.route == "MAIN_POOL"

    # Explicit caller override of min_monotonicity is still honored
    res_strict_override = audit_factor_admission(
        "ha_right_tail_spike",
        factor,
        close,
        eligible=eligible,
        primary_horizon=20,
        rebalance_every=20,
        direction=1,
        min_monotonicity=0.95,
        profile="high_attack_sparse",
    )
    g6_override = next(
        g for g in res_strict_override.gates if g.name == "gate6_long_only_tradability"
    )
    assert "min_mono=0.95" in g6_override.detail
    assert not res_strict_override.admitted
