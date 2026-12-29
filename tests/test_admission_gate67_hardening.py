"""Tests for rebased Gate 6 (T+1 exec/tradable/tranches/2x stress) & Gate 7 (style/industry neutralization)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import factor_evaluation as fe


def _make_panel(n_days: int = 320, n_assets: int = 40, seed: int = 20261221):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    assets = [f"A{i:03d}" for i in range(n_assets)]
    # True alpha + style factor
    style_vals = rng.normal(0.0, 1.0, size=(n_days, n_assets))
    alpha_vals = rng.normal(0.0, 1.0, size=(n_days, n_assets))
    # Smooth alpha so half-life > 5d
    alpha_df = pd.DataFrame(alpha_vals, index=dates, columns=assets).rolling(15, min_periods=1).mean()
    style_df = pd.DataFrame(style_vals, index=dates, columns=assets).rolling(15, min_periods=1).mean()
    # Returns driven by lagged alpha (at t-2 so signal at t enters at t+1 open and earns t+1->t+2)
    noise = rng.normal(0.0, 0.012, size=(n_days, n_assets))
    ret = 0.0002 + 0.0045 * alpha_df.shift(2).fillna(0.0).to_numpy() + 0.003 * style_df.shift(2).fillna(0.0).to_numpy() + noise
    close = pd.DataFrame(100.0 * np.cumprod(1.0 + ret, axis=0), index=dates, columns=assets)
    open_px = close.shift(1).bfill() * (1.0 + rng.normal(0.0, 0.001, size=(n_days, n_assets)))
    eligible = pd.DataFrame(True, index=dates, columns=assets)
    tradable = pd.DataFrame(True, index=dates, columns=assets)
    ind_map = {a: f"IND_{i % 5}" for i, a in enumerate(assets)}
    industry = pd.DataFrame([ind_map] * n_days, index=dates, columns=assets)
    return dates, assets, close, open_px, eligible, tradable, alpha_df, style_df, industry


def test_staggered_portfolios_and_gate6_2x_stress_and_to_dict():
    _, _, close, open_px, eligible, tradable, alpha_df, style_df, industry = _make_panel()
    bench = close.pct_change().mean(axis=1).fillna(0.0)
    res = fe.audit_factor_admission(
        "clean_alpha",
        alpha_df,
        close,
        eligible=eligible,
        execution_price=open_px,
        tradable=tradable,
        benchmark_returns=bench,
        n_tranches=4,
        buy_cost_bps=15.0,
        sell_cost_bps=20.0,
        stress_cost_multiplier=2.0,
        min_stress_top_active_excess=0.0,
        style_controls={"size": style_df},
        industry=industry,
        min_neutralized_icir=0.30,
        min_ic_retention=0.50,
    )
    assert res.admitted is True
    assert res.route == "MAIN_POOL"
    assert np.isfinite(res.stress_top_active_excess)
    assert np.isfinite(res.neutralized_icir)
    assert np.isfinite(res.ic_retention_ratio)
    d = res.to_dict()
    assert json.loads(json.dumps(d))["factor_name"] == "clean_alpha"


def test_gate7_rejects_pure_style_repackaging():
    _, _, close, open_px, eligible, tradable, _, style_df, industry = _make_panel()
    res = fe.audit_factor_admission(
        "pure_style_clone",
        style_df,
        close,
        eligible=eligible,
        execution_price=open_px,
        tradable=tradable,
        n_tranches=2,
        style_controls={"size": style_df},
        industry=industry,
        min_neutralized_icir=0.30,
        min_ic_retention=0.50,
    )
    g7 = [g for g in res.gates if g.name == "gate7_style_neutralization"]
    assert len(g7) == 1
    assert g7[0].passed is False
    assert res.admitted is False


def test_batch_preserves_gate67_fields_and_manifest_interop():
    _, _, close, open_px, eligible, tradable, alpha_df, style_df, industry = _make_panel()
    batch = fe.audit_factor_batch(
        {"alpha": alpha_df, "style_clone": style_df},
        close,
        eligible=eligible,
        execution_price=open_px,
        tradable=tradable,
        n_tranches=4,
        stress_cost_multiplier=2.0,
        style_controls={"size": style_df},
        industry=industry,
        fdr_alpha=0.05,
    )
    assert "alpha" in batch.main_pool
    assert "style_clone" in batch.rejected
    for col in ("stress_top_active_excess", "neutralized_icir", "ic_retention_ratio"):
        assert col in batch.summary.columns
    # Interop with PR #3 export_admitted_factors_manifest
    manifest = fe.export_admitted_factors_manifest(batch, factor_compute_commit="abcde12")
    assert "alpha" in manifest["factors"]
    assert manifest["factors"]["alpha"]["gate6_pass"] is True
    assert json.loads(json.dumps(batch.to_dict()))["main_pool"] == ["alpha"]


def test_invalid_hardening_params_raise():
    _, _, close, _, eligible, _, alpha_df, _, _ = _make_panel(n_days=80, n_assets=15)
    with pytest.raises(ValueError, match="n_tranches"):
        fe.audit_factor_admission("x", alpha_df, close, eligible=eligible, n_tranches=0)
    with pytest.raises(ValueError, match="stress_cost_multiplier"):
        fe.audit_factor_admission("x", alpha_df, close, eligible=eligible, stress_cost_multiplier=1.0)
