"""Tests for opt-in profile='high_attack_sparse' in factor_evaluation.admission."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factor_evaluation.admission import (
    _deserialize_admission_result,
    audit_factor_admission,
    audit_factor_batch,
    audit_factor_stream,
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
    manifest = export_admitted_factors_manifest(batch, factor_compute_commit="abcde12", include_metrics=True)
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


def test_high_attack_sparse_stream_parity_fdr_waiver_and_checkpoint_resume(
    tmp_path: Path,
) -> None:
    """audit_factor_stream must waive batch FDR for high_attack_sparse and preserve profile across checkpoint resume."""
    factor, close, eligible, style_df = _make_sparse_gated_panel(seed=7)
    ckpt = tmp_path / "ha_stream.jsonl"

    # Force BY-adjusted q > 0.05 via large total_trials to verify FDR waiver in stream mode
    stream_first = audit_factor_stream(
        ["ha_sparse_champ"],
        loader=lambda _: factor,
        close=close,
        eligible=eligible,
        directions={"ha_sparse_champ": 1},
        primary_horizon=20,
        rebalance_every=20,
        style_controls={"size": style_df},
        fdr_method="BY",
        fdr_alpha=0.05,
        total_trials=100_000,
        checkpoint_path=ckpt,
        profile="high_attack_sparse",
    )
    assert "ha_sparse_champ" in stream_first.main_pool
    assert stream_first.results["ha_sparse_champ"].profile == "high_attack_sparse"

    # Resume from checkpoint: profile must survive JSONL deserialization and manifest export
    stream_resumed = audit_factor_stream(
        ["ha_sparse_champ"],
        loader=lambda _: factor,
        close=close,
        eligible=eligible,
        directions={"ha_sparse_champ": 1},
        primary_horizon=20,
        rebalance_every=20,
        style_controls={"size": style_df},
        fdr_method="BY",
        fdr_alpha=0.05,
        total_trials=100_000,
        checkpoint_path=ckpt,
        profile="high_attack_sparse",
    )
    assert "ha_sparse_champ" in stream_resumed.main_pool
    assert stream_resumed.results["ha_sparse_champ"].profile == "high_attack_sparse"
    manifest = export_admitted_factors_manifest(stream_resumed, factor_compute_commit="abcde12", include_metrics=True)
    assert validate_factor_manifest(manifest) == []
    assert manifest["factors"]["ha_sparse_champ"]["profile"] == "high_attack_sparse"

    # Resuming a high_attack_sparse checkpoint under standard profile must fail closed
    with pytest.raises(ValueError, match="does not match requested profile"):
        audit_factor_stream(
            ["ha_sparse_champ"],
            loader=lambda _: factor,
            close=close,
            eligible=eligible,
            checkpoint_path=ckpt,
            profile="standard",
        )


def test_high_attack_sparse_stream_invalid_profile_fails_fast_even_with_isolation() -> None:
    """Invalid profile in audit_factor_stream must raise ValueError upfront, not be swallowed by isolate_candidate_errors."""
    factor, close, eligible, _ = _make_sparse_gated_panel(n_days=80, n_assets=20)
    with pytest.raises(ValueError, match="profile"):
        audit_factor_stream(
            ["x"],
            loader=lambda _: factor,
            close=close,
            eligible=eligible,
            isolate_candidate_errors=True,
            profile="unknown",  # type: ignore[arg-type]
        )


def test_high_attack_sparse_checkpoint_corrupt_profile_rejected(tmp_path: Path) -> None:
    """Corrupted profile field in JSONL checkpoint must fail closed during deserialization."""
    factor, close, eligible, style_df = _make_sparse_gated_panel(seed=7)
    res = audit_factor_admission(
        "ha_sparse_champ",
        factor,
        close,
        eligible=eligible,
        primary_horizon=20,
        rebalance_every=20,
        direction=1,
        style_controls={"size": style_df},
        profile="high_attack_sparse",
    )
    payload = res.to_dict()
    assert _deserialize_admission_result(payload).profile == "high_attack_sparse"

    bad_payload = dict(payload)
    bad_payload["profile"] = "bogus_profile"
    with pytest.raises(ValueError, match="Invalid checkpoint profile"):
        _deserialize_admission_result(bad_payload)

    ckpt = tmp_path / "corrupt.jsonl"
    ckpt.write_text(json.dumps(bad_payload) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid checkpoint profile"):
        audit_factor_stream(
            ["ha_sparse_champ"],
            loader=lambda _: factor,
            close=close,
            eligible=eligible,
            checkpoint_path=ckpt,
            profile="high_attack_sparse",
        )


def test_high_attack_sparse_isolated_error_preserves_profile_across_resume(tmp_path: Path) -> None:
    """Isolated candidate errors under high_attack_sparse must preserve profile so checkpoint resume stays consistent."""
    _, close, eligible, _ = _make_sparse_gated_panel(n_days=80, n_assets=20)
    ckpt = tmp_path / "err_stream.jsonl"

    def _bad_loader(_: str) -> pd.DataFrame:
        raise RuntimeError("corrupt source panel")

    res1 = audit_factor_stream(
        ["broken_cand"],
        loader=_bad_loader,
        close=close,
        eligible=eligible,
        isolate_candidate_errors=True,
        checkpoint_path=ckpt,
        profile="high_attack_sparse",
    )
    assert res1.results["broken_cand"].route == "REJECT"
    assert res1.results["broken_cand"].profile == "high_attack_sparse"

    # Resuming with same profile succeeds cleanly without false profile mismatch
    res2 = audit_factor_stream(
        ["broken_cand"],
        loader=_bad_loader,
        close=close,
        eligible=eligible,
        isolate_candidate_errors=True,
        checkpoint_path=ckpt,
        profile="high_attack_sparse",
    )
    assert res2.results["broken_cand"].route == "REJECT"
    assert res2.results["broken_cand"].profile == "high_attack_sparse"
