"""Closeout v1 adversarial & contract regression tests for Gate 0-7, streaming, and CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factor_evaluation import (
    adjust_pvalues,
    audit_factor_admission,
    audit_factor_batch,
    audit_factor_stream,
    compute_manifest_sha256,
)
from factor_evaluation.admission import (
    _build_mtm_returns,
    _max_pairwise_spearman_corr,
    _phase_averaged_non_overlapping_stats,
)
from factor_evaluation.cli import main as cli_main


def _make_synthetic_panel(
    *,
    n_days: int = 360,
    n_assets: int = 40,
    seed: int = 42,
    signal_strength: float = 0.015,
    decay_days: int = 25,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate a deterministic synthetic panel where factor predicts forward returns."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    assets = [f"S{i:03d}" for i in range(n_assets)]

    # Persistent AR(1) latent factor with half-life ~= decay_days
    phi = math.exp(-math.log(2.0) / max(float(decay_days), 0.5))
    f = np.zeros((n_days, n_assets), dtype=np.float64)
    f[0] = rng.standard_normal(n_assets)
    innov_sd = math.sqrt(max(1.0 - phi * phi, 1e-6))
    for t in range(1, n_days):
        f[t] = phi * f[t - 1] + innov_sd * rng.standard_normal(n_assets)

    # Cross-sectionally standardized factor
    f_z = (f - f.mean(axis=1, keepdims=True)) / (f.std(axis=1, keepdims=True) + 1e-8)

    # Next-day open-to-open / close-to-close return driven by lagged factor (entry_shift=1)
    noise = rng.normal(0.0, 0.012, size=(n_days, n_assets))
    daily_ret = np.zeros((n_days, n_assets), dtype=np.float64)
    daily_ret[2:] = signal_strength / 20.0 * f_z[:-2] + noise[2:]
    daily_ret[:2] = noise[:2]

    close_arr = 100.0 * np.cumprod(1.0 + daily_ret, axis=0)
    close = pd.DataFrame(close_arr, index=dates, columns=assets)
    factor = pd.DataFrame(f_z, index=dates, columns=assets)
    eligible = pd.DataFrame(True, index=dates, columns=assets)
    return factor, close, eligible


def _reference_build_mtm_returns(close: pd.DataFrame) -> pd.DataFrame:
    arr = close.to_numpy(dtype=np.float64, copy=True)
    n_rows, n_cols = arr.shape
    ret = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    for j in range(n_cols):
        col = arr[:, j]
        pos_idx = np.flatnonzero(np.isfinite(col) & (col > 0.0))
        if pos_idx.size == 0:
            continue
        last_pos = int(pos_idx[-1])
        prev_price = math.nan
        terminal_recorded = False
        for i in range(int(pos_idx[0]), n_rows):
            v = col[i]
            if np.isfinite(v) and v > 0.0:
                if math.isfinite(prev_price):
                    ret[i, j] = v / prev_price - 1.0
                prev_price = v
            elif i < last_pos:
                if math.isfinite(prev_price):
                    ret[i, j] = 0.0
            else:
                if (
                    not terminal_recorded
                    and np.isfinite(v)
                    and v <= 0.0
                    and math.isfinite(prev_price)
                ):
                    ret[i, j] = -1.0
                    terminal_recorded = True
    return pd.DataFrame(ret, index=close.index, columns=close.columns)


def test_vectorized_build_mtm_returns_exact_parity() -> None:
    dates = pd.bdate_range("2024-01-02", periods=10)
    close = pd.DataFrame(
        {
            "normal": [10.0, 11.0, 10.5, 12.0, 12.0, 13.0, 14.0, 13.5, 15.0, 16.0],
            "susp_internal": [np.nan, 10.0, np.nan, 0.0, 12.0, np.nan, 15.0, 15.0, np.nan, np.nan],
            "delist_zero": [10.0, 11.0, 0.0, 0.0, np.nan, -1.0, np.nan, np.nan, np.nan, np.nan],
            "delist_nan_then_zero": [5.0, 6.0, np.nan, 0.0, 0.0, np.nan, np.nan, np.nan, np.nan, np.nan],
            "all_nan": [np.nan] * 10,
            "all_zero": [0.0] * 10,
        },
        index=dates,
    )
    got = _build_mtm_returns(close)
    ref = _reference_build_mtm_returns(close)
    pd.testing.assert_frame_equal(got, ref, check_exact=False, atol=0.0, rtol=0.0)


def test_gate0_pit_causality_blocks_leaking_factor() -> None:
    factor, close, eligible = _make_synthetic_panel(n_days=340, n_assets=40, seed=101)
    cutoff = factor.index[200]

    # Causal truncated factor (exact match up to cutoff)
    trunc_ok = factor.loc[:cutoff].copy()
    res_ok = audit_factor_admission(
        "clean_alpha",
        factor,
        close,
        eligible=eligible,
        truncated_factor=trunc_ok,
        pit_cutoff_date=cutoff,
        buy_cost_bps=5.0,
        sell_cost_bps=5.0,
    )
    assert res_ok.gates[0].name == "gate0_pit_causality"
    assert res_ok.gates[0].passed is True
    assert res_ok.admitted is True

    # Non-causal truncated factor (mutated history before cutoff)
    trunc_bad = factor.loc[:cutoff].copy()
    trunc_bad.iloc[50, 0] += 0.5
    res_bad = audit_factor_admission(
        "leaking_alpha",
        factor,
        close,
        eligible=eligible,
        truncated_factor=trunc_bad,
        pit_cutoff_date=cutoff,
        buy_cost_bps=5.0,
        sell_cost_bps=5.0,
    )
    assert res_bad.gates[0].name == "gate0_pit_causality"
    assert res_bad.gates[0].passed is False
    assert res_bad.admitted is False
    assert res_bad.route == "REJECT"

    # Fail-closed when require_pit_audit=True but no PIT input provided
    res_missing = audit_factor_admission(
        "missing_pit",
        factor,
        close,
        eligible=eligible,
        require_pit_audit=True,
    )
    assert res_missing.gates[0].name == "gate0_pit_causality"
    assert res_missing.gates[0].passed is False
    assert res_missing.route == "REJECT"


def test_adjust_pvalues_total_trials_prevents_cross_batch_phacking() -> None:
    df_local = adjust_pvalues({"f1": 0.01, "f2": 0.20}, method="BH")
    df_global = adjust_pvalues({"f1": 0.01, "f2": 0.20}, method="BH", total_trials=100)
    assert float(df_local.loc[df_local["hypothesis_id"] == "f1", "adjusted_p"].iloc[0]) == pytest.approx(0.02)
    assert float(df_global.loc[df_global["hypothesis_id"] == "f1", "adjusted_p"].iloc[0]) == pytest.approx(1.0)
    assert int(df_global["n_tests"].iloc[0]) == 100

    with pytest.raises(ValueError, match="total_trials"):
        adjust_pvalues({"f1": 0.01, "f2": 0.20}, method="BH", total_trials=1)


def test_gate4_sign_cancellation_and_overlap_guard() -> None:
    factor, _, eligible = _make_synthetic_panel(n_days=200, n_assets=30, seed=7)
    # Construct sign-flipping clone: +factor in H1, -factor in H2
    clone = factor.copy()
    mid = len(clone) // 2
    clone.iloc[mid:] = -clone.iloc[mid:]

    corr_old = _max_pairwise_spearman_corr(
        clone, {"base": factor}, eligible, use_abs_daily=False
    )
    corr_hardened = _max_pairwise_spearman_corr(
        clone, {"base": factor}, eligible, use_abs_daily=True
    )
    assert corr_old < 0.05
    assert corr_hardened > 0.99

    # Disjoint date overlap fails closed when min_overlap_dates > 0
    disjoint = factor.copy()
    disjoint.index = pd.bdate_range("2030-01-02", periods=len(disjoint))
    assert (
        _max_pairwise_spearman_corr(
            disjoint, {"base": factor}, eligible, min_overlap_dates=20
        )
        == 1.0
    )


def test_entry_overlay_blocked_when_net_cost_negative() -> None:
    # Fast-decaying 1-2 day signal (fails Gate 3 half-life < 5d) with modest gross alpha
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2023-01-02", periods=320)
    assets = [f"A{i:03d}" for i in range(40)]
    f_arr = rng.standard_normal((len(dates), len(assets)))
    # Return ONLY at lag 2 (entry_shift=1 -> 1-day return after entry), zero thereafter
    ret_arr = rng.normal(0.0, 0.012, size=(len(dates), len(assets)))
    ret_arr[2:] += 0.0025 * f_arr[:-2]
    close = pd.DataFrame(100.0 * np.cumprod(1.0 + ret_arr, axis=0), index=dates, columns=assets)
    factor = pd.DataFrame(f_arr, index=dates, columns=assets)
    eligible = pd.DataFrame(True, index=dates, columns=assets)

    # Under high transaction cost (80 bps per side), short-horizon net active return turns negative
    res_high_cost = audit_factor_admission(
        "fast_alpha_costly",
        factor,
        close,
        eligible=eligible,
        horizons=(2, 5, 20),
        primary_horizon=20,
        min_icir=0.30,
        min_half_life_days=5.0,
        buy_cost_bps=80.0,
        sell_cost_bps=80.0,
        require_overlay_cost_pass=True,
    )
    assert res_high_cost.route == "REJECT"
    assert any(
        g.name == "gate6_overlay_tradability" and not g.passed for g in res_high_cost.gates
    )


def test_student_t_pvalue_and_regime_scoped_route() -> None:
    # Verify Student-t p-value is strictly more conservative than normal on small sample
    idx = pd.bdate_range("2024-01-02", periods=240)
    ic_const = pd.Series(
        np.tile([0.05, 0.02, 0.08, 0.03, 0.06, 0.01], 40),
        index=idx,
    )
    _, _, _, t_st, p_t = _phase_averaged_non_overlapping_stats(
        ic_const, 20, calendar_index=idx, use_student_t=True
    )
    _, _, _, t_norm, p_norm = _phase_averaged_non_overlapping_stats(
        ic_const, 20, calendar_index=idx, use_student_t=False
    )
    assert t_st == pytest.approx(t_norm)
    assert p_t > p_norm  # Student-t has heavier tails than Gaussian

    # Regime-scoped admission on a 300-day active regime slice
    factor, close, eligible = _make_synthetic_panel(
        n_days=420, n_assets=40, seed=55, signal_strength=0.025, decay_days=25
    )
    regime_mask = pd.Series(False, index=factor.index)
    regime_mask.iloc[80:380] = True
    res_reg = audit_factor_admission(
        "regime_alpha",
        factor,
        close,
        eligible=eligible,
        primary_horizon=20,
        allow_regime_scoped=True,
        regime_mask=regime_mask,
        regime_label="bear_2023_2024",
        buy_cost_bps=5.0,
        sell_cost_bps=5.0,
    )
    assert res_reg.admitted is True
    assert res_reg.route == "REGIME_SCOPED"
    assert res_reg.valid_regime == "bear_2023_2024"
    assert res_reg.eval_window_days == 300


def test_batch_isolation_and_streaming_checkpoint_resume(tmp_path: Path) -> None:
    f1, close, eligible = _make_synthetic_panel(n_days=340, n_assets=40, seed=11)
    f2 = f1.copy()  # duplicate of f1
    f_dirty = f1.copy()
    f_dirty.iloc[10, 0] = np.inf  # invalid cell

    # 1. Batch with isolate_candidate_errors=True isolates dirty candidate instead of crashing
    batch = audit_factor_batch(
        {"f1": f1, "f2_dup": f2, "f_dirty": f_dirty},
        close,
        eligible=eligible,
        isolate_candidate_errors=True,
        strict_mode=True,
        buy_cost_bps=5.0,
        sell_cost_bps=5.0,
    )
    assert "f1" in batch.main_pool
    assert "f2_dup" in batch.rejected
    assert "f_dirty" in batch.rejected
    assert any(g.name == "gate0_data_hygiene" for g in batch.results["f_dirty"].gates)

    # 2. Streaming admission with checkpoint + resume
    store = {"f1": f1, "f2_dup": f2, "f_dirty": f_dirty}
    load_counts: dict[str, int] = {"f1": 0, "f2_dup": 0, "f_dirty": 0}

    def _loader(name: str) -> pd.DataFrame:
        load_counts[name] += 1
        return store[name]

    ckpt = tmp_path / "stream_ckpt.jsonl"
    s1 = audit_factor_stream(
        ["f1", "f2_dup", "f_dirty"],
        _loader,
        close,
        eligible=eligible,
        checkpoint_path=ckpt,
        strict_mode=True,
        buy_cost_bps=5.0,
        sell_cost_bps=5.0,
    )
    assert s1.main_pool == ("f1",)
    assert set(s1.rejected) == {"f2_dup", "f_dirty"}
    assert ckpt.exists()

    # Resume from checkpoint: rejected factors must NOT be re-loaded
    load_counts_before = dict(load_counts)
    s2 = audit_factor_stream(
        ["f1", "f2_dup", "f_dirty"],
        _loader,
        close,
        eligible=eligible,
        checkpoint_path=ckpt,
        strict_mode=True,
        buy_cost_bps=5.0,
        sell_cost_bps=5.0,
    )
    assert s2.main_pool == s1.main_pool
    assert load_counts["f2_dup"] == load_counts_before["f2_dup"]
    assert load_counts["f_dirty"] == load_counts_before["f_dirty"]


def test_manifest_sha256_and_cli_roundtrip(tmp_path: Path) -> None:
    f1, close, eligible = _make_synthetic_panel(n_days=340, n_assets=40, seed=21)
    factors_dir = tmp_path / "factors"
    factors_dir.mkdir()
    f1.to_csv(factors_dir / "alpha_clean.csv")
    close_p = tmp_path / "close.csv"
    elig_p = tmp_path / "eligible.csv"
    close.to_csv(close_p)
    eligible.to_csv(elig_p)

    out_mf = tmp_path / "manifest.json"
    out_sum = tmp_path / "summary.csv"
    rc = cli_main(
        [
            "audit",
            "--factors-dir",
            str(factors_dir),
            "--close",
            str(close_p),
            "--eligible",
            str(elig_p),
            "--strict",
            "--out-manifest",
            str(out_mf),
            "--out-summary",
            str(out_sum),
            "--eval-universe",
            "Full-A",
            "--source-repo",
            "factor-compute",
        ]
    )
    assert rc == 0
    assert out_mf.exists() and out_sum.exists()

    raw = json.loads(out_mf.read_text(encoding="utf-8"))
    assert raw["manifest_sha256"] == compute_manifest_sha256(raw)
    assert raw["eval_universe"] == "Full-A"
    assert raw["source_repo"] == "factor-compute"
    assert cli_main(["verify-manifest", str(out_mf)]) == 0

    # Tamper and verify CLI fails closed with exit code 1
    raw["eval_universe"] = "TAMPERED"
    tampered_p = tmp_path / "tampered.json"
    tampered_p.write_text(json.dumps(raw), encoding="utf-8")
    assert cli_main(["verify-manifest", str(tampered_p)]) == 1


def test_gate6_inverted_u_guard() -> None:
    """Factor whose top quantile Q5 underperforms Q4 (inverted-U) is caught by max_top_group_drop."""
    rng = np.random.default_rng(77)
    dates = pd.bdate_range("2023-01-02", periods=320)
    assets = [f"U{i:03d}" for i in range(50)]
    # Slow-moving factor so 20d rebalance cleanly reflects the inverted-U payoff
    base = rng.standard_normal(len(assets))
    f_arr = np.tile(base, (len(dates), 1)) + rng.normal(0.0, 0.05, size=(len(dates), len(assets)))
    ret_arr = rng.normal(0.0, 0.008, size=(len(dates), len(assets)))
    ranks = np.argsort(np.argsort(base))
    bins = ranks // 10
    drift = np.array([-0.0010, -0.0002, 0.0003, 0.0018, 0.0004])[bins]
    ret_arr[2:] += drift
    close = pd.DataFrame(100.0 * np.cumprod(1.0 + ret_arr, axis=0), index=dates, columns=assets)
    factor = pd.DataFrame(f_arr, index=dates, columns=assets)
    eligible = pd.DataFrame(True, index=dates, columns=assets)

    res_guarded = audit_factor_admission(
        "inverted_u",
        factor,
        close,
        eligible=eligible,
        primary_horizon=20,
        buy_cost_bps=2.0,
        sell_cost_bps=2.0,
        max_top_group_drop=0.005,
    )
    assert len(res_guarded.group_cagrs) == 5
    assert res_guarded.group_cagrs[4] < res_guarded.group_cagrs[3] - 0.005
    g6 = next(g for g in res_guarded.gates if g.name == "gate6_long_only_tradability")
    assert g6.passed is False


def test_build_mtm_returns_carry_post_delist_nan_preserves_terminal_zero() -> None:
    """carry_post_delist_nan=True carries 0% MTM after delisting NaNs while preserving -1.0 on <=0."""
    dates = pd.bdate_range("2024-01-02", periods=6)
    close = pd.DataFrame(
        {
            "delist_nan": [10.0, 11.0, 12.0, np.nan, np.nan, np.nan],
            "delist_zero": [10.0, 11.0, 0.0, 0.0, np.nan, np.nan],
            "never_listed": [np.nan] * 6,
        },
        index=dates,
    )
    r = _build_mtm_returns(close, carry_post_delist_nan=True)
    # Post-delisting NaN rows carry 0.0 MTM return
    assert np.allclose(r["delist_nan"].iloc[3:].to_numpy(), 0.0)
    # First <= 0 still records exact -1.0 wipeout, subsequent rows carry 0.0
    assert math.isclose(float(r["delist_zero"].iloc[2]), -1.0)
    assert np.allclose(r["delist_zero"].iloc[3:].to_numpy(), 0.0)
    # Never-listed column remains all-NaN
    assert r["never_listed"].isna().all()


def test_gate6_mid_holding_delisting_does_not_abort_nav() -> None:
    """Mid-rebalance-window delistings must not abort Gate 6 NAV with MISSING_HELD_RETURN."""
    factor, close, eligible = _make_synthetic_panel(n_days=340, n_assets=40, seed=202)
    # Permanently delist 4 assets mid-window (prices become NaN after day 110)
    for col in close.columns[:4]:
        close.loc[close.index[110:], col] = np.nan
        eligible.loc[eligible.index[110:], col] = False

    res = audit_factor_admission(
        "test_delist",
        factor,
        close,
        eligible=eligible,
        primary_horizon=20,
        horizons=(5, 20),
        entry_shift=1,
        min_cross_section=20,
    )
    assert math.isfinite(res.top_active_excess)
    assert math.isfinite(res.long_short_spread)
    assert math.isfinite(res.quantile_monotonicity)

    # Also verify audit_factor_batch precomputed MTM path
    bres = audit_factor_batch(
        {"test_delist": factor},
        close,
        eligible=eligible,
        primary_horizon=20,
        entry_shift=1,
        min_cross_section=20,
    )
    b_item = bres.results["test_delist"]
    assert math.isfinite(b_item.top_active_excess)
    assert math.isfinite(b_item.long_short_spread)
    assert math.isfinite(b_item.quantile_monotonicity)


def test_cli_verify_manifest_accepts_conditional_regime(tmp_path: Path) -> None:
    raw = {
        "schema_version": "factor_manifest/1.0",
        "factor_compute_commit": "e3bf063",
        "factor_evaluation_commit": "d4dc14c",
        "generated_at": "2026-12-22T09:00:00+00:00",
        "factors": {
            "f_cond": {
                "route": "CONDITIONAL_REGIME",
                "direction": 1,
                "best_horizon": 20,
                "gate6_pass": True,
                "target_regimes": ["bear", "high_vol"],
                "regime_affinity": 1,
            }
        },
    }
    raw["manifest_sha256"] = compute_manifest_sha256(raw)
    mf_path = tmp_path / "cond_manifest.json"
    mf_path.write_text(json.dumps(raw), encoding="utf-8")
    assert cli_main(["verify-manifest", str(mf_path)]) == 0


# =============================================================================
# Framework Hardening & Conditional Regime SSOT Adversarial Tests
# =============================================================================


def test_route_enum_ssot_invariants_and_bucketing() -> None:
    from typing import get_args

    from factor_evaluation.admission import (
        ADMITTED_ROUTES,
        ALL_ROUTES,
        FactorAdmissionResult,
        FactorRouteDecision,
        _build_batch_admission_result,
    )
    from factor_evaluation.cli import ALLOWED_MANIFEST_ROUTES

    assert get_args(FactorRouteDecision) == ALL_ROUTES
    assert ALL_ROUTES == (*ADMITTED_ROUTES, "REJECT")
    assert ADMITTED_ROUTES == ALLOWED_MANIFEST_ROUTES
    assert "CONDITIONAL_REGIME" in ADMITTED_ROUTES

    def _mk(name: str, route: str, admitted: bool = True) -> FactorAdmissionResult:
        return FactorAdmissionResult(
            factor_name=name,
            admitted=admitted,
            route=route,  # type: ignore[arg-type]
            gates=(),
            non_overlapping_icir=0.5,
            first_half_ic=0.02,
            second_half_ic=0.02,
            half_life_days=10.0,
            max_library_corr=0.1,
            lifecycle_state="ACTIVE",
            effective_direction=1,
            target_regimes=("RISK_ON",) if route == "CONDITIONAL_REGIME" else (),
        )

    results = {
        "f_main": _mk("f_main", "MAIN_POOL"),
        "f_gate": _mk("f_gate", "GATE_ONLY"),
        "f_ovl": _mk("f_ovl", "ENTRY_OVERLAY"),
        "f_reg": _mk("f_reg", "REGIME_SCOPED"),
        "f_cond": _mk("f_cond", "CONDITIONAL_REGIME"),
        "f_rej": _mk("f_rej", "REJECT", admitted=False),
    }
    batch = _build_batch_admission_result(results, [])
    assert batch.main_pool == ("f_main",)
    assert batch.gate_only == ("f_gate",)
    assert batch.entry_overlay == ("f_ovl",)
    assert batch.regime_scoped == ("f_reg",)
    assert batch.conditional_regime == ("f_cond",)
    assert batch.rejected == ("f_rej",)
    assert batch.to_dict()["conditional_regime"] == ["f_cond"]

    with pytest.raises(ValueError, match="unrecognized route"):
        _build_batch_admission_result({"f_bad": _mk("f_bad", "BOGUS_ROUTE")}, [])


def test_conditional_regime_checkpoint_roundtrip_preserves_all_fields() -> None:
    import json
    from dataclasses import fields

    from factor_evaluation.admission import (
        FactorAdmissionResult,
        _deserialize_admission_result,
    )

    orig = FactorAdmissionResult(
        factor_name="cond_alpha",
        admitted=True,
        route="CONDITIONAL_REGIME",
        gates=(),
        non_overlapping_icir=0.82,
        first_half_ic=0.03,
        second_half_ic=0.04,
        half_life_days=12.0,
        max_library_corr=0.15,
        lifecycle_state="ACTIVE",
        effective_direction=-1,
        non_overlapping_pvalue=0.002,
        target_regimes=("RISK_ON", "BULL"),
        regime_affinity=1,
        conditional_icir_by_regime={"RISK_ON": 0.91, "RISK_OFF": float("nan")},
        off_regime_floor_ic=-0.012,
        conditional_audit_meta={"active_days": 320, "loeo_min_icir": 0.52},
        eval_window_days=500,
    )
    payload = json.dumps(orig.to_dict(), allow_nan=False)
    restored = _deserialize_admission_result(json.loads(payload))
    for f in fields(FactorAdmissionResult):
        v1 = getattr(orig, f.name)
        v2 = getattr(restored, f.name)
        if f.name == "conditional_icir_by_regime":
            assert set(v1.keys()) == set(v2.keys())
            assert v2["RISK_ON"] == 0.91 and np.isnan(v2["RISK_OFF"])
        elif isinstance(v1, float) and np.isnan(v1):
            assert np.isnan(v2)
        else:
            assert v1 == v2, f"Round-trip mismatch on field {f.name}"


def test_conditional_regime_adversarial_edge_cases() -> None:
    import pandas as pd

    from factor_evaluation.conditional import (
        ConditionalRegimeConfig,
        evaluate_conditional_regime,
    )

    dates = pd.bdate_range("2020-01-02", periods=600)
    rng = np.random.default_rng(123)
    ic = pd.Series(rng.normal(0.01, 0.04, size=600), index=dates)
    labels = np.array(["RISK_ON"] * 300 + [None] * 150 + ["RISK_OFF"] * 150, dtype=object)
    reg = pd.Series(labels, index=dates)

    # None / pd.NA must NOT become "NONE" or "<NA>" off-regime buckets
    res = evaluate_conditional_regime(
        "cond_na_guard",
        ic,
        reg,
        target_regimes=["RISK_ON"],
        config=ConditionalRegimeConfig(permutation_trials=50, random_seed=7),
    )
    assert "NONE" not in res.conditional_icir_by_regime
    assert "<NA>" not in res.conditional_icir_by_regime
    assert "NAN" not in res.conditional_icir_by_regime

    # Bare string target_regimes must be rejected
    with pytest.raises(TypeError, match="bare string"):
        evaluate_conditional_regime("cond_str", ic, reg, target_regimes="RISK_ON")

    # Bool regime_affinity_override must be rejected
    with pytest.raises(ValueError, match="regime_affinity_override"):
        evaluate_conditional_regime(
            "cond_bool_aff", ic, reg, target_regimes=["RISK_ON"], regime_affinity_override=True
        )

    # Duplicate timestamps must be rejected
    dup_ic = pd.concat([ic, ic.iloc[:1]])
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_conditional_regime("cond_dup", dup_ic, reg, target_regimes=["RISK_ON"])

    dup_reg = pd.concat([reg, reg.iloc[:1]])
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_conditional_regime("cond_dup_reg", ic, dup_reg, target_regimes=["RISK_ON"])

    # Invalid config bounds must fail closed
    with pytest.raises(ValueError):
        evaluate_conditional_regime(
            "cond_bad_cfg",
            ic,
            reg,
            target_regimes=["RISK_ON"],
            config=ConditionalRegimeConfig(permutation_pvalue_max=1.5),
        )
    with pytest.raises(TypeError):
        evaluate_conditional_regime(
            "cond_bool_cfg",
            ic,
            reg,
            target_regimes=["RISK_ON"],
            config=ConditionalRegimeConfig(lag_stress_days=True),  # type: ignore[arg-type]
        )

    # Constant IC across episodes -> all-NaN LOEO slice must emit ZERO RuntimeWarning and fail C3
    const_ic = pd.Series(0.02, index=dates)
    ep_labels = np.array(["NEUTRAL"] * 600, dtype=object)
    for start in (20, 140, 260, 380):
        ep_labels[start : start + 40] = "RISK_ON"
    res_const = evaluate_conditional_regime(
        "cond_const",
        const_ic,
        pd.Series(ep_labels, index=dates),
        target_regimes=["RISK_ON"],
        config=ConditionalRegimeConfig(permutation_trials=20),
    )
    assert np.isnan(res_const.loeo_min_icir)
    assert not res_const.admitted

    # C5 threshold must equal max(lag_stress_icir_min, retention_floor)
    strong_ic = pd.Series(rng.normal(0.0, 0.04, size=600), index=dates)
    strong_ic.iloc[ep_labels == "RISK_ON"] = rng.normal(0.08, 0.04, size=int((ep_labels == "RISK_ON").sum()))
    cfg_c5 = ConditionalRegimeConfig(
        lag_stress_icir_min=0.45,
        lag_stress_retention_min=0.60,
        permutation_trials=20,
    )
    res_c5 = evaluate_conditional_regime(
        "cond_c5", strong_ic, pd.Series(ep_labels, index=dates), target_regimes=["RISK_ON"], config=cfg_c5
    )
    c5_gate = next(g for g in res_c5.gates if g.name == "C5_lag5_stress")
    expected_thr = max(cfg_c5.lag_stress_icir_min, cfg_c5.lag_stress_retention_min * res_c5.target_icir_oos)
    assert np.isclose(c5_gate.threshold, expected_thr)


def test_export_manifest_fail_closed_and_cli_guards(tmp_path: Path) -> None:
    import pandas as pd

    from factor_evaluation.admission import (
        BatchAdmissionResult,
        FactorAdmissionResult,
        export_admitted_factors_manifest,
    )
    from factor_evaluation.cli import main as cli_main
    from factor_evaluation.cli import verify_manifest_dict

    def _batch_of(res: FactorAdmissionResult) -> BatchAdmissionResult:
        return BatchAdmissionResult(
            results={res.factor_name: res},
            summary=pd.DataFrame(),
            main_pool=(),
            gate_only=(),
            entry_overlay=(),
            rejected=(),
            conditional_regime=(res.factor_name,) if res.route == "CONDITIONAL_REGIME" else (),
        )

    # Valid CONDITIONAL_REGIME exports & self-validates
    ok_res = FactorAdmissionResult(
        factor_name="f_cond_ok",
        admitted=True,
        route="CONDITIONAL_REGIME",
        gates=(),
        non_overlapping_icir=0.8,
        first_half_ic=0.03,
        second_half_ic=0.03,
        half_life_days=15.0,
        max_library_corr=0.1,
        lifecycle_state="ACTIVE",
        effective_direction=1,
        target_regimes=("RISK_ON",),
        regime_affinity=1,
    )
    m = export_admitted_factors_manifest(_batch_of(ok_res))
    assert verify_manifest_dict(m) == []

    # Empty target_regimes on CONDITIONAL_REGIME fails closed
    bad_empty_tr = FactorAdmissionResult(
        factor_name="f_cond_empty",
        admitted=True,
        route="CONDITIONAL_REGIME",
        gates=(),
        non_overlapping_icir=0.8,
        first_half_ic=0.03,
        second_half_ic=0.03,
        half_life_days=15.0,
        max_library_corr=0.1,
        lifecycle_state="ACTIVE",
        effective_direction=1,
        target_regimes=(),
        regime_affinity=1,
    )
    with pytest.raises(ValueError, match="target_regimes"):
        export_admitted_factors_manifest(_batch_of(bad_empty_tr))

    # Bool effective_direction fails closed
    bad_dir = FactorAdmissionResult(
        factor_name="f_bool_dir",
        admitted=True,
        route="MAIN_POOL",
        gates=(),
        non_overlapping_icir=0.8,
        first_half_ic=0.03,
        second_half_ic=0.03,
        half_life_days=15.0,
        max_library_corr=0.1,
        lifecycle_state="ACTIVE",
        effective_direction=True,  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match="effective_direction"):
        export_admitted_factors_manifest(_batch_of(bad_dir))

    # CLI audit rejects duplicate stems and NaN in eligible panel
    fdir = tmp_path / "factors"
    fdir.mkdir()
    dates = pd.bdate_range("2022-01-03", periods=10)
    df = pd.DataFrame({"A": np.arange(10.0), "B": np.arange(10.0)}, index=dates)
    df.to_csv(fdir / "alpha1.csv")
    (fdir / "alpha1.parquet").write_bytes(b"")
    close_p = tmp_path / "close.csv"
    df.to_csv(close_p)
    elig_p = tmp_path / "eligible.csv"
    elig_df = pd.DataFrame({"A": [True] * 10, "B": [True] * 9 + [np.nan]}, index=dates)
    elig_df.to_csv(elig_p)

    rc_dup = cli_main(
        ["audit", "--factors-dir", str(fdir), "--close", str(close_p), "--eligible", str(elig_p)]
    )
    assert rc_dup == 2

    (fdir / "alpha1.parquet").unlink()
    rc_nan = cli_main(
        ["audit", "--factors-dir", str(fdir), "--close", str(close_p), "--eligible", str(elig_p)]
    )
    assert rc_nan == 2


def test_framework_wide_numeric_and_config_fail_closed() -> None:
    import pandas as pd

    import factor_evaluation as fe

    dates = pd.bdate_range("2022-01-03", periods=40)
    cols = [f"S{i}" for i in range(6)]
    rng = np.random.default_rng(7)
    bool_df = pd.DataFrame(rng.random((40, 6)) > 0.5, index=dates, columns=cols)
    num_df = pd.DataFrame(rng.normal(size=(40, 6)), index=dates, columns=cols)
    bool_s = pd.Series(rng.random(40) > 0.5, index=dates)
    num_s = pd.Series(rng.normal(0.0, 0.01, size=40), index=dates)
    elig = pd.DataFrame(True, index=dates, columns=cols)

    # All numeric-panel & series entrypoints must reject bool dtype consistently
    with pytest.raises(TypeError):
        fe.detect_zero_inflation(bool_df, eligible=elig)
    with pytest.raises(TypeError):
        fe.diagnose_scale_exposure(bool_df, num_df.abs() + 1.0, eligible=elig)
    with pytest.raises(TypeError):
        fe.factor_correlation_matrix({"a": bool_df, "b": num_df}, eligible=elig)
    with pytest.raises(TypeError):
        fe.orthogonalize_factors({"a": bool_df, "b": num_df}, eligible=elig)
    with pytest.raises(TypeError):
        fe.tail_crash_correlation(bool_s, num_s)
    with pytest.raises(TypeError):
        fe.pure_factor_returns(bool_df, num_df, eligible=elig)
    with pytest.raises(TypeError):
        fe.factor_crowding_metrics(bool_df, activity=num_df, eligible=elig)
    with pytest.raises(TypeError):
        fe.circular_shift_placebo(bool_df, num_df, eligible=elig, n_shifts=5)
    with pytest.raises(TypeError):
        fe.cross_section_shift_placebo(bool_df, num_df, eligible=elig, n_shifts=5)
    with pytest.raises(TypeError):
        fe.neutralization_audit(bool_df, num_df, exposures={"size": num_df}, eligible=elig)
    with pytest.raises(TypeError):
        fe.capacity_stress(pd.DataFrame(), bool_df, capital=1e6, participation_limit=0.05)

    # Config dataclasses must fail closed at construction time (__post_init__)
    with pytest.raises(ValueError):
        fe.ScreeningConfig(split_date="not-a-date")
    with pytest.raises(ValueError):
        fe.ScreeningConfig(recent_start_date="")
    with pytest.raises(ValueError):
        fe.ConditionalRegimeConfig(min_active_days=-1)
    with pytest.raises(ValueError):
        fe.ConditionalRegimeConfig(permutation_pvalue_max=1.5)


def test_admission_existing_library_and_regime_mask_fail_closed() -> None:
    import pandas as pd

    import factor_evaluation as fe

    dates = pd.bdate_range("2022-01-03", periods=40)
    cols = [f"S{i}" for i in range(6)]
    rng = np.random.default_rng(19)
    factor = pd.DataFrame(rng.normal(size=(40, 6)), index=dates, columns=cols)
    close = pd.DataFrame(
        10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=(40, 6)), axis=0)),
        index=dates,
        columns=cols,
    )
    elig = pd.DataFrame(True, index=dates, columns=cols)
    bool_df = pd.DataFrame(True, index=dates, columns=cols)

    # existing_library must reject bool DataFrames
    with pytest.raises(TypeError):
        fe.audit_factor_admission(
            "f1", factor, close, eligible=elig, existing_library={"b": bool_df}, primary_horizon=5
        )

    # regime_mask must reject object/NaN dtype (and never emit FutureWarning), nullable NA, or dup index
    bad_obj_mask = pd.Series([True] * 39 + [np.nan], index=dates, dtype=object)
    with pytest.raises(TypeError, match="boolean dtype"):
        fe.audit_factor_admission(
            "f1",
            factor,
            close,
            eligible=elig,
            allow_regime_scoped=True,
            regime_mask=bad_obj_mask,
            primary_horizon=5,
        )

    bad_nullable_mask = pd.Series([True] * 39 + [pd.NA], index=dates, dtype="boolean")
    with pytest.raises(ValueError, match="NaN/NA"):
        fe.audit_factor_admission(
            "f1",
            factor,
            close,
            eligible=elig,
            allow_regime_scoped=True,
            regime_mask=bad_nullable_mask,
            primary_horizon=5,
        )

    dup_mask = pd.Series([True] * 41, index=dates.append(dates[:1]), dtype=bool)
    with pytest.raises(ValueError, match="duplicate"):
        fe.audit_factor_admission(
            "f1",
            factor,
            close,
            eligible=elig,
            allow_regime_scoped=True,
            regime_mask=dup_mask,
            primary_horizon=5,
        )


def test_v4_cross_module_input_boundaries_fail_closed() -> None:
    """Round-4 adversarial sweep: reject bool/dup/tz/inf across portfolios, admission, orthogonality, research, screening."""
    import factor_evaluation as fe

    rng = np.random.default_rng(101)
    dates = pd.bdate_range("2022-01-03", periods=40)
    syms = [f"S{i:02d}" for i in range(10)]
    factor = pd.DataFrame(rng.normal(size=(40, 10)), index=dates, columns=syms)
    fwd = pd.DataFrame(rng.normal(0.0, 0.02, size=(40, 10)), index=dates, columns=syms)
    close = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=(40, 10)), axis=0)),
        index=dates,
        columns=syms,
    )
    elig = pd.DataFrame(True, index=dates, columns=syms)
    bool_df = pd.DataFrame(True, index=dates, columns=syms)
    bench = pd.Series(rng.normal(0.0, 0.01, size=40), index=dates)
    bool_s = pd.Series(True, index=dates)
    tz_s = pd.Series(bench.to_numpy(), index=dates.tz_localize("UTC"))
    inf_s = bench.copy()
    inf_s.iloc[3] = np.inf
    dup_dates = pd.DatetimeIndex([dates[0], dates[0], *dates[2:]])
    dup_df = pd.DataFrame(factor.to_numpy(), index=dup_dates, columns=syms)
    tz_df = pd.DataFrame(factor.to_numpy(), index=dates.tz_localize("UTC"), columns=syms)

    # 1. portfolios.build_pool_benchmarks rejects bool market_cap
    with pytest.raises(TypeError, match="numeric"):
        fe.build_pool_benchmarks(fwd, elig, market_cap=bool_df)

    # 2. portfolios.decompose_active_return rejects bool, tz, dup, inf
    with pytest.raises(TypeError, match="real numeric"):
        fe.decompose_active_return(bool_s, bench, bench)
    with pytest.raises(ValueError, match="timezone-naive"):
        fe.decompose_active_return(tz_s, bench, bench)
    with pytest.raises(ValueError, match="inf"):
        fe.decompose_active_return(inf_s, bench, bench)

    # 3. admission benchmark_returns & batch/stream existing_library fail closed
    with pytest.raises(TypeError, match="real numeric"):
        fe.audit_factor_admission(
            "f", factor, close, eligible=elig, require_long_only=False, benchmark_returns=bool_s
        )
    with pytest.raises(ValueError, match="timezone-naive"):
        fe.audit_factor_admission("f", factor, close, eligible=elig, benchmark_returns=tz_s)
    with pytest.raises(ValueError, match="inf"):
        fe.audit_factor_admission("f", factor, close, eligible=elig, benchmark_returns=inf_s)
    with pytest.raises(TypeError, match="numeric"):
        fe.audit_factor_batch({}, close, eligible=elig, existing_library={"lib": bool_df})
    with pytest.raises(TypeError, match="numeric"):
        fe.audit_factor_stream(
            [], lambda _n: factor, close, eligible=elig, existing_library={"lib": bool_df}
        )

    # 4. orthogonality.cluster_deduplicate(mode="ic_series") rejects bool/dup/tz
    with pytest.raises(TypeError, match="real numeric"):
        fe.cluster_deduplicate(bool_df, mode="ic_series")
    with pytest.raises(ValueError, match="duplicate"):
        fe.cluster_deduplicate(dup_df, mode="ic_series")
    with pytest.raises(ValueError, match="timezone-naive"):
        fe.cluster_deduplicate(tz_df, mode="ic_series")

    # 5. research.discrete_half_life rejects bool IC values
    with pytest.raises(TypeError, match="real number"):
        fe.discrete_half_life({1: True, 2: 0.02})  # type: ignore[dict-item]

    # 6. screening.evaluate_factor_robustness validates coverage in [0, 1] and rejects +/-inf autocorr_1d
    with pytest.raises(TypeError, match="real number"):
        fe.evaluate_factor_robustness(bench, factor_name="f", coverage=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        fe.evaluate_factor_robustness(bench, factor_name="f", coverage=float("nan"))
    with pytest.raises(ValueError, match="<="):
        fe.evaluate_factor_robustness(bench, factor_name="f", coverage=1.5)
    with pytest.raises(ValueError, match="finite or NaN"):
        fe.evaluate_factor_robustness(bench, factor_name="f", autocorr_1d=float("inf"))


def test_v4_cli_rejects_nonstandard_json_and_string_eligible(tmp_path: Path) -> None:
    """CLI verify-manifest rejects NaN/Infinity JSON; CLI audit rejects string 'False' in eligible CSV."""
    from factor_evaluation.cli import main as cli_main

    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text('{"schema_version": "factor_manifest/1.0", "x": NaN}', encoding="utf-8")
    assert cli_main(["verify-manifest", str(bad_manifest)]) == 2

    dates = pd.bdate_range("2022-01-03", periods=5)
    fdir = tmp_path / "factors"
    fdir.mkdir()
    pd.DataFrame({"S0": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=dates).to_csv(fdir / "f1.csv")
    close_p = tmp_path / "close.csv"
    pd.DataFrame({"S0": [10.0, 10.1, 10.2, 10.3, 10.4]}, index=dates).to_csv(close_p)
    elig_p = tmp_path / "elig.csv"
    pd.DataFrame({"S0": ["no", "no", "no", "no", "no"]}, index=dates).to_csv(elig_p)
    assert (
        cli_main(
            [
                "audit",
                "--factors-dir",
                str(fdir),
                "--close",
                str(close_p),
                "--eligible",
                str(elig_p),
            ]
        )
        == 2
    )


def test_v5_container_schema_and_identifier_contracts() -> None:
    """Round-5 adversarial sweep: schema, scores, blank factor_name, participation_limit, and return < -1.0."""
    import factor_evaluation as fe

    rng = np.random.default_rng(202)
    dates = pd.bdate_range("2022-01-03", periods=40)
    syms = [f"S{i:02d}" for i in range(10)]
    factor = pd.DataFrame(rng.normal(size=(40, 10)), index=dates, columns=syms)
    close = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=(40, 10)), axis=0)),
        index=dates,
        columns=syms,
    )
    elig = pd.DataFrame(True, index=dates, columns=syms)
    bench = pd.Series(rng.normal(0.0, 0.01, size=40), index=dates)

    # 1. capacity_stress missing column, participation_limit > 1.0, inf trade_value
    with pytest.raises(ValueError, match="trade_value"):
        fe.capacity_stress(pd.DataFrame({"date": [dates[5]]}), adv=close, capital=1e6, participation_limit=0.1)
    with pytest.raises(ValueError, match="<="):
        fe.capacity_stress(
            pd.DataFrame({"trade_value": [1e4]}, index=pd.MultiIndex.from_tuples([(dates[5], "S00")])),
            adv=close,
            capital=1e6,
            participation_limit=1.5,
        )
    with pytest.raises(ValueError, match="inf"):
        fe.capacity_stress(
            pd.DataFrame({"trade_value": [np.inf]}, index=pd.MultiIndex.from_tuples([(dates[5], "S00")])),
            adv=close,
            capital=1e6,
            participation_limit=0.1,
        )

    # 2. apply_screening_gates & cluster_and_deduplicate missing required columns
    with pytest.raises(ValueError, match="missing required columns"):
        fe.apply_screening_gates(pd.DataFrame({"factor": ["f1"]}))
    with pytest.raises(ValueError, match="missing required columns"):
        fe.cluster_and_deduplicate(factor, pd.DataFrame({"factor": ["S00"]}), min_periods=5)

    # 3. cluster_deduplicate rejects bool scores
    with pytest.raises(TypeError, match="real number"):
        fe.cluster_deduplicate({"a": factor, "b": factor}, scores={"a": True, "b": 1.0}, min_cross_section=5)  # type: ignore[dict-item]

    # 4. blank factor_name rejected via SSOT validate_non_empty_str
    with pytest.raises(ValueError, match="non-empty string"):
        fe.audit_factor_admission("   ", factor, close, eligible=elig, primary_horizon=5)
    with pytest.raises(ValueError, match="non-empty string"):
        fe.evaluate_conditional_regime("", bench, pd.Series("BULL", index=dates), ["BULL"])
    with pytest.raises(ValueError, match="non-empty string"):
        fe.evaluate_factor_robustness(bench, factor_name="  ")

    # 5. decompose_active_return rejects returns < -1.0
    with pytest.raises(ValueError, match=">= -1.0"):
        fe.decompose_active_return(pd.Series([-1.5] * 40, index=dates), bench, bench)
