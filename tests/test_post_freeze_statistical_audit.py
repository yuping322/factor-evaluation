"""Post-freeze deep statistical correctness, checkpoint identity, differential, and numerical audit suite."""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats

from factor_evaluation._checkpoint import CHECKPOINT_SCHEMA_VERSION
from factor_evaluation.admission import (
    AdmissionGateCheck,
    FactorAdmissionResult,
    _compact_panel_frame,
    _compute_forward_returns_panel,
    _deserialize_admission_result,
    _neutralize_for_gate7,
    _phase_averaged_non_overlapping_stats_full,
    audit_factor_admission,
    audit_factor_batch,
    audit_factor_stream,
    compute_manifest_sha256,
    export_admitted_factors_manifest,
    validate_factor_manifest,
)
from factor_evaluation.overfit import adjust_pvalues
from factor_evaluation.performance import summarize_portfolios, summarize_portfolios_extended
from factor_evaluation.portfolios import factor_portfolios
from factor_evaluation.research import neutralization_audit
from factor_evaluation.statistics import evaluate


def _make_clean_alpha_panel(
    n_days: int = 320,
    n_assets: int = 36,
    seed: int = 42,
    signal_strength: float = 0.012,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    """Generate a deterministic panel where factor (+1) cleanly passes all 6/7 gates."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n_days, freq="B")
    assets = [f"A{i:02d}" for i in range(n_assets)]

    # Persistent cross-sectional alpha signal (AR(1) with rho=0.92 -> long half-life)
    sig = np.zeros((n_days, n_assets), dtype=np.float64)
    sig[0] = rng.normal(0.0, 1.0, size=n_assets)
    for t in range(1, n_days):
        sig[t] = 0.92 * sig[t - 1] + math.sqrt(1.0 - 0.92**2) * rng.normal(0.0, 1.0, size=n_assets)

    # Next-day returns driven by signal(t-2) so entry_shift=1 captures genuine alpha
    daily_ret = rng.normal(0.0003, 0.014, size=(n_days, n_assets))
    for t in range(2, n_days):
        daily_ret[t] += signal_strength * (sig[t - 2] / (np.std(sig[t - 2]) + 1e-12))

    close_arr = 100.0 * np.cumprod(1.0 + daily_ret, axis=0)
    factor = pd.DataFrame(sig, index=dates, columns=assets)
    close = pd.DataFrame(close_arr, index=dates, columns=assets)
    eligible = pd.DataFrame(True, index=dates, columns=assets)
    bench = pd.Series(daily_ret.mean(axis=1), index=dates, name="bench")
    return factor, close, eligible, bench


# =============================================================================
# PART A: Checkpoint Computation Identity & Recovery Tests (Round 1)
# =============================================================================




def _assert_admission_equal(a: FactorAdmissionResult, b: FactorAdmissionResult) -> None:
    """Compare two FactorAdmissionResult objects treating NaN == NaN."""
    assert a.to_dict().keys() == b.to_dict().keys()
    for k, va in a.to_dict().items():
        vb = b.to_dict()[k]
        if isinstance(va, float) and isinstance(vb, float):
            if np.isnan(va) and np.isnan(vb):
                continue
            assert np.isclose(va, vb, rtol=1e-12, atol=1e-12), f"{k}: {va} != {vb}"
        else:
            assert va == vb, f"{k}: {va!r} != {vb!r}"


def test_p0_reproduced_direction_flip_does_not_reuse_stale_checkpoint(tmp_path: Path) -> None:
    """Reproduced P0 bug: direction=+1 passes, then direction=-1 on same checkpoint MUST recompute and REJECT."""
    factor, close, eligible, bench = _make_clean_alpha_panel(seed=101)
    ckpt = tmp_path / "dir_flip_ckpt.jsonl"

    # 1. Run with direction=+1 -> admitted
    s_pos = audit_factor_stream(
        ["alpha1"],
        lambda _: factor,
        close,
        eligible=eligible,
        benchmark_returns=bench,
        directions={"alpha1": 1},
        checkpoint_path=ckpt,
        buy_cost_bps=5.0,
        sell_cost_bps=5.0,
    )
    assert s_pos.results["alpha1"].admitted is True
    assert s_pos.results["alpha1"].effective_direction == 1

    # 2. Run with direction=-1 on SAME checkpoint -> MUST recompute and REJECT with effective_direction=-1
    s_neg_ckpt = audit_factor_stream(
        ["alpha1"],
        lambda _: factor,
        close,
        eligible=eligible,
        benchmark_returns=bench,
        directions={"alpha1": -1},
        checkpoint_path=ckpt,
        buy_cost_bps=5.0,
        sell_cost_bps=5.0,
    )
    # 3. Independent fresh run with direction=-1 (no checkpoint)
    s_neg_fresh = audit_factor_stream(
        ["alpha1"],
        lambda _: factor,
        close,
        eligible=eligible,
        benchmark_returns=bench,
        directions={"alpha1": -1},
        checkpoint_path=None,
        buy_cost_bps=5.0,
        sell_cost_bps=5.0,
    )

    assert s_neg_ckpt.results["alpha1"].admitted is False
    assert s_neg_ckpt.results["alpha1"].route == "REJECT"
    assert s_neg_ckpt.results["alpha1"].effective_direction == -1
    assert s_neg_ckpt.results["alpha1"].admitted == s_neg_fresh.results["alpha1"].admitted
    assert s_neg_ckpt.results["alpha1"].route == s_neg_fresh.results["alpha1"].route
    assert s_neg_ckpt.results["alpha1"].effective_direction == s_neg_fresh.results["alpha1"].effective_direction
    assert math.isclose(
        s_neg_ckpt.results["alpha1"].non_overlapping_icir,
        s_neg_fresh.results["alpha1"].non_overlapping_icir,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )


def test_checkpoint_invalidates_on_every_material_input_change(tmp_path: Path) -> None:
    """Changing factor values, close, eligible, costs, horizon, library, regime_mask, style, thresholds, or FDR invalidates checkpoint."""
    factor, close, eligible, bench = _make_clean_alpha_panel(n_days=260, n_assets=24, seed=202)
    ckpt = tmp_path / "full_identity.jsonl"
    style = pd.DataFrame(
        np.random.default_rng(7).normal(0.0, 1.0, size=factor.shape),
        index=factor.index,
        columns=factor.columns,
    )
    lib_peer = pd.DataFrame(
        np.random.default_rng(8).normal(0.0, 1.0, size=factor.shape),
        index=factor.index,
        columns=factor.columns,
    )
    regime_mask = pd.Series(True, index=factor.index, dtype=bool)

    base_kwargs = {
        "close": close,
        "eligible": eligible,
        "benchmark_returns": bench,
        "directions": {"f1": 1},
        "existing_library": {"peer0": lib_peer},
        "style_controls": {"size": style},
        "regime_mask": regime_mask,
        "primary_horizon": 10,
        "entry_shift": 1,
        "buy_cost_bps": 5.0,
        "sell_cost_bps": 5.0,
        "fdr_method": "BY",
        "fdr_alpha": 0.05,
        "checkpoint_path": ckpt,
    }

    # First run populates v2 checkpoint
    r0 = audit_factor_stream(["f1"], lambda _: factor, **base_kwargs)
    assert r0.results["f1"].factor_name == "f1"

    # Confirm exact-match resume hits cache (audit_factor_admission NOT called)
    with patch(
        "factor_evaluation.admission.audit_factor_admission",
        side_effect=AssertionError("should have hit checkpoint cache"),
    ):
        r_hit = audit_factor_stream(["f1"], lambda _: factor, **base_kwargs)
    _assert_admission_equal(r_hit.results["f1"], r0.results["f1"])

    # Helper to verify a mutation causes a cache MISS (audit_factor_admission IS called)
    def _assert_cache_miss(mut_factor: pd.DataFrame, **overrides: object) -> None:
        kw = dict(base_kwargs)
        kw.update(overrides)
        calls = 0
        orig_fn = audit_factor_admission

        def _spy(*args: object, **kwargs: object) -> FactorAdmissionResult:
            nonlocal calls
            calls += 1
            return orig_fn(*args, **kwargs)  # type: ignore[arg-type]

        with patch("factor_evaluation.admission.audit_factor_admission", side_effect=_spy):
            audit_factor_stream(["f1"], lambda _: mut_factor, **kw)  # type: ignore[arg-type]
        assert calls == 1, f"Expected cache miss for overrides={list(overrides.keys())}"

    # 1. Single-cell factor value mutation (same name, shape, dates, columns)
    f_mut = factor.copy()
    f_mut.iloc[50, 3] += 0.25
    _assert_cache_miss(f_mut)

    # 2. Close price mutation
    c_mut = close.copy()
    c_mut.iloc[100, 5] *= 1.05
    _assert_cache_miss(factor, close=c_mut)

    # 3. Eligible mask mutation
    e_mut = eligible.copy()
    e_mut.iloc[40, 2] = False
    _assert_cache_miss(factor, eligible=e_mut)

    # 4. Transaction cost mutation
    _assert_cache_miss(factor, buy_cost_bps=25.0)

    # 5. Primary horizon mutation
    _assert_cache_miss(factor, primary_horizon=20)

    # 6. Existing library content mutation
    lib_mut = lib_peer.copy()
    lib_mut.iloc[10, 0] += 1.0
    _assert_cache_miss(factor, existing_library={"peer0": lib_mut})

    # 7. Regime mask mutation
    rm_mut = regime_mask.copy()
    rm_mut.iloc[:20] = False
    _assert_cache_miss(factor, regime_mask=rm_mut)

    # 8. Style control exposure mutation
    st_mut = style.copy()
    st_mut.iloc[15, 1] += 2.0
    _assert_cache_miss(factor, style_controls={"size": st_mut})

    # 9. Gate threshold mutation
    _assert_cache_miss(factor, min_icir=0.90)

    # 10. Multiple-testing config mutation
    _assert_cache_miss(factor, fdr_method="BH")
    _assert_cache_miss(factor, total_trials=100)

    # 11. Evaluation date range mutation
    _assert_cache_miss(
        factor.iloc[20:],
        close=close.iloc[20:],
        eligible=eligible.iloc[20:],
        benchmark_returns=bench.iloc[20:],
        existing_library={"peer0": lib_peer.iloc[20:]},
        style_controls={"size": style.iloc[20:]},
        regime_mask=regime_mask.iloc[20:],
    )


def test_legacy_checkpoint_lacking_identity_proof_is_refused_and_recomputed(tmp_path: Path) -> None:
    """Legacy v1 JSONL records without checkpoint_version/computation_fingerprint must NOT be silently reused."""
    factor, close, eligible, bench = _make_clean_alpha_panel(n_days=260, n_assets=24, seed=303)
    ckpt = tmp_path / "legacy_v1.jsonl"

    # Forge a v1-style checkpoint claiming direction=+1 was admitted even though we request direction=-1
    fake_v1 = FactorAdmissionResult(
        factor_name="alpha_leg",
        admitted=True,
        route="MAIN_POOL",
        gates=(AdmissionGateCheck("gate1_coverage", True, 1.0, 0.7, "ok"),),
        non_overlapping_icir=2.5,
        first_half_ic=0.1,
        second_half_ic=0.1,
        half_life_days=20.0,
        max_library_corr=0.0,
        lifecycle_state="ACTIVE",
        effective_direction=1,
        non_overlapping_pvalue=1e-6,
    )
    ckpt.write_text(json.dumps(fake_v1.to_dict(), allow_nan=False) + "\n", encoding="utf-8")

    with pytest.warns(UserWarning, match="legacy checkpoint"):
        res = audit_factor_stream(
            ["alpha_leg"],
            lambda _: factor,
            close,
            eligible=eligible,
            benchmark_returns=bench,
            directions={"alpha_leg": -1},
            checkpoint_path=ckpt,
        )
    assert res.results["alpha_leg"].admitted is False
    assert res.results["alpha_leg"].effective_direction == -1
    # Verify a v2 record was appended
    lines = [json.loads(ln) for ln in ckpt.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert lines[-1]["checkpoint_version"] == CHECKPOINT_SCHEMA_VERSION
    assert _deserialize_admission_result(lines[-1]).effective_direction == -1


def test_phase3_dedup_rejection_does_not_poison_phase1_checkpoint(tmp_path: Path) -> None:
    """P0-2: Factor B rejected in Phase 3 intra-batch dedup against A must NOT poison Phase-1 checkpoint when run solo."""
    f1, close, eligible, bench = _make_clean_alpha_panel(seed=404)
    f2 = f1.copy()
    store = {"a_first": f1, "b_dup": f2}
    ckpt = tmp_path / "no_poison.jsonl"

    # Run both: a_first wins dedup, b_dup is rejected in Phase 3
    s_both = audit_factor_stream(
        ["a_first", "b_dup"],
        lambda k: store[k],
        close,
        eligible=eligible,
        benchmark_returns=bench,
        directions={"a_first": 1, "b_dup": 1},
        checkpoint_path=ckpt,
        buy_cost_bps=5.0,
        sell_cost_bps=5.0,
    )
    assert s_both.main_pool == ("a_first",)
    assert "b_dup" in s_both.rejected

    # Now run b_dup alone on the SAME checkpoint: must be ADMITTED (not poisoned by Phase 3)
    s_solo = audit_factor_stream(
        ["b_dup"],
        lambda k: store[k],
        close,
        eligible=eligible,
        benchmark_returns=bench,
        directions={"b_dup": 1},
        checkpoint_path=ckpt,
        buy_cost_bps=5.0,
        sell_cost_bps=5.0,
    )
    assert s_solo.main_pool == ("b_dup",)
    assert s_solo.results["b_dup"].admitted is True


# =============================================================================
# PART B: 10 Mandatory Differential Paths (Section III)
# =============================================================================


def test_diff_path1_single_vs_single_element_batch_with_noncontiguous_regime_mask() -> None:
    """Path 1 & P0-3: Single-factor audit_factor_admission MUST match single-element audit_factor_batch even with non-contiguous regime_mask."""
    factor, close, eligible, bench = _make_clean_alpha_panel(n_days=340, n_assets=30, seed=505)
    # Non-contiguous regime mask (drops middle 40 days)
    rm = pd.Series(True, index=factor.index, dtype=bool)
    rm.iloc[120:160] = False

    single = audit_factor_admission(
        "f1",
        factor,
        close,
        eligible=eligible,
        benchmark_returns=bench,
        direction=1,
        regime_mask=rm,
        allow_regime_scoped=True,
        regime_label="split_window",
        buy_cost_bps=5.0,
        sell_cost_bps=5.0,
    )
    batch = audit_factor_batch(
        {"f1": factor},
        close,
        eligible=eligible,
        benchmark_returns=bench,
        directions={"f1": 1},
        regime_mask=rm,
        allow_regime_scoped=True,
        regime_label="split_window",
        buy_cost_bps=5.0,
        sell_cost_bps=5.0,
        fdr_alpha=None,
    )
    b1 = batch.results["f1"]
    assert single.admitted == b1.admitted
    assert single.route == b1.route
    assert math.isclose(single.top_group_cagr, b1.top_group_cagr, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(single.top_active_excess, b1.top_active_excess, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(single.non_overlapping_icir, b1.non_overlapping_icir, rel_tol=1e-12, abs_tol=1e-12)


def test_diff_paths_2_3_4_5_batch_stream_resume_interrupted_and_order_invariance(tmp_path: Path) -> None:
    """Paths 2, 3, 4, 5: batch == stream == checkpoint resume == interrupted resume == reversed input order."""
    f1, close, eligible, bench = _make_clean_alpha_panel(n_days=300, n_assets=30, seed=606)
    rng = np.random.default_rng(607)
    f_noise = pd.DataFrame(rng.normal(0.0, 1.0, size=f1.shape), index=f1.index, columns=f1.columns)
    f_dup = f1 * 1.0 + pd.DataFrame(rng.normal(0.0, 0.05, size=f1.shape), index=f1.index, columns=f1.columns)

    cands = {"alpha_a": f1, "noise_b": f_noise, "dup_c": f_dup}
    cands_rev = {"dup_c": f_dup, "noise_b": f_noise, "alpha_a": f1}
    dirs = {"alpha_a": 1, "noise_b": 1, "dup_c": 1}
    common = {
        "close": close,
        "eligible": eligible,
        "benchmark_returns": bench,
        "directions": dirs,
        "fdr_method": "BY",
        "fdr_alpha": 0.05,
        "buy_cost_bps": 5.0,
        "sell_cost_bps": 5.0,
    }

    # Path 2: Batch vs Stream
    b_res = audit_factor_batch(cands, **common)
    ckpt = tmp_path / "full.jsonl"
    s_res = audit_factor_stream(list(cands.keys()), lambda k: cands[k], checkpoint_path=ckpt, **common)

    # Path 3: Checkpoint Resume
    s_resume = audit_factor_stream(list(cands.keys()), lambda k: cands[k], checkpoint_path=ckpt, **common)

    # Path 4: Interrupted mid-stream (truncate checkpoint to first 1 line) then resume
    ckpt_interrupted = tmp_path / "interrupted.jsonl"
    first_line = ckpt.read_text(encoding="utf-8").splitlines()[0]
    ckpt_interrupted.write_text(first_line + "\n", encoding="utf-8")
    s_interrupted = audit_factor_stream(
        list(cands.keys()), lambda k: cands[k], checkpoint_path=ckpt_interrupted, **common
    )

    # Path 5: Reversed factor input order
    b_rev = audit_factor_batch(cands_rev, **common)
    s_rev = audit_factor_stream(list(cands_rev.keys()), lambda k: cands_rev[k], **common)

    for other in (s_res, s_resume, s_interrupted, b_rev, s_rev):
        assert other.main_pool == b_res.main_pool
        assert other.rejected == b_res.rejected
        assert list(other.summary["factor_name"]) == list(b_res.summary["factor_name"])
        for fname in cands:
            assert other.results[fname].admitted == b_res.results[fname].admitted
            assert other.results[fname].route == b_res.results[fname].route
            assert math.isclose(
                other.results[fname].non_overlapping_icir,
                b_res.results[fname].non_overlapping_icir,
                rel_tol=1e-12,
                abs_tol=1e-12,
            )


def test_diff_path6_column_permutation_invariance_and_unsorted_date_rejection() -> None:
    """Path 6: Column permutation leaves results invariant; unsorted dates fail fast with ValueError."""
    f1, close, eligible, bench = _make_clean_alpha_panel(n_days=280, n_assets=24, seed=707)
    perm_cols = list(reversed(f1.columns))

    r_orig = audit_factor_admission("f", f1, close, eligible=eligible, benchmark_returns=bench, direction=1, buy_cost_bps=5.0, sell_cost_bps=5.0)
    r_perm = audit_factor_admission(
        "f",
        f1[perm_cols],
        close[perm_cols],
        eligible=eligible[perm_cols],
        benchmark_returns=bench,
        direction=1,
        buy_cost_bps=5.0,
        sell_cost_bps=5.0,
    )
    assert r_orig.admitted == r_perm.admitted
    assert r_orig.route == r_perm.route
    assert math.isclose(r_orig.non_overlapping_icir, r_perm.non_overlapping_icir, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(r_orig.top_group_cagr, r_perm.top_group_cagr, rel_tol=1e-12, abs_tol=1e-12)

    # Unsorted dates must fail fast
    with pytest.raises(ValueError, match="strictly increasing"):
        audit_factor_admission("f", f1.iloc[::-1], close, eligible=eligible, direction=1)


def test_diff_path7_negated_factor_with_flipped_direction_invariance() -> None:
    """Path 7: (-factor, direction=-1) must match (+factor, direction=+1) across all statistical and portfolio gates."""
    f1, close, eligible, bench = _make_clean_alpha_panel(n_days=280, n_assets=24, seed=808)
    style = pd.DataFrame(
        np.random.default_rng(809).normal(0.0, 1.0, size=f1.shape),
        index=f1.index,
        columns=f1.columns,
    )
    r_pos = audit_factor_admission(
        "f", f1, close, eligible=eligible, benchmark_returns=bench, style_controls={"s": style},
        direction=1, buy_cost_bps=5.0, sell_cost_bps=5.0,
    )
    r_neg = audit_factor_admission(
        "f", -f1, close, eligible=eligible, benchmark_returns=bench, style_controls={"s": style},
        direction=-1, buy_cost_bps=5.0, sell_cost_bps=5.0,
    )
    assert r_pos.admitted == r_neg.admitted
    assert r_pos.route == r_neg.route
    assert r_pos.effective_direction == 1 and r_neg.effective_direction == -1
    assert math.isclose(r_pos.non_overlapping_icir, -r_neg.non_overlapping_icir, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(r_pos.non_overlapping_pvalue, r_neg.non_overlapping_pvalue, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(r_pos.half_life_days, r_neg.half_life_days, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(r_pos.top_group_cagr, r_neg.top_group_cagr, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(r_pos.top_active_excess, r_neg.top_active_excess, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(r_pos.quantile_monotonicity, r_neg.quantile_monotonicity, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(r_pos.neutralized_icir, r_neg.neutralized_icir, rel_tol=1e-12, abs_tol=1e-12)


def test_diff_path9_rank_preserving_float32_compaction_and_chunking() -> None:
    """Path 9 & P1-4: _compact_panel_frame must retain float64 when float32 would collapse distinct cross-sectional ranks."""
    dates = pd.date_range("2022-01-01", periods=5, freq="B")
    cols = ["A", "B", "C", "D"]
    # Wide spread [0, 2] but narrow local gap 1.0 vs 1.0 + 1e-8 that collides in float32
    df_narrow = pd.DataFrame(
        [[0.0, 1.0, 1.0 + 1e-8, 2.0]] * 5,
        index=dates,
        columns=cols,
        dtype=np.float64,
    )
    compacted = _compact_panel_frame(df_narrow)
    assert compacted.dtypes.iloc[0] == np.float64
    assert compacted.iloc[0, 1] != compacted.iloc[0, 2]

    # Normal well-separated values safely compact to float32
    df_normal = pd.DataFrame(
        [[0.0, 1.0, 2.0, 3.0]] * 5,
        index=dates,
        columns=cols,
        dtype=np.float64,
    )
    compacted_ok = _compact_panel_frame(df_normal)
    assert compacted_ok.dtypes.iloc[0] == np.float32


def test_diff_path10_manifest_export_reload_and_reconciliation(tmp_path: Path) -> None:
    """Path 10: Exported manifest reloaded from disk reconciles 1:1 with BatchAdmissionResult and detects tampering."""
    f1, close, eligible, bench = _make_clean_alpha_panel(n_days=300, n_assets=30, seed=909)
    batch = audit_factor_batch(
        {"alpha_m": f1},
        close,
        eligible=eligible,
        benchmark_returns=bench,
        directions={"alpha_m": 1},
        buy_cost_bps=5.0,
        sell_cost_bps=5.0,
        fdr_alpha=0.05,
    )
    out_path = tmp_path / "manifest.json"
    manifest = export_admitted_factors_manifest(batch, out_path, factor_compute_commit="abcde12", include_metrics=True)
    reloaded = json.loads(out_path.read_text(encoding="utf-8"))

    assert validate_factor_manifest(reloaded) == []
    assert reloaded["manifest_sha256"] == compute_manifest_sha256(reloaded)
    assert reloaded == manifest

    entry = reloaded["factors"]["alpha_m"]
    orig = batch.results["alpha_m"]
    assert entry["route"] == orig.route
    assert entry["direction"] == orig.effective_direction
    assert entry["gate6_pass"] is True
    assert math.isclose(entry["icir"], orig.non_overlapping_icir, rel_tol=1e-12, abs_tol=1e-12)

    # Tampering must be caught
    tampered = json.loads(out_path.read_text(encoding="utf-8"))
    tampered["factors"]["alpha_m"]["direction"] = -1
    assert any("tamper" in e for e in validate_factor_manifest(tampered))


# =============================================================================
# PART C: 9 Independent Numerical Verifications (Section IV, Zero Self-Ref)
# =============================================================================


def test_independent_numerical_spearman_and_newey_west_vs_scipy() -> None:
    """Independent verification #1 & #2: Spearman IC and Newey-West t/p vs scipy.stats."""
    rng = np.random.default_rng(1234)
    dates = pd.date_range("2021-01-01", periods=30, freq="B")
    assets = [f"S{i}" for i in range(15)]
    fac = pd.DataFrame(rng.normal(0.0, 1.0, size=(30, 15)), index=dates, columns=assets)
    # Inject ties
    fac.iloc[:, 0] = fac.iloc[:, 1]
    fwd = pd.DataFrame(rng.normal(0.001, 0.02, size=(30, 15)), index=dates, columns=assets)
    elig = pd.DataFrame(True, index=dates, columns=assets)

    res = evaluate(
        fac,
        forward_returns=fwd,
        eligible=elig,
        entry_shift=1,
        horizon=3,
        method="rank",
        min_observations=5,
        min_dates=10,
        groups=3,
        nw_lags=3,
    )
    # 1. Independent Spearman via scipy.stats.spearmanr
    ref_ics = []
    for t in range(30):
        r, _ = scipy_stats.spearmanr(fac.iloc[t].to_numpy(), fwd.iloc[t].to_numpy())
        ref_ics.append(float(r))
    np.testing.assert_allclose(res.daily["ic"].to_numpy(), ref_ics, rtol=1e-12, atol=1e-12)

    # 2. Independent Newey-West HAC formula + scipy.stats.t.sf
    x = np.asarray(ref_ics, dtype=np.float64)
    n = len(x)
    mu = float(np.mean(x))
    u = x - mu
    L = 3
    v_hac = float(np.dot(u, u) / n)
    for k in range(1, L + 1):
        v_hac += 2.0 * (1.0 - k / (L + 1.0)) * float(np.dot(u[k:], u[:-k]) / n)
    ref_t = mu / math.sqrt(v_hac / n)
    ref_p = float(2.0 * scipy_stats.t.sf(abs(ref_t), df=n - 1))

    assert math.isclose(res.summary.nw_t, ref_t, rel_tol=1e-10, abs_tol=1e-10)
    assert math.isclose(res.summary.nw_p, ref_p, rel_tol=1e-10, abs_tol=1e-10)


def test_independent_numerical_forward_return_and_non_overlapping() -> None:
    """Independent verification #3 & #4: Forward returns (incl. suspension & delisting) and non-overlapping ICIR."""
    dates = pd.date_range("2022-01-03", periods=7, freq="B")
    # S0: clean; S1: internal suspension on day 3 (NaN -> ffill 110); S2: permanent delist on day 4 (0.0 -> -1.0)
    px = pd.DataFrame(
        {
            "S0": [100.0, 110.0, 121.0, 133.1, 146.41, 161.051, 177.1561],
            "S1": [100.0, 110.0, np.nan, 121.0, 133.1, 146.41, 161.051],
            "S2": [100.0, 110.0, 121.0, 0.0, 0.0, np.nan, np.nan],
        },
        index=dates,
    )
    fwd = _compute_forward_returns_panel(px, entry_shift=1, horizon=2)
    # For t=0, entry is t+1=1 (px=110), exit is t+3=3:
    # S0: 133.1 / 110 - 1 = 0.21
    # S1: 121.0 / 110 - 1 = 0.10
    # S2: 0.0 / 110 - 1 = -1.0
    assert math.isclose(fwd.loc[dates[0], "S0"], 0.21, rel_tol=1e-12)
    assert math.isclose(fwd.loc[dates[0], "S1"], 0.10, rel_tol=1e-12)
    assert math.isclose(fwd.loc[dates[0], "S2"], -1.0, rel_tol=1e-12)

    # Independent non-overlapping phase-averaged ICIR & Student-t p-value
    ic_vals = np.array([0.05, 0.03, 0.06, 0.02, 0.07, 0.04, 0.08, 0.05, 0.09, 0.06, 0.04, 0.07])
    idx = pd.date_range("2022-01-03", periods=len(ic_vals), freq="B")
    s_ic = pd.Series(ic_vals, index=idx)
    med_icir, med_h1, med_h2, med_t, p_val, med_n, _ = _phase_averaged_non_overlapping_stats_full(
        s_ic, horizon=2, calendar_index=idx, use_student_t=True
    )
    # Reference phase 0 (even indices) & phase 1 (odd indices)
    ref_icirs, ref_ts = [], []
    for ph in (0, 1):
        sub = ic_vals[ph::2]
        mu, sd = float(np.mean(sub)), float(np.std(sub, ddof=1))
        ref_icirs.append((mu / sd) * math.sqrt(252.0 / 2.0))
        ref_ts.append((mu / sd) * math.sqrt(len(sub)))
    ref_med_icir = float(np.median(ref_icirs))
    ref_med_t = float(np.median(ref_ts))
    ref_p = float(2.0 * scipy_stats.t.sf(abs(ref_med_t), df=6 - 1))
    assert med_n == 6
    assert math.isclose(med_icir, ref_med_icir, rel_tol=1e-12)
    assert math.isclose(med_t, ref_med_t, rel_tol=1e-12)
    assert math.isclose(p_val, ref_p, rel_tol=1e-10)


def test_independent_numerical_bh_by_fdr() -> None:
    """Independent verification #5: BH and BY FDR adjusted p-values with total_trials > m and None placeholders."""
    pvals: dict[str, float | None] = {"h1": 0.005, "h2": 0.02, "h3": 0.04, "h4": None}
    m_eff = 10

    for method in ("BH", "BY"):
        df = adjust_pvalues(pvals, method=method, total_trials=m_eff)
        # Independent step-up formula
        raw = [0.005, 0.02, 0.04, 1.0]
        c_m = sum(1.0 / k for k in range(1, m_eff + 1)) if method == "BY" else 1.0
        q_raw = [min(1.0, m_eff * c_m * p / (i + 1)) for i, p in enumerate(raw)]
        # Step-up monotonicity from right to left
        for i in range(len(q_raw) - 2, -1, -1):
            q_raw[i] = min(q_raw[i], q_raw[i + 1])
        np.testing.assert_allclose(df["adjusted_p"].to_numpy(), q_raw, rtol=1e-12, atol=1e-12)


def test_independent_numerical_nav_costs_mdd_and_turnover() -> None:
    """Independent verification #6, #7, #8: Group NAV with asymmetric costs, max drawdown, and turnover."""
    dates = pd.date_range("2022-01-03", periods=4, freq="B")
    # 2 assets, 2 groups -> group 2 holds B on day 0, switches to A on day 2
    fac = pd.DataFrame({"A": [1.0, 1.0, 2.0, 2.0], "B": [2.0, 2.0, 1.0, 1.0]}, index=dates)
    rets = pd.DataFrame({"A": [0.0, 0.0, 0.0, -0.20], "B": [0.0, 0.10, -0.10, 0.0]}, index=dates)
    elig = pd.DataFrame(True, index=dates, columns=["A", "B"])
    bench = pd.Series(0.0, index=dates)

    b = 0.001  # 10 bps buy
    c = 0.002  # 20 bps sell
    pf = factor_portfolios(
        fac,
        asset_returns=rets,
        eligible=elig,
        decision_dates=pd.DatetimeIndex([dates[0], dates[2]]),
        entry_shift=0,
        groups=2,
        min_members=1,
        direction="high",
        benchmark_returns=bench,
        buy_cost_bps=10.0,
        sell_cost_bps=20.0,
    )
    # Hand calculation for Group 2 (long high):
    # Day 0: buy B from cash 1.0 -> Z0 = 1 / (1 + b)
    z0 = 1.0 / (1.0 + b)
    # Day 1: B rises +10% -> V1 = z0 * 1.10
    v1 = z0 * 1.10
    # Day 2: B falls -10% -> pre-trade V2 = v1 * 0.90; full swap B -> A:
    # Z2 + b*Z2 + c*V2 = V2  => Z2 = V2 * (1 - c) / (1 + b)
    v2_pre = v1 * 0.90
    z2 = v2_pre * (1.0 - c) / (1.0 + b)
    # Day 3: A falls -20% -> V3 = z2 * 0.80
    v3 = z2 * 0.80

    g2 = pf.groups.xs(2, level="group")
    np.testing.assert_allclose(g2["net_nav"].to_numpy(), [z0, v1, z2, v3], rtol=1e-12, atol=1e-12)

    # Independent Max Drawdown (including initial NAV = 1.0 before Day 0 fee)
    nav_full = np.array([1.0, z0, v1, z2, v3])
    peaks = np.maximum.accumulate(nav_full)
    ref_mdd = float(np.min(nav_full / peaks - 1.0))

    summ = summarize_portfolios(pf, periods_per_year=252, risk_free_annual=0.0, min_periods=2)
    ext = summarize_portfolios_extended(pf, periods_per_year=252, risk_free_annual=0.0, min_periods=2)
    assert math.isclose(summ.loc[2, "max_drawdown"], ref_mdd, rel_tol=1e-12)

    # Independent Turnover:
    # Day 0: buy z0 / V0(1.0) -> traded_ratio = z0
    # Day 2: sell v2_pre + buy z2 -> traded_ratio = (v2_pre + z2) / v2_pre
    ref_traded_sum = z0 + (v2_pre + z2) / v2_pre
    assert math.isclose(summ.loc[2, "traded_ratio_sum"], ref_traded_sum, rel_tol=1e-12)
    assert math.isclose(ext.loc[2, "annualized_turnover"], ref_traded_sum * (252.0 / 3.0), rel_tol=1e-12)


def test_independent_numerical_fwl_neutralization_and_missing_exposure_fail_closed() -> None:
    """Independent verification #9 & P1-5: FWL neutralization matches full one-hot OLS to 1e-12; missing exposure fails closed."""
    rng = np.random.default_rng(2026)
    dates = pd.date_range("2022-01-03", periods=10, freq="B")
    assets = [f"A{i}" for i in range(25)]
    fac = pd.DataFrame(rng.normal(0.0, 1.0, size=(10, 25)), index=dates, columns=assets)
    size = pd.DataFrame(rng.normal(0.0, 1.0, size=(10, 25)), index=dates, columns=assets)
    ind_labels = np.array(["TECH", "FIN", "HLTH", "CONS", "IND"])
    ind = pd.DataFrame(
        np.tile(ind_labels, (10, 5)),
        index=dates,
        columns=assets,
    )
    elig = pd.DataFrame(True, index=dates, columns=assets)

    # Linear (robust_rank=False, include_nonlinear_styles=False) FWL neutralization vs direct full one-hot OLS
    fwl_res = _neutralize_for_gate7(
        fac, elig, style_controls={"size": size}, industry=ind,
        min_cross_section=10, robust_rank=False, include_nonlinear_styles=False,
    )
    for t in range(10):
        y = fac.iloc[t].to_numpy(dtype=np.float64)
        s = size.iloc[t].to_numpy(dtype=np.float64)
        dummies = pd.get_dummies(ind.iloc[t], dtype=np.float64).to_numpy()
        X = np.column_stack([dummies, s])
        coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        ref_resid = y - X @ coef
        np.testing.assert_allclose(fwl_res.iloc[t].to_numpy(), ref_resid, rtol=1e-11, atol=1e-11)

    # P1-5: neutralization_audit must fail closed if any exposure has NaN residual corr (missing evidence)
    nan_exp = pd.DataFrame(np.nan, index=dates, columns=assets)
    aud = neutralization_audit(
        fac, fwl_res, exposures={"size": size, "missing_style": nan_exp}, eligible=elig
    )
    assert math.isnan(aud.exposure_corrs_after["missing_style"])
    assert aud.passes is False


# =============================================================================
# PART D: Gate Edge-Case & Adversarial Guards (Section II)
# =============================================================================


def test_p1_batch_total_trials_validates_upfront_and_regime_scoped_signed_tstat() -> None:
    """P1-3: audit_factor_batch validates total_trials < len(candidates) upfront; P1-2: regime_scoped uses signed t-stat."""
    f1, close, eligible, bench = _make_clean_alpha_panel(n_days=260, n_assets=24, seed=1010)
    with pytest.raises(ValueError, match="total_trials"):
        audit_factor_batch(
            {"f1": f1, "f2": -f1},
            close,
            eligible=eligible,
            total_trials=1,
        )

    # Opposite direction under allow_regime_scoped must fail closed
    res_neg = audit_factor_admission(
        "f_neg_regime",
        f1,
        close,
        eligible=eligible,
        benchmark_returns=bench,
        direction=-1,
        allow_regime_scoped=True,
        regime_mask=pd.Series(True, index=f1.index, dtype=bool),
        regime_label="full",
    )
    assert res_neg.admitted is False
    assert res_neg.route == "REJECT"


def test_checkpoint_uses_effective_asset_returns(tmp_path: Path) -> None:
    factor, close, eligible, bench = _make_clean_alpha_panel(seed=101)
    path = tmp_path / "returns.jsonl"

    def run(returns: pd.DataFrame | None, checkpoint: Path | None):
        return audit_factor_stream(
            ["alpha1"], lambda _: factor, close, eligible=eligible,
            benchmark_returns=bench, directions={"alpha1": 1},
            checkpoint_path=checkpoint, precomputed_asset_returns=returns,
            buy_cost_bps=5.0, sell_cost_bps=5.0,
        ).results["alpha1"]

    assert run(None, path).admitted
    alternate = close * 0.0
    fresh = run(alternate, None)
    resumed = run(alternate, path)
    assert not fresh.admitted
    assert resumed.route == fresh.route
    assert resumed.top_active_excess == fresh.top_active_excess
    assert run(None, path).admitted
