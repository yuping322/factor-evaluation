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
