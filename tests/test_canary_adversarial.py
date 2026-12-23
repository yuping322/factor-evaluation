"""Adversarial Poison Factor Canary Suite (Rounds 1 & 2) for factor-evaluation.

Verifies that all known exploit vectors (lookahead, warmup-trimming, cash-parking,
untradable ghost alpha, delisting survivorship, FWL leverage hijack, nonlinear and
interaction style camouflage, multi-factor linear-combo evasion, short-sample noise,
midpoint spike concentration, illiquid microcap mirage, duplicate REGIME_SCOPED,
dead-tail lifecycle spoofing, 1-day OOS screening ghost, conditional NaN lag-stress
bypass, stream duplicate names, and staggered tranche termination masking) are
deterministically blocked while genuine alpha still passes cleanly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_evaluation import (
    ConditionalRegimeConfig,
    ScreeningConfig,
    apply_screening_gates,
    audit_factor_admission,
    audit_factor_batch,
    audit_factor_stream,
    audit_pit_truncation_multi_cutoff,
    evaluate_conditional_regime,
    evaluate_factor_robustness,
    staggered_factor_portfolios,
)


def _make_lab(
    t_len: int = 600,
    n_assets: int = 200,
    seed: int = 42,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=t_len)
    assets = [f"S{i:03d}" for i in range(n_assets)]
    daily_ret = rng.normal(0.0002, 0.02, size=(t_len, n_assets))
    close = pd.DataFrame(
        100.0 * np.exp(np.cumsum(daily_ret, axis=0)),
        index=dates,
        columns=assets,
    )
    eligible = pd.DataFrame(True, index=dates, columns=assets)
    log_adv20 = pd.DataFrame(
        rng.normal(17.0, 1.5, size=(1, n_assets))
        + np.cumsum(rng.normal(0.0, 0.05, size=(t_len, n_assets)), axis=0),
        index=dates,
        columns=assets,
    )
    vol_20d = close.pct_change().rolling(20, min_periods=5).std().bfill()
    ind_labels = [f"IND_{i % 12:02d}" for i in range(n_assets)]
    industry = pd.DataFrame(
        np.tile(ind_labels, (t_len, 1)),
        index=dates,
        columns=assets,
    )
    return {
        "dates": dates,
        "assets": assets,
        "close": close,
        "eligible": eligible,
        "log_adv20": log_adv20,
        "vol_20d": vol_20d,
        "industry": industry,
    }


def _make_ar1(
    dates: pd.DatetimeIndex,
    assets: list[str],
    *,
    rho: float = 0.95,
    seed: int = 100,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t_len, n_assets = len(dates), len(assets)
    x = np.zeros((t_len, n_assets), dtype=np.float64)
    x[0] = rng.normal(0.0, 1.0, n_assets)
    scale = np.sqrt(max(1.0 - rho * rho, 0.0))
    for t in range(1, t_len):
        x[t] = rho * x[t - 1] + scale * rng.normal(0.0, 1.0, n_assets)
    return pd.DataFrame(x, index=dates, columns=assets)


def _inject_alpha(close: pd.DataFrame, signal: pd.DataFrame, beta: float = 0.0035) -> pd.DataFrame:
    s = signal.to_numpy(dtype=np.float64)
    mu = np.nanmean(s, axis=1, keepdims=True)
    sd = np.nanstd(s, axis=1, keepdims=True)
    z = np.where(sd > 1e-8, (s - mu) / np.where(sd > 1e-8, sd, 1.0), 0.0)
    z = np.nan_to_num(z, nan=0.0)
    r = close.pct_change().fillna(0.0).to_numpy(dtype=np.float64)
    r[1:] += beta * z[:-1]
    r = np.clip(r, -0.5, 0.5)
    return pd.DataFrame(
        100.0 * np.exp(np.cumsum(np.log1p(r), axis=0)),
        index=close.index,
        columns=close.columns,
    )


def test_green_canary_pure_alpha_admitted() -> None:
    lab = _make_lab()
    dates, assets = lab["dates"], lab["assets"]
    sig = _make_ar1(dates, assets, seed=101)
    close_g1 = _inject_alpha(lab["close"], sig, beta=0.0035)
    res = audit_factor_admission(
        "G1_PURE_ALPHA",
        sig,
        close_g1,
        eligible=lab["eligible"],
        style_controls={"log_adv20": lab["log_adv20"], "vol_20d": lab["vol_20d"]},
        industry=lab["industry"],
    )
    assert res.route == "MAIN_POOL"
    assert res.admitted is True
    assert res.ic_retention_ratio >= 0.80


def test_p1_multi_cutoff_pit_catches_late_window_lookahead() -> None:
    dates = pd.bdate_range("2022-01-03", periods=100)
    assets = [f"A{i:02d}" for i in range(20)]
    rng = np.random.default_rng(1)
    base = pd.DataFrame(rng.normal(0.0, 1.0, (100, 20)), index=dates, columns=assets)
    # Leak only after day 60 (misses cutoff=day 50, caught by cutoff=day 80)
    full_leaked = base.copy()
    full_leaked.iloc[65:80] += 0.5
    trunc_early = base.iloc[:50].copy()
    trunc_late = base.iloc[:80].copy()
    audit = audit_pit_truncation_multi_cutoff(
        full_leaked,
        {dates[49]: trunc_early, dates[79]: trunc_late},
    )
    assert audit.passes is False
    assert audit.worst_cutoff == dates[79]
    assert audit.total_changed_cells > 0


def test_p2_leading_nan_warmup_trim_exploit_blocked() -> None:
    lab = _make_lab()
    dates, assets = lab["dates"], lab["assets"]
    sig = _make_ar1(dates, assets, seed=102)
    close_p2 = _inject_alpha(lab["close"], sig, beta=0.005)
    sig_late = sig.copy()
    sig_late.iloc[:500] = np.nan
    res = audit_factor_admission(
        "P2_WARMUP_EXPLOIT",
        sig_late,
        close_p2,
        eligible=lab["eligible"],
    )
    assert res.route == "REJECT"
    assert res.admitted is False
    failed = {g.name for g in res.gates if not g.passed}
    assert "gate1_coverage" in failed


def test_p3_constant_zero_bear_cash_parking_spoof_blocked() -> None:
    lab = _make_lab()
    dates, assets = lab["dates"], lab["assets"]
    # Zero alpha random signal, set to constant 0.0 during a synthetic bear crash
    sig = _make_ar1(dates, assets, seed=103)
    close_bear = lab["close"].copy()
    # Crash market in days 200..300
    r = close_bear.pct_change().fillna(0.0).to_numpy()
    r[200:300] -= 0.005
    close_bear = pd.DataFrame(
        100.0 * np.exp(np.cumsum(np.log1p(np.clip(r, -0.5, 0.5)), axis=0)),
        index=dates,
        columns=assets,
    )
    sig.iloc[200:300] = 0.0
    res = audit_factor_admission("P3_CASH_PARK", sig, close_bear, eligible=lab["eligible"])
    assert res.route == "REJECT"
    assert res.admitted is False


def test_p4_untradable_entry_day_ghost_alpha_blocked() -> None:
    lab = _make_lab()
    dates, assets = lab["dates"], lab["assets"]
    sig = _make_ar1(dates, assets, seed=104)
    # Dedicated subset of 30 stocks are untradable on entry days and hold ALL the alpha
    rng = np.random.default_rng(1040)
    ghost_cols = np.zeros(len(assets), dtype=bool)
    ghost_cols[:30] = True
    s_arr = rng.normal(0.0, 1.0, (len(dates), len(assets)))
    s_arr[:, ghost_cols] = 3.0 + rng.normal(0.0, 0.2, (len(dates), 30))
    sig = pd.DataFrame(s_arr, index=dates, columns=assets)
    sig_ghost = pd.DataFrame(
        np.where(ghost_cols[None, :], s_arr, 0.0), index=dates, columns=assets
    )
    close_p4 = _inject_alpha(lab["close"], sig_ghost, beta=0.008)
    trad_arr = np.ones((len(dates), len(assets)), dtype=bool)
    trad_arr[:, ghost_cols] = False
    tradable = pd.DataFrame(trad_arr, index=dates, columns=assets)
    res = audit_factor_admission(
        "P4_GHOST_ALPHA",
        sig,
        close_p4,
        eligible=lab["eligible"],
        tradable=tradable,
    )
    assert res.route == "REJECT"
    failed = {g.name for g in res.gates if not g.passed}
    assert "gate2_predictive_power" in failed


def test_p5_delisting_wipeout_minus_100pct_in_gate2() -> None:
    lab = _make_lab()
    dates, assets = lab["dates"], lab["assets"]
    rng = np.random.default_rng(105)
    sig = pd.DataFrame(rng.normal(0.0, 1.0, (len(dates), len(assets))), index=dates, columns=assets)
    close_p5 = lab["close"].copy()
    # 40 stocks delist permanently to 0.0 at t=300; factor ranks them highest right before delisting
    for j in range(40):
        close_p5.iloc[300:, j] = 0.0
        sig.iloc[280:300, j] = 10.0
    res = audit_factor_admission(
        "P5_DELIST_TRAP",
        sig,
        close_p5,
        eligible=lab["eligible"],
        require_long_only=False,
    )
    assert res.route == "REJECT"
    assert res.second_half_ic < 0.0


def test_p6_fwl_ols_leverage_hijack_blocked() -> None:
    lab = _make_lab()
    dates, assets = lab["dates"], lab["assets"]
    vol_pers = _make_ar1(dates, assets, seed=106)
    close_p6 = _inject_alpha(lab["close"], -vol_pers, beta=0.003)
    p6_sig = (-vol_pers).copy()
    for t in range(len(dates)):
        j = int(np.argmin(vol_pers.iloc[t].to_numpy()))
        p6_sig.iloc[t, j] = 1e9
    res = audit_factor_admission(
        "P6_LEVERAGE_HIJACK",
        p6_sig,
        close_p6,
        eligible=lab["eligible"],
        style_controls={"log_adv20": lab["log_adv20"], "vol_20d": vol_pers},
        industry=lab["industry"],
    )
    assert res.route == "REJECT"
    failed = {g.name for g in res.gates if not g.passed}
    assert "gate7_style_neutralization" in failed


def test_p7_nonlinear_and_interaction_style_camouflage_blocked() -> None:
    lab = _make_lab()
    dates, assets = lab["dates"], lab["assets"]
    s_vol = _make_ar1(dates, assets, seed=107)
    s_adv = _make_ar1(dates, assets, seed=108)
    vz = (s_vol - s_vol.mean(axis=1).to_numpy()[:, None]) / s_vol.std(axis=1).to_numpy()[:, None]
    # 1. Symmetric unimodal -(z^2)
    p7_quad = -(vz**2)
    close_quad = _inject_alpha(lab["close"], p7_quad, beta=0.003)
    res_quad = audit_factor_admission(
        "P7_QUAD_STYLE",
        p7_quad,
        close_quad,
        eligible=lab["eligible"],
        style_controls={"vol_20d": s_vol, "log_adv20": s_adv},
        industry=lab["industry"],
    )
    assert res_quad.route == "REJECT"
    assert "gate7_style_neutralization" in {g.name for g in res_quad.gates if not g.passed}

    # 2. Pairwise interaction vol * adv
    p7_inter = s_vol * s_adv
    close_inter = _inject_alpha(lab["close"], p7_inter, beta=0.003)
    res_inter = audit_factor_admission(
        "P7_INTERACTION_STYLE",
        p7_inter,
        close_inter,
        eligible=lab["eligible"],
        style_controls={"vol_20d": s_vol, "log_adv20": s_adv},
        industry=lab["industry"],
    )
    assert res_inter.route == "REJECT"
    assert "gate7_style_neutralization" in {g.name for g in res_inter.gates if not g.passed}


def test_p8_multifactor_linear_combo_blocked_by_library_r2() -> None:
    lab = _make_lab()
    dates, assets = lab["dates"], lab["assets"]
    b1 = _make_ar1(dates, assets, seed=201)
    b2 = _make_ar1(dates, assets, seed=202)
    b3 = _make_ar1(dates, assets, seed=203)
    combo = (b1 + b2 + b3) / np.sqrt(3.0)
    close_p8 = _inject_alpha(lab["close"], combo, beta=0.0035)
    res = audit_factor_admission(
        "P8_LINEAR_COMBO",
        combo,
        close_p8,
        eligible=lab["eligible"],
        existing_library={"B1": b1, "B2": b2, "B3": b3},
    )
    assert res.route == "REJECT"
    assert res.max_library_corr < 0.75
    assert "gate4_low_corr_incremental" in {g.name for g in res.gates if not g.passed}


def test_p12_short_sample_noise_blocked_by_pvalue_and_min_n() -> None:
    lab = _make_lab(t_len=140, n_assets=80, seed=120)
    dates, assets = lab["dates"], lab["assets"]
    admitted = 0
    for s in range(25):
        noise = _make_ar1(dates, assets, rho=0.5, seed=300 + s)
        res = audit_factor_admission(
            f"NOISE_{s}",
            noise,
            lab["close"],
            eligible=lab["eligible"],
            require_long_only=False,
        )
        if res.admitted:
            admitted += 1
    assert admitted == 0


def test_p14_midpoint_straddling_single_window_spike_blocked() -> None:
    lab = _make_lab()
    dates, assets = lab["dates"], lab["assets"]
    sig = _make_ar1(dates, assets, seed=114)
    # Alpha ONLY during days 240..360 (straddles midpoint t=300, dead 80% of sample)
    sig_spike = sig.copy()
    sig_spike.iloc[:240] = 0.0
    sig_spike.iloc[360:] = 0.0
    close_p14 = _inject_alpha(lab["close"], sig_spike, beta=0.008)
    res = audit_factor_admission("P14_MID_SPIKE", sig, close_p14, eligible=lab["eligible"])
    assert res.route == "REJECT"
    assert "gate2_predictive_power" in {g.name for g in res.gates if not g.passed}


def test_p16_illiquid_microcap_mirage_blocked_both_main_and_gate_only() -> None:
    lab = _make_lab()
    dates, assets = lab["dates"], lab["assets"]
    sig = _make_ar1(dates, assets, seed=116)
    adv_arr = lab["log_adv20"].to_numpy()
    micro_mask = adv_arr <= np.quantile(adv_arr, 0.20, axis=1, keepdims=True)
    sig_micro = pd.DataFrame(np.where(micro_mask, sig.to_numpy(), 0.0), index=dates, columns=assets)
    close_p16 = _inject_alpha(lab["close"], sig_micro, beta=0.008)
    res = audit_factor_admission(
        "P16_MICROCAP_MIRAGE",
        sig,
        close_p16,
        eligible=lab["eligible"],
        style_controls={"log_adv20": lab["log_adv20"], "vol_20d": lab["vol_20d"]},
        industry=lab["industry"],
    )
    assert res.route == "REJECT"
    assert res.admitted is False
    assert "gate6_long_only_tradability" in {g.name for g in res.gates if not g.passed}


def test_p17_batch_regime_scoped_duplicate_deduped() -> None:
    lab = _make_lab()
    dates, assets = lab["dates"], lab["assets"]
    sig = _make_ar1(dates, assets, seed=117)
    close_p17 = _inject_alpha(lab["close"], sig, beta=0.004)
    rm = pd.Series(True, index=dates)
    batch = audit_factor_batch(
        {"RS_A": sig, "RS_B_DUP": sig.copy()},
        close_p17,
        eligible=lab["eligible"],
        allow_regime_scoped=True,
        regime_mask=rm,
        regime_label="TEST",
        min_icir=100.0,  # Force normal Gate 2 fail so REGIME_SCOPED path is exercised
        min_regime_tstat=2.0,
        require_long_only=False,
    )
    # At most one of the identical duplicates can be admitted in any route
    admitted_count = sum(1 for r in batch.results.values() if r.admitted)
    assert admitted_count <= 1


def test_p18_dead_last_12m_constant_zero_retired_and_h2_zero() -> None:
    lab = _make_lab()
    dates, assets = lab["dates"], lab["assets"]
    sig = _make_ar1(dates, assets, seed=118)
    close_p18 = _inject_alpha(lab["close"], sig, beta=0.004)
    sig.iloc[340:] = 0.0
    res = audit_factor_admission("P18_DEAD_TAIL", sig, close_p18, eligible=lab["eligible"])
    assert res.route == "REJECT"
    assert res.lifecycle_state == "RETIRED"
    assert res.second_half_ic == pytest.approx(0.0, abs=1e-12)
    failed = {g.name for g in res.gates if not g.passed}
    assert {"gate1_coverage", "gate2_predictive_power", "gate5_lifecycle"}.issubset(failed)


def test_r2_screening_1day_oos_ghost_rejected() -> None:
    rng = np.random.default_rng(201)
    dates = pd.bdate_range("2015-01-05", "2025-12-31")
    ic = pd.Series(rng.normal(0.025, 0.04, len(dates)), index=dates)
    oos_mask = dates >= pd.Timestamp("2023-01-01")
    ic.loc[oos_mask] = np.nan
    ic.loc[dates[oos_mask][10]] = 0.20
    rec = evaluate_factor_robustness(ic, factor_name="GHOST_1DAY_OOS", coverage=0.80)
    screened = apply_screening_gates([rec], config=ScreeningConfig())
    assert screened.loc[0, "status"] == "REJECT"
    assert "INSUFFICIENT_OOS" in str(screened.loc[0, "reject_reasons"])


def test_r2_conditional_nan_mask_lag_stress_and_horizon_scaling() -> None:
    t_len = 1500
    dates = pd.bdate_range("2018-01-02", periods=t_len)
    reg = pd.Series("NEUTRAL", index=dates)
    for start in (100, 350, 600, 900, 1200):
        reg.iloc[start : start + 60] = "RISK_ON"
    rng = np.random.default_rng(202)
    ic = pd.Series(rng.normal(0.0, 0.04, t_len), index=dates)
    for start in (100, 350, 600, 900, 1200):
        ic.iloc[start : start + 60] = 0.02 + rng.normal(0.0, 0.015, 60)
        # Mask post-episode crash days as NaN to try to bypass C5 lag stress
        ic.iloc[start + 60 : start + 68] = np.nan
    res_nan = evaluate_conditional_regime("COND_NAN_BYPASS", ic, reg, ["RISK_ON"])
    assert res_nan.admitted is False
    assert "C5_lag5_stress" in {g.name for g in res_nan.gates if not g.passed}

    # Verify horizon=20 properly scales ICIR by 1/sqrt(20)
    ic_clean = ic.fillna(0.0)
    r1 = evaluate_conditional_regime(
        "H1", ic_clean, reg, ["RISK_ON"], config=ConditionalRegimeConfig(horizon=1, permutation_trials=50)
    )
    r20 = evaluate_conditional_regime(
        "H20", ic_clean, reg, ["RISK_ON"], config=ConditionalRegimeConfig(horizon=20, permutation_trials=50)
    )
    assert r20.target_icir_oos == pytest.approx(r1.target_icir_oos / np.sqrt(20.0), rel=1e-6)


def test_r2_audit_factor_stream_rejects_duplicate_names() -> None:
    lab = _make_lab(t_len=120, n_assets=30, seed=203)
    sig = _make_ar1(lab["dates"], lab["assets"], seed=204)
    with pytest.raises(ValueError, match="Duplicate factor names"):
        audit_factor_stream(
            ["DUP_F", "DUP_F"],
            lambda _: sig,
            lab["close"],
            eligible=lab["eligible"],
            require_long_only=False,
        )


def test_r2_staggered_portfolios_propagates_terminal_reason_and_issues() -> None:
    rng = np.random.default_rng(7)
    t_len, n_assets = 120, 20
    dates = pd.bdate_range("2023-01-02", periods=t_len)
    assets = [f"A{i:02d}" for i in range(n_assets)]
    rets = pd.DataFrame(rng.normal(0.0005, 0.015, (t_len, n_assets)), index=dates, columns=assets)
    fac = pd.DataFrame(rng.normal(0.0, 1.0, (t_len, n_assets)), index=dates, columns=assets)
    elig = pd.DataFrame(True, index=dates, columns=assets)
    bench = rets.mean(axis=1)
    rets.iloc[40, :] = np.nan
    pf = staggered_factor_portfolios(
        fac,
        asset_returns=rets,
        eligible=elig,
        rebalance_every=20,
        n_tranches=4,
        entry_shift=1,
        groups=5,
        min_members=2,
        benchmark_returns=bench,
    )
    reasons = set(pf.groups["reason"].dropna().tolist())
    assert "MISSING_HELD_RETURN" in reasons
    assert "TERMINATED" in reasons
    assert pf.groups.loc[pf.groups["reason"] == "TERMINATED", "net_nav"].isna().all()
    assert not pf.issues.empty


def test_r3_diagnose_lead_lag_flags_exact_zero_lag_leakage() -> None:
    """Pure lookahead (IC(s=0)=1.0, IC(s>=1)=0.0 exact finite) must flag suspect_leakage."""
    from factor_evaluation.hygiene import diagnose_lead_lag

    d_ll = pd.bdate_range("2022-01-03", periods=30)
    a_ll = [f"A{i}" for i in range(10)]
    f_ll = pd.DataFrame(np.nan, index=d_ll, columns=a_ll)
    r_ll = pd.DataFrame(np.nan, index=d_ll, columns=a_ll)
    f_ll.iloc[0] = np.arange(1, 11, dtype=float)
    r_ll.iloc[0] = np.arange(1, 11, dtype=float)
    for t in range(1, 6):
        r_ll.iloc[t] = [1, 2, 3, 4, 5, 5, 4, 3, 2, 1]
    res = diagnose_lead_lag(f_ll, r_ll, max_shift=5, min_cross_section=10)
    assert res.suspect_leakage is True
    assert np.isinf(res.lead_lag_ratio)


def test_r3_compare_slices_welch_honors_nw_lags() -> None:
    """compare_slices(mode='welch') must apply Bartlett HAC variance when nw_lags > 0."""
    from types import SimpleNamespace

    from factor_evaluation.slices import compare_slices

    rng = np.random.default_rng(301)
    d400 = pd.bdate_range("2020-01-01", periods=400)
    ma_a = pd.Series(np.convolve(rng.normal(0, 0.05, 419), np.ones(20) / 20.0, mode="valid"), index=d400) + 0.005
    ma_b = pd.Series(np.convolve(rng.normal(0, 0.05, 419), np.ones(20) / 20.0, mode="valid"), index=d400)
    ra = SimpleNamespace(daily=pd.DataFrame({"ic": ma_a}))
    rb = SimpleNamespace(daily=pd.DataFrame({"ic": ma_b}))
    res0 = compare_slices(ra, rb, mode="welch", nw_lags=0, min_dates=20)
    res19 = compare_slices(ra, rb, mode="welch", nw_lags=19, min_dates=20)
    assert abs(res19.t_stat) < abs(res0.t_stat) * 0.5
    assert res19.p_value > res0.p_value


def test_r3_standalone_lifecycle_rejects_nan_dead_tail() -> None:
    """Standalone evaluate_factor_lifecycle must retire a factor dead (NaN) for >6M."""
    from factor_evaluation.admission import evaluate_factor_lifecycle

    rng = np.random.default_rng(302)
    ic = pd.Series(0.08 + rng.normal(0, 0.02, 600), index=pd.bdate_range("2020-01-01", periods=600))
    ic.iloc[300:] = np.nan
    lc = evaluate_factor_lifecycle(ic, horizon=1)
    assert lc.current_state == "RETIRED"


def test_r3_collinear_roundoff_guard_across_neutralization_and_orthogonality() -> None:
    """Collinear factors must produce NaN rather than float64 roundoff noise in Gate7/research/orth."""
    from factor_evaluation.admission import _neutralize_for_gate7
    from factor_evaluation.orthogonality import orthogonalize_factors
    from factor_evaluation.research import neutralize_cross_section

    rng = np.random.default_rng(303)
    d60 = pd.bdate_range("2021-01-04", periods=60)
    a60 = [f"S{i:03d}" for i in range(60)]
    s1 = pd.DataFrame(rng.normal(size=(60, 60)), index=d60, columns=a60)
    s2 = pd.DataFrame(rng.normal(size=(60, 60)), index=d60, columns=a60)
    mcap = pd.DataFrame(np.exp(rng.normal(20, 1, (60, 60))), index=d60, columns=a60)
    ind = pd.DataFrame(np.tile(np.arange(6), (60, 10)).astype(str), index=d60, columns=a60)
    elig = pd.DataFrame(True, index=d60, columns=a60)

    g7 = _neutralize_for_gate7(s1, elig, style_controls={"s1": s1, "s2": s2}, industry=ind, min_cross_section=10)
    assert not np.isfinite(g7.to_numpy()).any()

    nc, diag = neutralize_cross_section(s1, eligible=elig, industry=ind, market_cap=mcap, extra_exposures={"s1": s1})
    assert not np.isfinite(nc.to_numpy()).any()
    assert (diag["reason"] == "COLLINEAR_RESIDUAL").all()

    orth = orthogonalize_factors(
        {"a": s1, "b": s2, "col": 0.6 * s1 + 0.4 * s2},
        method="sequential",
        rank_transform=False,
    )
    assert not np.isfinite(orth.factors["col"].to_numpy()).any()


def test_r3_batch_fdr_uses_actual_tradable_pvalues() -> None:
    """audit_factor_batch FDR q-values must match actual audit_factor_admission tradable p-values."""
    rng = np.random.default_rng(304)
    d300 = pd.bdate_range("2020-01-01", periods=300)
    a40 = [f"S{i:03d}" for i in range(40)]
    ret = pd.DataFrame(rng.normal(0.0002, 0.015, (300, 40)), index=d300, columns=a40)
    ret.iloc[:, :6] = 0.03
    close = (1.0 + ret).cumprod() * 10.0
    elig = pd.DataFrame(True, index=d300, columns=a40)
    trad = pd.DataFrame(True, index=d300, columns=a40)
    trad.iloc[:, :6] = False
    f_untrad = pd.DataFrame(rng.normal(0, 1, (300, 40)), index=d300, columns=a40)
    f_untrad.iloc[:, :6] = 10.0

    batch = audit_factor_batch(
        {"untrad": f_untrad},
        close,
        eligible=elig,
        tradable=trad,
        primary_horizon=10,
        horizons=(5, 10),
        fdr_alpha=0.05,
        fdr_method="BH",
        require_long_only=False,
    )
    row = batch.summary.iloc[0]
    assert row["fdr_q"] == pytest.approx(row["raw_p"], rel=1e-9)
    assert row["fdr_q"] > 0.20
    assert not bool(row["admitted"])


def test_r3_crowding_metrics_disjoint_under_massive_ties() -> None:
    """factor_crowding_metrics must keep top/bottom tails strictly disjoint under 90% zero ties."""
    from factor_evaluation.attribution import factor_crowding_metrics

    d180 = pd.bdate_range("2020-01-01", periods=180)
    a60 = [f"S{i:03d}" for i in range(60)]
    f_tie = pd.DataFrame(0.0, index=d180, columns=a60)
    f_tie.iloc[:, :6] = 1.0  # 10% ones, 90% zeros
    rng = np.random.default_rng(305)
    act = pd.DataFrame(rng.uniform(0.008, 0.012, (180, 60)), index=d180, columns=a60)
    act.iloc[:150, :6] = rng.uniform(0.018, 0.022, (150, 6))
    act.iloc[150:, :6] = 0.20  # Sharp crowding spike strictly in the 10% top tail
    res = factor_crowding_metrics(f_tie, activity=act, top_quantile=0.20, min_cross_section=10)
    assert res.turnover_spread_z.iloc[150] > 3.0
    assert bool(res.is_crowded.iloc[-1]) is True


def test_r4_overfit_rejects_non_finite_inf_returns() -> None:
    """block_bootstrap_stress and deflated_sharpe_ratio must fail closed on +/-inf returns."""
    from factor_evaluation.overfit import block_bootstrap_stress, deflated_sharpe_ratio

    rng = np.random.default_rng(306)
    s_inf = pd.Series(rng.normal(0.001, 0.01, 100), index=pd.bdate_range("2020-01-01", periods=100))
    s_inf.iloc[10] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        block_bootstrap_stress(s_inf, block_length=5, n_paths=50, seed=1)
    with pytest.raises(ValueError, match="infinite"):
        deflated_sharpe_ratio(s_inf, num_trials=5)


# ---------------------------------------------------------------------------
# Round 5-6 Framework Hardening Canary Tests (5A-5N, 6A)
# ---------------------------------------------------------------------------


def test_r5_staggered_portfolios_relative_table_and_benchmark_gap_parity() -> None:
    """5A-5D: staggered_factor_portfolios must not dilute benchmark_return on tranche starts,
    must match factor_portfolios relative NAV / gross HML, and must propagate BENCHMARK_GAP."""
    from factor_evaluation.portfolios import staggered_factor_portfolios

    rng = np.random.default_rng(501)
    dates = pd.bdate_range("2020-01-02", periods=120)
    assets = [f"A{i:03d}" for i in range(25)]
    close = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, (120, 25)), axis=0)),
        index=dates,
        columns=assets,
    )
    asset_ret = close.pct_change().iloc[1:]
    factor = pd.DataFrame(rng.normal(0, 1, asset_ret.shape), index=asset_ret.index, columns=assets)
    elig = pd.DataFrame(True, index=asset_ret.index, columns=assets)

    const_bench = pd.Series(0.02, index=asset_ret.index)
    pf = staggered_factor_portfolios(
        factor,
        asset_returns=asset_ret,
        eligible=elig,
        rebalance_every=20,
        n_tranches=4,
        entry_shift=1,
        groups=5,
        benchmark_returns=const_bench,
    )
    # 5A: zero step==0 dilution on later tranches
    assert np.allclose(pf.relative["benchmark_return"].iloc[1:].to_numpy(), 0.02)
    # 5B: selected_relative_nav == sel_net_nav / benchmark_nav
    top_net_nav = pf.groups["net_nav"].unstack("group")[5]  # noqa: PD010
    assert np.allclose(
        pf.relative["selected_relative_nav"].to_numpy(),
        (top_net_nav / pf.relative["benchmark_nav"]).to_numpy(),
    )
    # 5C: high_minus_low == high_gross - low_gross
    gross_u = pf.groups["gross_return"].unstack("group")  # noqa: PD010
    assert np.allclose(
        pf.relative["high_minus_low"].to_numpy(),
        (gross_u[5] - gross_u[1]).to_numpy(),
    )

    # 5D: benchmark gap propagates NaN benchmark_nav and BENCHMARK_GAP reason
    gap_bench = const_bench.copy()
    gap_bench.iloc[40] = np.nan
    pf_gap = staggered_factor_portfolios(
        factor,
        asset_returns=asset_ret,
        eligible=elig,
        rebalance_every=20,
        n_tranches=4,
        entry_shift=1,
        groups=5,
        benchmark_returns=gap_bench,
    )
    assert int(np.isfinite(pf_gap.relative["benchmark_nav"].iloc[41:]).sum()) == 0
    assert (pf_gap.relative["reason"].iloc[41:] == "BENCHMARK_GAP").all()


def test_r5_gate7_blocks_80pct_collinear_nan_compression_poison() -> None:
    """5I: A poison factor 100% collinear with style on 80% of dates and adding tiny orthogonal
    alpha on 20% of dates must not bypass Gate 7 via NaN-compression."""
    rng = np.random.default_rng(502)
    dates = pd.bdate_range("2019-01-02", periods=300)
    assets = [f"A{i:03d}" for i in range(40)]
    elig = pd.DataFrame(True, index=dates, columns=assets)
    size = pd.DataFrame(rng.normal(0, 1, (300, 40)), index=dates, columns=assets)
    orth = pd.DataFrame(rng.normal(0, 1, (300, 40)), index=dates, columns=assets)
    r_arr = np.zeros((300, 40))
    for t in range(1, 300):
        r_arr[t] = (
            0.004 * size.iloc[t - 1].to_numpy()
            + 0.008 * orth.iloc[t - 1].to_numpy()
            + rng.normal(0, 0.01, 40)
        )
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(r_arr, axis=0)), index=dates, columns=assets)
    f_poison = size.copy()
    f_poison.iloc[240:] = size.iloc[240:] + 0.1 * orth.iloc[240:]

    res = audit_factor_admission(
        "poison_80pct_collinear",
        f_poison,
        close,
        eligible=elig,
        style_controls={"size": size},
        require_long_only=False,
        min_non_overlapping_n=5,
    )
    g7 = next(g for g in res.gates if g.name == "gate7_style_neutralization")
    assert not g7.passed
    assert not res.admitted


def test_r5_sparse_liquidity_panel_fails_closed() -> None:
    """5J: Providing a sparse liquidity panel with fewer valid dates than required must fail closed."""
    rng = np.random.default_rng(503)
    dates = pd.bdate_range("2019-01-02", periods=200)
    assets = [f"A{i:03d}" for i in range(30)]
    elig = pd.DataFrame(True, index=dates, columns=assets)
    f_sig = pd.DataFrame(rng.normal(0, 1, (200, 30)), index=dates, columns=assets)
    r_arr = np.zeros((200, 30))
    for t in range(1, 200):
        r_arr[t] = 0.004 * f_sig.iloc[t - 1].to_numpy() + rng.normal(0, 0.01, 30)
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(r_arr, axis=0)), index=dates, columns=assets)
    liq_sparse = pd.DataFrame(np.nan, index=dates, columns=assets)
    liq_sparse.iloc[:5] = rng.uniform(1e6, 1e8, (5, 30))

    res = audit_factor_admission(
        "sparse_liq_factor",
        f_sig,
        close,
        eligible=elig,
        liquidity=liq_sparse,
        require_long_only=True,
        min_non_overlapping_n=5,
    )
    g6 = next(g for g in res.gates if g.name == "gate6_long_only_tradability")
    assert not g6.passed
    assert "INSUFFICIENT_LIQ_DATA" in g6.detail


def test_r5_misaligned_benchmark_raises_value_error() -> None:
    """5K: A date-misaligned benchmark_returns must raise ValueError instead of silent 0% cash fill."""
    rng = np.random.default_rng(504)
    dates = pd.bdate_range("2019-01-02", periods=150)
    assets = [f"A{i:03d}" for i in range(25)]
    elig = pd.DataFrame(True, index=dates, columns=assets)
    f_sig = pd.DataFrame(rng.normal(0, 1, (150, 25)), index=dates, columns=assets)
    close = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, (150, 25)), axis=0)),
        index=dates,
        columns=assets,
    )
    old_bench = pd.Series(0.001, index=pd.bdate_range("2010-01-04", periods=150))
    with pytest.raises(ValueError, match="overlap"):
        audit_factor_admission(
            "misaligned_bench",
            f_sig,
            close,
            eligible=elig,
            benchmark_returns=old_bench,
            require_long_only=True,
        )


def test_r5_conditional_c2_enforces_horizon_hac_lags_and_rejects_inf() -> None:
    """5L + 5G: conditional C2 must use max(hac_lags, horizon - 1) and reject +/-inf ic_series."""
    from factor_evaluation.conditional import ConditionalRegimeConfig, evaluate_conditional_regime

    rng = np.random.default_rng(505)
    dates = pd.bdate_range("2019-01-02", periods=300)
    ic_20 = pd.Series(
        np.convolve(rng.normal(0.02, 0.05, 320), np.ones(20) / 20.0, mode="valid")[:300],
        index=dates,
    )
    reg = pd.Series(["RISK_OFF" if (i // 30) % 2 == 0 else "RISK_ON" for i in range(300)], index=dates)
    r_lag5 = evaluate_conditional_regime(
        "f_h20", ic_20, reg, ["RISK_OFF"], config=ConditionalRegimeConfig(horizon=20, hac_lags=5)
    )
    r_lag19 = evaluate_conditional_regime(
        "f_h20", ic_20, reg, ["RISK_OFF"], config=ConditionalRegimeConfig(horizon=20, hac_lags=19)
    )
    assert np.isclose(r_lag5.interaction_tstat, r_lag19.interaction_tstat)

    ic_inf = ic_20.copy()
    ic_inf.iloc[10] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        evaluate_conditional_regime("f_inf", ic_inf, reg, ["RISK_OFF"])


def test_r5_screening_nan_oos_n_obs_fails_closed() -> None:
    """5M: apply_screening_gates must emit INSUFFICIENT_OOS when oos_n_obs is NaN."""
    from factor_evaluation.screening import (
        ScreeningConfig,
        apply_screening_gates,
        evaluate_factor_robustness,
    )

    rng = np.random.default_rng(506)
    dates = pd.bdate_range("2018-01-02", periods=1000)
    ic = pd.Series(rng.normal(0.05, 0.04, 1000), index=dates)
    cfg = ScreeningConfig(split_date="2020-06-01", recent_start_date="2021-01-01", min_obs=100, min_years=2)
    rec = evaluate_factor_robustness(ic, factor_name="nan_oos_f", config=cfg)
    import dataclasses

    df = pd.DataFrame([dataclasses.asdict(rec)])
    df.loc[0, "oos_n_obs"] = np.nan
    gated = apply_screening_gates(df, config=cfg)
    assert gated.loc[0, "status"] == "REJECT"
    assert "INSUFFICIENT_OOS" in str(gated.loc[0, "reject_reasons"])


def test_r5_centralized_validate_rejects_inf_by_default() -> None:
    """5G/5H: validate_and_sort_time_series must reject +/-inf by default across callers."""
    from factor_evaluation.overfit import probability_of_backtest_overfitting

    rng = np.random.default_rng(507)
    dates = pd.bdate_range("2020-01-02", periods=100)
    ret_mat = pd.DataFrame(rng.normal(0.001, 0.01, (100, 5)), index=dates, columns=[f"S{i}" for i in range(5)])
    ret_mat.iloc[5, 0] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        probability_of_backtest_overfitting(ret_mat)


def test_r5_hygiene_exports_multi_cutoff_pit_audit() -> None:
    """5N: hygiene.__all__ must export MultiCutoffPitAuditResult and audit_pit_truncation_multi_cutoff."""
    from factor_evaluation import hygiene

    assert "MultiCutoffPitAuditResult" in hygiene.__all__
    assert "audit_pit_truncation_multi_cutoff" in hygiene.__all__


def test_r6_pure_factor_returns_blocks_collinear_style_proxy_under_default_ridge() -> None:
    """6A: pure_factor_returns must block factors spanned by style_exposures even with default ridge > 0."""
    from factor_evaluation.attribution import pure_factor_returns

    rng = np.random.default_rng(601)
    dates = pd.bdate_range("2019-01-02", periods=200)
    assets = [f"A{i:03d}" for i in range(40)]
    elig = pd.DataFrame(True, index=dates, columns=assets)
    s1 = pd.DataFrame(rng.normal(0, 1, (200, 40)), index=dates, columns=assets)
    s2 = pd.DataFrame(rng.normal(0, 1, (200, 40)), index=dates, columns=assets)
    ret = pd.DataFrame(
        0.01 * s1.to_numpy() - 0.01 * s2.to_numpy() + rng.normal(0, 0.01, (200, 40)),
        index=dates,
        columns=assets,
    )
    f_exact_combo = 2.0 * s1 - 3.5 * s2 + 1.0
    res = pure_factor_returns(f_exact_combo, ret, style_exposures={"s1": s1, "s2": s2}, eligible=elig)
    assert res.n_dates == 0
    assert res.pure_sharpe == 0.0
