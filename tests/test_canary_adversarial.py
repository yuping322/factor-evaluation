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

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from factor_evaluation import (
    audit_factor_admission,
    audit_factor_batch,
    audit_factor_stream,
    audit_pit_truncation_multi_cutoff,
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


# =============================================================================
# Round 9 Framework-Level Adversarial Canary Tests
# =============================================================================


def _make_r9_short_alpha_universe(
    seed: int = 901,
    n_dates: int = 260,
    n_assets: int = 40,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build a synthetic panel where a 5d signal decays by 20d (ideal ENTRY_OVERLAY)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_dates)
    assets = [f"A{i:03d}" for i in range(n_assets)]
    elig = pd.DataFrame(True, index=dates, columns=assets)

    # Pure 5d signal that reverses after 5 days so 20d forward IC is ~0
    sig = rng.normal(0.0, 1.0, (n_dates, n_assets))
    daily_ret = rng.normal(0.0002, 0.012, (n_dates, n_assets))
    for t in range(n_dates - 12):
        daily_ret[t + 2] += 0.009 * sig[t]
        daily_ret[t + 7] -= 0.009 * sig[t]
    close = pd.DataFrame(
        10.0 * np.exp(np.cumsum(daily_ret, axis=0)),
        index=dates,
        columns=assets,
    )
    factor = pd.DataFrame(sig, index=dates, columns=assets)
    return factor, close, elig, pd.DataFrame(daily_ret, index=dates, columns=assets)


def test_r9_entry_overlay_5d_style_proxy_rejected_by_short_gate7() -> None:
    """9A: ENTRY_OVERLAY must evaluate Gate 7 at short_horizon so 5d pure style proxies cannot sneak in."""
    from factor_evaluation.admission import audit_factor_admission

    factor, close, elig, _ = _make_r9_short_alpha_universe(seed=901)
    # Without style exposures, the 5d factor qualifies for ENTRY_OVERLAY
    res_no_style = audit_factor_admission(
        "short_5d_alpha",
        factor,
        close,
        eligible=elig,
        primary_horizon=20,
        horizons=(5, 10, 20),
        min_cross_section=10,
        direction=1,
        buy_cost_bps=0.0,
        sell_cost_bps=0.0,
    )
    assert res_no_style.admitted is True
    assert res_no_style.route == "ENTRY_OVERLAY"

    # When the 5d factor is a 100% collinear clone of a style exposure, short-horizon Gate 7 must block it
    style_clone = 2.5 * factor - 0.7
    res_with_style = audit_factor_admission(
        "short_5d_style_proxy",
        factor,
        close,
        eligible=elig,
        primary_horizon=20,
        horizons=(5, 10, 20),
        min_cross_section=10,
        direction=1,
        buy_cost_bps=0.0,
        sell_cost_bps=0.0,
        style_controls={"size": style_clone},
    )
    assert res_with_style.admitted is False
    assert res_with_style.route == "REJECT"
    g7_short = [g for g in res_with_style.gates if g.name == "gate7_overlay_style_neutralization"]
    assert len(g7_short) == 1
    assert g7_short[0].passed is False


def test_r9_entry_overlay_uses_short_horizon_pvalue_for_batch_and_stream_fdr(
    tmp_path: Any,
) -> None:
    """9B: Global BH/BY FDR in batch & stream must use short_horizon_pvalue for ENTRY_OVERLAY."""
    from factor_evaluation.admission import audit_factor_batch, audit_factor_stream

    factor, close, elig, _ = _make_r9_short_alpha_universe(seed=902)
    batch = audit_factor_batch(
        {"ovl_5d": factor},
        close,
        eligible=elig,
        primary_horizon=20,
        horizons=(5, 10, 20),
        min_cross_section=10,
        directions={"ovl_5d": 1},
        fdr_alpha=0.05,
        fdr_method="BH",
        total_trials=10,
        buy_cost_bps=0.0,
        sell_cost_bps=0.0,
    )
    res_b = batch.results["ovl_5d"]
    assert res_b.route == "ENTRY_OVERLAY"
    assert res_b.admitted is True
    assert np.isfinite(res_b.short_horizon_pvalue)
    assert res_b.short_horizon_pvalue < 0.005

    ckpt = tmp_path / "ovl_stream.jsonl"
    stream1 = audit_factor_stream(
        ["ovl_5d"],
        lambda _n: factor,
        close,
        eligible=elig,
        primary_horizon=20,
        horizons=(5, 10, 20),
        min_cross_section=10,
        directions={"ovl_5d": 1},
        fdr_alpha=0.05,
        fdr_method="BH",
        total_trials=10,
        checkpoint_path=ckpt,
        buy_cost_bps=0.0,
        sell_cost_bps=0.0,
    )
    assert stream1.results["ovl_5d"].route == "ENTRY_OVERLAY"
    assert stream1.results["ovl_5d"].admitted is True

    # Resume from checkpoint must produce identical FDR q-value and route
    stream2 = audit_factor_stream(
        ["ovl_5d"],
        lambda _n: factor,
        close,
        eligible=elig,
        primary_horizon=20,
        horizons=(5, 10, 20),
        min_cross_section=10,
        directions={"ovl_5d": 1},
        fdr_alpha=0.05,
        fdr_method="BH",
        total_trials=10,
        checkpoint_path=ckpt,
        buy_cost_bps=0.0,
        sell_cost_bps=0.0,
    )
    assert stream2.results["ovl_5d"].route == "ENTRY_OVERLAY"
    assert np.isclose(
        float(stream1.summary.loc[0, "fdr_q"]),
        float(stream2.summary.loc[0, "fdr_q"]),
    )


def test_r9_gate_only_enforces_cost_stress() -> None:
    """9C: GATE_ONLY must fail when stress_cost_multiplier erodes Q2..Qn vs Q1 spread below threshold."""
    from factor_evaluation.admission import audit_factor_admission

    rng = np.random.default_rng(903)
    n_dates, n_assets = 260, 40
    dates = pd.bdate_range("2021-01-04", periods=n_dates)
    assets = [f"G{i:03d}" for i in range(n_assets)]
    elig = pd.DataFrame(True, index=dates, columns=assets)

    # Sticky bottom quintile (assets 0..7 always in Q1, low turnover) lags modestly,
    # while Q2..Q5 (assets 8..39) churn randomly every day (high turnover).
    sig = np.zeros((n_dates, n_assets), dtype=np.float64)
    sig[:, :8] = -5.0 + rng.normal(0.0, 0.05, (n_dates, 8))
    sig[:, 8:] = rng.normal(1.0, 1.0, (n_dates, n_assets - 8))

    daily_ret = rng.normal(0.0004, 0.008, (n_dates, n_assets))
    daily_ret[:, :8] -= 0.0008  # Q1 lags by ~20% annualized before costs
    close = pd.DataFrame(
        10.0 * np.exp(np.cumsum(daily_ret, axis=0)),
        index=dates,
        columns=assets,
    )
    factor = pd.DataFrame(sig, index=dates, columns=assets)

    # At 1x cost (no extra stress), GATE_ONLY passes
    res_base = audit_factor_admission(
        "gate_cand_base",
        factor,
        close,
        eligible=elig,
        primary_horizon=20,
        min_cross_section=10,
        direction=1,
        buy_cost_bps=80.0,
        sell_cost_bps=80.0,
        stress_cost_multiplier=None,
        min_top_active_excess=0.50,  # force MAIN_POOL fail so GATE_ONLY path is exercised
    )
    assert res_base.admitted is True
    assert res_base.route == "GATE_ONLY"

    # Under 5x cost stress, high-turnover Q2..Q5 suffer heavy cost drag while sticky Q1 does not,
    # collapsing stress_rest_vs_q1 so GATE_ONLY MUST be rejected!
    res_stress = audit_factor_admission(
        "gate_cand_stress",
        factor,
        close,
        eligible=elig,
        primary_horizon=20,
        min_cross_section=10,
        direction=1,
        buy_cost_bps=80.0,
        sell_cost_bps=80.0,
        stress_cost_multiplier=5.0,
        min_top_active_excess=0.50,
    )
    assert res_stress.admitted is False
    assert res_stress.route == "REJECT"


def test_r9_batch_and_stream_eliminate_ghost_blocker_after_fdr(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """9D: An FDR-rejected weak factor must NOT ghost-block a correlated stronger factor via Gate 4."""
    import factor_evaluation.admission as adm

    rng = np.random.default_rng(904)
    dates = pd.bdate_range("2021-01-04", periods=120)
    assets = [f"S{i:03d}" for i in range(25)]
    close = pd.DataFrame(
        10.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, (120, 25)), axis=0)),
        index=dates,
        columns=assets,
    )
    elig = pd.DataFrame(True, index=dates, columns=assets)
    base = pd.DataFrame(rng.normal(0.0, 1.0, (120, 25)), index=dates, columns=assets)
    # f_weak and f_strong are 99.9% correlated
    f_weak = base.copy()
    f_strong = base + pd.DataFrame(rng.normal(0.0, 0.01, (120, 25)), index=dates, columns=assets)

    def _stub_audit(
        factor_name: str,
        *_args: Any,
        **_kwargs: Any,
    ) -> adm.FactorAdmissionResult:
        # f_weak has p=0.04 (fails BH at alpha=0.05 with total_trials=100 -> q=1.0),
        # f_strong has p=1e-6 (survives BH -> q=1e-4 <= 0.05).
        pval = 0.04 if factor_name == "f_weak" else 1e-6
        icir = 0.90 if factor_name == "f_weak" else 0.85
        return adm.FactorAdmissionResult(
            factor_name=factor_name,
            admitted=True,
            route="MAIN_POOL",
            gates=(adm.AdmissionGateCheck("gate1_icir", True, icir, 0.3, "stub"),),
            non_overlapping_icir=icir,
            first_half_ic=0.05,
            second_half_ic=0.05,
            half_life_days=10.0,
            max_library_corr=0.0,
            lifecycle_state="ACTIVE",
            effective_direction=1,
            non_overlapping_tstat=2.1 if factor_name == "f_weak" else 6.0,
            non_overlapping_pvalue=pval,
        )

    monkeypatch.setattr(adm, "audit_factor_admission", _stub_audit)

    # Batch: f_weak has slightly higher pre-score or order, gets rejected by FDR -> f_strong MUST survive!
    batch = adm.audit_factor_batch(
        {"f_weak": f_weak, "f_strong": f_strong},
        close,
        eligible=elig,
        fdr_alpha=0.05,
        fdr_method="BH",
        total_trials=100,
        max_library_corr=0.70,
    )
    assert batch.results["f_weak"].admitted is False
    assert batch.results["f_strong"].admitted is True
    assert batch.results["f_strong"].route == "MAIN_POOL"

    # Stream: f_weak arrives FIRST, gets rejected by FDR -> f_strong MUST survive!
    ckpt = tmp_path / "ghost_stream.jsonl"
    panels = {"f_weak": f_weak, "f_strong": f_strong}
    stream = adm.audit_factor_stream(
        ["f_weak", "f_strong"],
        lambda n: panels[n],
        close,
        eligible=elig,
        fdr_alpha=0.05,
        fdr_method="BH",
        total_trials=100,
        max_library_corr=0.70,
        checkpoint_path=ckpt,
    )
    assert stream.results["f_weak"].admitted is False
    assert stream.results["f_strong"].admitted is True
    assert stream.results["f_strong"].route == "MAIN_POOL"
def test_r9_validate_factor_manifest_requires_sha256_and_handles_nan() -> None:
    """9F: validate_factor_manifest must reject missing manifest_sha256 by default and handle NaN safely."""
    from factor_evaluation.admission import (
        BatchAdmissionResult,
        FactorAdmissionResult,
        export_admitted_factors_manifest,
        validate_factor_manifest,
    )

    res = FactorAdmissionResult(
        factor_name="f_ok",
        admitted=True,
        route="MAIN_POOL",
        gates=(),
        non_overlapping_icir=0.6,
        first_half_ic=0.04,
        second_half_ic=0.05,
        half_life_days=15.0,
        max_library_corr=0.1,
        lifecycle_state="ACTIVE",
        effective_direction=1,
    )
    batch = BatchAdmissionResult(
        results={"f_ok": res},
        summary=pd.DataFrame(),
        main_pool=("f_ok",),
        gate_only=(),
        entry_overlay=(),
        rejected=(),
        regime_scoped=(),
        conditional_regime=(),
    )
    manifest = export_admitted_factors_manifest(batch, factor_compute_commit="abcde12")
    assert validate_factor_manifest(manifest) == []

    # Deleting manifest_sha256 must fail default validation
    no_sha = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    errs = validate_factor_manifest(no_sha)
    assert any("manifest_sha256" in e for e in errs)
    assert validate_factor_manifest(no_sha, require_sha256=False) == []

    # Non-JSON float (NaN) inside manifest dict must return structured error, not raise ValueError
    nan_manifest = dict(manifest)
    nan_manifest["bad_metric"] = float("nan")
    errs_nan = validate_factor_manifest(nan_manifest)
    assert any("non-JSON" in e for e in errs_nan)


def test_r9_overfit_observed_override_rejects_bool_nan_inf() -> None:
    """9G: circular_shift_placebo & cross_section_shift_placebo must reject bool/NaN/inf observed_override."""
    from factor_evaluation.overfit import circular_shift_placebo, cross_section_shift_placebo

    rng = np.random.default_rng(906)
    dates = pd.bdate_range("2021-01-04", periods=60)
    assets = [f"A{i:02d}" for i in range(15)]
    f = pd.DataFrame(rng.normal(0, 1, (60, 15)), index=dates, columns=assets)
    r = pd.DataFrame(rng.normal(0, 0.01, (60, 15)), index=dates, columns=assets)

    for fn in (circular_shift_placebo, cross_section_shift_placebo):
        with pytest.raises(TypeError, match="observed_override"):
            fn(f, r, observed_override=True)  # type: ignore[arg-type]
        for bad in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError, match="observed_override"):
                fn(f, r, observed_override=bad)
def test_r9_batch_and_stream_validate_shared_kwargs() -> None:
    """9I: audit_factor_batch & audit_factor_stream must validate shared direction/min_overlap_dates/max_library_r2."""
    from factor_evaluation.admission import audit_factor_batch, audit_factor_stream

    rng = np.random.default_rng(908)
    dates = pd.bdate_range("2021-01-04", periods=30)
    assets = [f"A{i:02d}" for i in range(12)]
    close = pd.DataFrame(10.0 + rng.normal(0, 0.1, (30, 12)), index=dates, columns=assets)
    elig = pd.DataFrame(True, index=dates, columns=assets)
    f = pd.DataFrame(rng.normal(0, 1, (30, 12)), index=dates, columns=assets)

    with pytest.raises((TypeError, ValueError)):
        audit_factor_batch({"f": f}, close, eligible=elig, isolate_candidate_errors=True, direction=True)
    with pytest.raises(ValueError):
        audit_factor_batch({"f": f}, close, eligible=elig, isolate_candidate_errors=True, min_overlap_dates=-1)
    with pytest.raises(ValueError):
        audit_factor_batch({"f": f}, close, eligible=elig, isolate_candidate_errors=True, max_library_r2=float("nan"))

    with pytest.raises((TypeError, ValueError)):
        audit_factor_stream(["f"], lambda _n: f, close, eligible=elig, isolate_candidate_errors=True, direction=True)
    with pytest.raises(ValueError):
        audit_factor_stream(["f"], lambda _n: f, close, eligible=elig, isolate_candidate_errors=True, min_overlap_dates=-1)
    with pytest.raises(ValueError):
        audit_factor_stream(
            ["f"], lambda _n: f, close, eligible=elig, isolate_candidate_errors=True, max_library_r2=float("nan")
        )


# =============================================================================
# Round 10 Framework-Level Adversarial Canary Tests
# =============================================================================


def test_r10_audit_pit_truncation_catches_survivorship_dropped_assets_and_dates() -> None:
    """10A: audit_pit_truncation must catch survivorship-dropped assets & missing dates <= cutoff
    without false positives on future-IPO assets."""
    from factor_evaluation.hygiene import audit_pit_truncation

    rng = np.random.default_rng(1001)
    dates = pd.bdate_range("2020-01-02", periods=100)
    assets = [f"A{i:02d}" for i in range(10)]
    full = pd.DataFrame(rng.normal(0, 1, (100, 10)), index=dates, columns=assets)
    cutoff = dates[59]

    # 1) Legitimate future-IPO asset (NaN on <= cutoff in full, absent in truncated) -> MUST PASS
    full_with_ipo = full.copy()
    full_with_ipo["IPO_LATE"] = np.nan
    full_with_ipo.iloc[70:, full_with_ipo.columns.get_loc("IPO_LATE")] = 1.0
    trunc_clean = full.iloc[:60].copy()
    res_ipo = audit_pit_truncation(full_with_ipo, trunc_clean, cutoff_date=cutoff)
    assert res_ipo.passes is True
    assert res_ipo.n_changed_cells == 0

    # 2) Survivorship-bias poison: asset existed on <= cutoff in truncated, dropped in full -> MUST FAIL
    full_survivorship = full.drop(columns=["A00"])
    res_surv = audit_pit_truncation(full_survivorship, trunc_clean, cutoff_date=cutoff)
    assert res_surv.passes is False
    assert res_surv.n_changed_cells == 60
    assert res_surv.max_abs_diff == float("inf")

    # 3) Missing historical dates <= cutoff in full vs truncated -> MUST FAIL
    full_missing_dates = full.iloc[5:].copy()
    res_dates = audit_pit_truncation(full_missing_dates, trunc_clean, cutoff_date=cutoff)
    assert res_dates.passes is False
    assert res_dates.n_changed_cells == 5 * 10


def test_r10_staggered_portfolios_exact_1_over_k_entry_fee_conservation() -> None:
    """10B: staggered_factor_portfolios must treat unstarted tranches as 1/K cash sleeves
    so total entry fee equals 1.0x (not H_K = 1 + 1/2 + ... + 1/K)."""
    from factor_evaluation.portfolios import staggered_factor_portfolios

    rng = np.random.default_rng(1002)
    dates = pd.bdate_range("2020-01-02", periods=40)
    assets = [f"S{i:02d}" for i in range(20)]
    # Constant factor over time so there is ZERO turnover after initial entry!
    base_sig = rng.normal(0.0, 1.0, (1, 20))
    f = pd.DataFrame(np.repeat(base_sig, 40, axis=0), index=dates, columns=assets)
    r = pd.DataFrame(0.0, index=dates, columns=assets)  # 0% market return -> only entry fees!
    elig = pd.DataFrame(True, index=dates, columns=assets)
    bm = pd.Series(0.0, index=dates)

    pf = staggered_factor_portfolios(
        f,
        asset_returns=r,
        eligible=elig,
        rebalance_every=20,
        n_tranches=4,
        entry_shift=1,
        groups=2,
        min_members=2,
        direction="high",
        benchmark_returns=bm,
        buy_cost_bps=100.0,
        sell_cost_bps=100.0,
    )
    g2 = pf.groups.xs(2, level="group")
    # With 100 bps buy fee (rate b = 0.01), exact 1-time entry fee per 1/4 sleeve is (1 - 1/(1+b))/4,
    # so across 4 tranches total fee == 1 - 1/1.01 = 0.00990099... (NOT 2.083x!).
    expected_total_fee = 1.0 - 1.0 / 1.01
    actual_total_fee = float(g2["fee"].sum())
    assert np.isclose(actual_total_fee, expected_total_fee, rtol=1e-6, atol=1e-8)
    # Final net_nav after 4 sequential 1/4 entries at 0% market return should be ~ (1 - b/(1+b)/4)^4 ~ 0.99014
    final_nav = float(g2["net_nav"].iloc[-1])
    assert abs((1.0 - final_nav) - expected_total_fee) < 2e-4


def test_r12_entry_overlay_enforces_inverted_u_and_top_vs_mid() -> None:
    """12A: ENTRY_OVERLAY must enforce max_top_group_drop (inverted-U) and min_top_vs_mid_spread
    symmetrically with MAIN_POOL instead of discarding ovl_group_cagrs."""
    from factor_evaluation.admission import audit_factor_admission

    rng = np.random.default_rng(1201)
    n_days, n_assets = 260, 50
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    assets = [f"A{i:02d}" for i in range(n_assets)]

    # Fast-decay factor: switches every 5 days so 5d IC is strong while 20d IC decays (< half-life)
    raw = np.zeros((n_days, n_assets), dtype=float)
    ret = rng.normal(0.0, 0.008, (n_days, n_assets))
    for blk in range(0, n_days, 5):
        end = min(blk + 5, n_days)
        perm = rng.permutation(n_assets)
        # Assign exact 5-quantile scores: Q1..Q5
        scores = np.empty(n_assets, dtype=float)
        scores[perm[:10]] = -2.0   # Q1
        scores[perm[10:20]] = -1.0 # Q2
        scores[perm[20:30]] = 0.0  # Q3 (mid)
        scores[perm[30:40]] = 1.0  # Q4 (peak -> inverted-U!)
        scores[perm[40:50]] = 2.0  # Q5 (drops sharply below Q4, still above benchmark & Q1)
        raw[blk:end, :] = scores
        # Next-5-day return profile: Q4 = +35 bps/day, Q5 = +12 bps/day, Q3 = +10 bps/day, Q2 = -5 bps/day, Q1 = -30 bps/day
        if blk + 1 < n_days:
            r_end = min(blk + 6, n_days)
            ret[blk + 1 : r_end, perm[:10]] -= 0.0030
            ret[blk + 1 : r_end, perm[10:20]] -= 0.0005
            ret[blk + 1 : r_end, perm[20:30]] += 0.0010
            ret[blk + 1 : r_end, perm[30:40]] += 0.0035
            ret[blk + 1 : r_end, perm[40:50]] += 0.0012

    close = pd.DataFrame(100.0 * np.cumprod(1.0 + ret, axis=0), index=dates, columns=assets)
    factor = pd.DataFrame(raw, index=dates, columns=assets)
    elig = pd.DataFrame(True, index=dates, columns=assets)

    common_kwargs = {
        "primary_horizon": 20,
        "horizons": (5, 10, 20),
        "entry_shift": 1,
        "min_icir": 0.3,
        "min_half_life_days": 15.0,
        "min_non_overlapping_n": 10,
        "max_pvalue": 0.10,
        "require_long_only": True,
        "require_overlay_cost_pass": True,
        "min_overlay_active_excess": 0.0,
        "n_groups": 5,
        "n_tranches": 1,
        "buy_cost_bps": 0.0,
        "sell_cost_bps": 0.0,
        "min_coverage": 0.8,
    }

    # 1) Without inverted-U or top-vs-mid guard, factor routes to ENTRY_OVERLAY
    res_relaxed = audit_factor_admission(
        "poison_overlay_inverted_u", factor, close, eligible=elig,
        max_top_group_drop=None,
        min_top_vs_mid_spread=None,
        **common_kwargs,
    )
    assert res_relaxed.route == "ENTRY_OVERLAY", f"expected ENTRY_OVERLAY, got {res_relaxed.route}: {res_relaxed.gates}"

    # 2) With max_top_group_drop=0.02 (strict_mode default), inverted-U Q5 < Q4 must be REJECTED
    res_inv_u = audit_factor_admission(
        "poison_overlay_inverted_u", factor, close, eligible=elig,
        max_top_group_drop=0.02,
        min_top_vs_mid_spread=None,
        **common_kwargs,
    )
    assert res_inv_u.route == "REJECT"
    ovl_gate = next(g for g in res_inv_u.gates if g.name == "gate6_overlay_tradability")
    assert ovl_gate.passed is False
    assert "Q5-Q4=" in ovl_gate.detail

    # 3) With min_top_vs_mid_spread=0.20, weak Q5-Q3 spread must also be REJECTED
    res_mid = audit_factor_admission(
        "poison_overlay_inverted_u", factor, close, eligible=elig,
        max_top_group_drop=None,
        min_top_vs_mid_spread=0.20,
        **common_kwargs,
    )
    assert res_mid.route == "REJECT"
    ovl_gate_mid = next(g for g in res_mid.gates if g.name == "gate6_overlay_tradability")
    assert ovl_gate_mid.passed is False
    assert "Q5-Qmid=" in ovl_gate_mid.detail


def test_r13_series_only_apis_reject_dataframe_uniformly() -> None:
    """13A: Framework-level expected_type='series' prevents obscure TypeError/AttributeError
    when a DataFrame is passed to Series-only APIs."""
    from factor_evaluation.orthogonality import tail_crash_correlation
    from factor_evaluation.overfit import block_bootstrap_stress
    from factor_evaluation.portfolios import decompose_active_return

    dates = pd.bdate_range("2020-01-02", periods=60)
    df2 = pd.DataFrame({"a": np.linspace(0.0, 0.01, 60), "b": np.linspace(0.01, 0.0, 60)}, index=dates)
    s1 = pd.Series(np.linspace(0.0, 0.01, 60), index=dates)

    with pytest.raises(TypeError, match="pandas Series"):
        tail_crash_correlation(df2, s1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="pandas Series"):
        block_bootstrap_stress(df2, block_length=5, n_paths=50)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="pandas Series"):
        decompose_active_return(df2, s1, s1)  # type: ignore[arg-type]


def test_r13_explicit_benchmark_internal_gap_fails_closed_no_zero_fill() -> None:
    """13B: Missing internal dates in an explicit benchmark_returns must NOT be silently filled
    with 0.0% return or fall back to nanmean(group_cagrs) — Gate 6 must fail closed."""
    from factor_evaluation.admission import audit_factor_admission

    rng = np.random.default_rng(1302)
    dates = pd.bdate_range("2020-01-02", periods=260)
    assets = [f"A{i:02d}" for i in range(40)]
    sig = rng.normal(0.0, 1.0, (260, 40))
    # Strong alpha factor
    ret = rng.normal(0.001, 0.01, (260, 40))
    ret[1:] += 0.0025 * sig[:-1]
    close = pd.DataFrame(100.0 * np.cumprod(1.0 + ret, axis=0), index=dates, columns=assets)
    factor = pd.DataFrame(sig, index=dates, columns=assets)
    elig = pd.DataFrame(True, index=dates, columns=assets)

    # Explicit benchmark that beats the factor (massive +0.5%/day bull run) when complete,
    # EXCEPT 35% of its dates are NaN (65% overlap >= 50% threshold).
    bm_full = pd.Series(0.005, index=dates)
    bm_gapped = bm_full.copy()
    bm_gapped.iloc[40:130] = np.nan  # 90/260 = 34.6% missing -> old code filled 0.0%!

    res = audit_factor_admission(
        "gapped_bench_poison",
        factor,
        close,
        eligible=elig,
        benchmark_returns=bm_gapped,
        primary_horizon=20,
        horizons=(5, 10, 20),
        entry_shift=1,
        min_icir=0.3,
        min_half_life_days=1.0,
        min_non_overlapping_n=8,
        max_pvalue=0.10,
        require_long_only=True,
        min_top_active_excess=0.0,
        n_groups=5,
        n_tranches=1,
        buy_cost_bps=0.0,
        sell_cost_bps=0.0,
    )
    assert res.route == "REJECT"
    assert not np.isfinite(res.top_active_excess)


def test_r13_stream_checkpoint_rejects_nonstandard_json_nan_infinity(tmp_path) -> None:
    """13C: audit_factor_stream must reject NaN/Infinity injected into checkpoint JSONL."""
    from factor_evaluation.admission import audit_factor_stream

    dates = pd.bdate_range("2020-01-02", periods=60)
    assets = [f"A{i:02d}" for i in range(15)]
    close = pd.DataFrame(100.0, index=dates, columns=assets)
    elig = pd.DataFrame(True, index=dates, columns=assets)
    f = pd.DataFrame(1.0, index=dates, columns=assets)

    ckpt = tmp_path / "tampered.jsonl"
    ckpt.write_text('{"factor_name": "f1", "admitted": true, "non_overlapping_pvalue": NaN}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="Non-standard JSON constant"):
        audit_factor_stream(
            ["f1"],
            lambda _: f,
            close=close,
            eligible=elig,
            checkpoint_path=ckpt,
        )


def test_r13_manifest_export_entry_overlay_gate6_and_raw_p_parity() -> None:
    """13D: export_admitted_factors_manifest must report gate6_pass from gate6_overlay_tradability
    and raw_p from short_horizon_pvalue for ENTRY_OVERLAY factors."""
    from factor_evaluation.admission import (
        AdmissionGateCheck,
        BatchAdmissionResult,
        FactorAdmissionResult,
        export_admitted_factors_manifest,
    )

    res = FactorAdmissionResult(
        factor_name="ovl_fast_alpha",
        admitted=True,
        route="ENTRY_OVERLAY",
        gates=(
            AdmissionGateCheck("gate6_long_only_tradability", False, -0.02, 0.0, "20d failed"),
            AdmissionGateCheck("gate6_overlay_tradability", True, 0.08, 0.0, "5d passed"),
        ),
        non_overlapping_icir=0.25,
        first_half_ic=0.01,
        second_half_ic=0.01,
        half_life_days=5.0,
        max_library_corr=0.10,
        lifecycle_state="ACTIVE",
        effective_direction=1,
        non_overlapping_pvalue=0.42,
        short_horizon_pvalue=0.002,
    )
    summary = pd.DataFrame([{"factor_name": "ovl_fast_alpha", "fdr_q": 0.004}])
    batch = BatchAdmissionResult(
        results={"ovl_fast_alpha": res},
        summary=summary,
        main_pool=(),
        gate_only=(),
        entry_overlay=("ovl_fast_alpha",),
        regime_scoped=(),
        conditional_regime=(),
        rejected=(),
    )
    manifest = export_admitted_factors_manifest(batch, factor_compute_commit="abcde12", include_metrics=True)
    entry = manifest["factors"]["ovl_fast_alpha"]
    assert entry["gate6_pass"] is True
    assert entry["raw_p"] == pytest.approx(0.002)
    assert entry["q_value"] == pytest.approx(0.004)


def test_r13_purged_oos_split_rejects_nat_and_tz_aware() -> None:
    """13E: purged_oos_split must fail closed on NaT split_date or timezone-aware inputs."""
    from factor_evaluation.research import purged_oos_split

    dates = pd.bdate_range("2020-01-02", periods=60)
    tz_dates = pd.bdate_range("2020-01-02", periods=60, tz="UTC")

    with pytest.raises(ValueError, match="NaT"):
        purged_oos_split(dates, pd.NaT, horizon=5)
    with pytest.raises(ValueError, match="timezone-naive"):
        purged_oos_split(tz_dates, "2020-02-15", horizon=5)
    with pytest.raises(ValueError, match="timezone-naive"):
        purged_oos_split(dates, pd.Timestamp("2020-02-15", tz="UTC"), horizon=5)


def test_r14_framework_timestamp_and_dataframe_type_guards() -> None:
    """14A: Unified validate_naive_timestamp and expected_type='dataframe' fail closed across modules."""
    from factor_evaluation.hygiene import audit_pit_truncation, detect_zero_inflation
    from factor_evaluation.overfit import probability_of_backtest_overfitting

    dates = pd.bdate_range("2020-01-02", periods=40)
    df = pd.DataFrame(np.ones((40, 5)), index=dates, columns=[f"A{i}" for i in range(5)])
    s = pd.Series(np.ones(40), index=dates)

    # 1) validate_naive_timestamp rejects NaT and tz-aware strings across hygiene & screening
    with pytest.raises(ValueError, match="NaT"):
        audit_pit_truncation(df, df.iloc[:20], cutoff_date=pd.NaT)
    with pytest.raises(ValueError, match="timezone-naive"):
        audit_pit_truncation(df, df.iloc[:20], cutoff_date="2020-01-20T00:00:00Z")

    # 2) expected_type='dataframe' rejects bare Series uniformly
    with pytest.raises(TypeError, match="pandas DataFrame"):
        detect_zero_inflation(s)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="pandas DataFrame"):
        probability_of_backtest_overfitting(s, n_partitions=4)  # type: ignore[arg-type]
def test_r15_manifest_validator_rejects_blank_factor_name_and_valid_regime() -> None:
    """15B: validate_factor_manifest must reject blank factor keys and blank valid_regime."""
    from factor_evaluation.admission import compute_manifest_sha256, validate_factor_manifest

    def _signed(factors: dict) -> dict:
        m = {
            "schema_version": "factor_manifest/1.0",
            "factor_compute_commit": "abc1111",
            "factor_evaluation_commit": "def1111",
            "generated_at": "2026-12-23T00:00:00+00:00",
            "factors": factors,
        }
        m["manifest_sha256"] = compute_manifest_sha256(m)
        return m

    errs_blank = validate_factor_manifest(
        _signed({"   ": {"route": "MAIN_POOL", "direction": 1, "best_horizon": 20, "gate6_pass": True}})
    )
    assert any("blank factor name" in e for e in errs_blank)

    errs_vr = validate_factor_manifest(
        _signed({"f1": {"route": "REGIME_SCOPED", "direction": 1, "best_horizon": 20, "gate6_pass": True, "valid_regime": "  "}})
    )
    assert any("valid_regime" in e for e in errs_vr)


def test_r16_orthogonality_capacity_and_phase_invariants() -> None:
    """16A: factor_correlation_matrix returns NaN (not 0.0) for disjoint/uncomputable k>=2 pairs;
    capacity_stress rejects boolean trade_value; evaluate_rebalance_phases rejects phase >= horizon."""
    from factor_evaluation.orthogonality import factor_correlation_matrix
    from factor_evaluation.portfolios import evaluate_rebalance_phases
    from factor_evaluation.research import capacity_stress

    dates = pd.bdate_range("2020-01-02", periods=30)
    assets = [f"A{i:02d}" for i in range(15)]

    # 1) Two factors with zero finite overlap -> max_abs_correlation must be NaN (not 0.0)
    f_a = pd.DataFrame(np.nan, index=dates, columns=assets)
    f_b = pd.DataFrame(np.nan, index=dates, columns=assets)
    f_a.iloc[:10, :] = np.arange(15, dtype=float)
    f_b.iloc[20:, :] = np.arange(15, dtype=float)
    corr_res = factor_correlation_matrix({"a": f_a, "b": f_b}, min_cross_section=5)
    assert np.isnan(corr_res.max_abs_correlation["a"])
    assert np.isnan(corr_res.max_abs_correlation["b"])

    # 2) capacity_stress rejects boolean trade_value
    adv = pd.DataFrame(1e7, index=dates, columns=assets)
    reb_bool = pd.DataFrame(
        {"trade_value": [True, False]},
        index=pd.MultiIndex.from_tuples([(dates[0], "A00"), (dates[1], "A01")], names=["date", "symbol"]),
    )
    with pytest.raises(TypeError, match="real numeric dtype"):
        capacity_stress(reb_bool, adv=adv, capital=1e6, participation_limit=0.1)

    # 3) evaluate_rebalance_phases rejects phase >= horizon
    f_ok = pd.DataFrame(np.ones((30, 15)), index=dates, columns=assets)
    r_ok = pd.DataFrame(0.0, index=dates, columns=assets)
    e_ok = pd.DataFrame(True, index=dates, columns=assets)
    bm = pd.Series(0.0, index=dates)
    with pytest.raises(ValueError, match="must be < horizon"):
        evaluate_rebalance_phases(
            f_ok,
            asset_returns=r_ok,
            eligible=e_ok,
            horizon=5,
            benchmark_returns=bm,
            phases=[0, 5],
        )


def test_r17_checkpoint_reload_fail_closed_and_duplicate_rebalances_cols(tmp_path) -> None:
    """17A: audit_factor_stream must fail closed (not bypass Gate 4 dedup) when a checkpointed
    admitted factor fails to reload under isolate_candidate_errors=True; capacity_stress must
    reject duplicate column labels in rebalances with ValueError."""
    import json

    from factor_evaluation.admission import (
        AdmissionGateCheck,
        FactorAdmissionResult,
        audit_factor_stream,
    )
    from factor_evaluation.research import capacity_stress

    dates = pd.bdate_range("2020-01-02", periods=30)
    assets = [f"A{i:02d}" for i in range(15)]

    # 1) capacity_stress rejects duplicate columns instead of raising AttributeError
    adv = pd.DataFrame(1e7, index=dates, columns=assets)
    reb_dup = pd.DataFrame(
        [[100.0, 200.0]],
        index=pd.MultiIndex.from_tuples([(dates[0], "A00")], names=["date", "symbol"]),
        columns=["trade_value", "trade_value"],
    )
    with pytest.raises(ValueError, match="duplicate labels"):
        capacity_stress(reb_dup, adv=adv, capital=1e6, participation_limit=0.1)

    # 2) audit_factor_stream checkpoint reload failure must fail closed (REJECT)
    close = pd.DataFrame(10.0, index=dates, columns=assets)
    eligible = pd.DataFrame(True, index=dates, columns=assets)
    ckpt = tmp_path / "r17_reload_fail.jsonl"
    cached_admitted = FactorAdmissionResult(
        factor_name="ghost_admitted",
        admitted=True,
        route="MAIN_POOL",
        gates=(AdmissionGateCheck("gate1_ic", True, 0.8, 0.5, "ok"),),
        non_overlapping_icir=1.2,
        first_half_ic=0.05,
        second_half_ic=0.05,
        half_life_days=20.0,
        max_library_corr=0.0,
        lifecycle_state="HEALTHY",
        effective_direction=1,
        non_overlapping_pvalue=0.001,
    )
    ckpt.write_text(json.dumps(cached_admitted.to_dict(), allow_nan=False) + "\n", encoding="utf-8")

    def _broken_loader(name: str) -> pd.DataFrame:
        raise FileNotFoundError(f"missing panel for {name}")

    with pytest.warns(UserWarning, match="failing closed"):
        out = audit_factor_stream(
            factor_names=["ghost_admitted"],
            loader=_broken_loader,
            close=close,
            eligible=eligible,
            checkpoint_path=ckpt,
            isolate_candidate_errors=True,
            fdr_alpha=0.05,
        )
    assert out.results["ghost_admitted"].admitted is False
    assert out.results["ghost_admitted"].route == "REJECT"
    assert "ghost_admitted" in out.rejected


def test_r18_library_r2_active_subset_float32_overflow_cli_complex_and_grid_contracts(tmp_path) -> None:
    """18A: _max_library_r2 must not be blinded by a shorter-history library peer;
    _compact_panel_frame must not overflow large float64 panels to inf;
    evaluate_rebalance_phases/stress_test_portfolios must reject empty/duplicate grids."""
    from factor_evaluation.admission import _compact_panel_frame, _max_library_r2
    from factor_evaluation.portfolios import evaluate_rebalance_phases, stress_test_portfolios

    dates = pd.bdate_range("2020-01-02", periods=40)
    assets = [f"A{i:02d}" for i in range(25)]
    rng = np.random.default_rng(1801)
    a_df = pd.DataFrame(rng.standard_normal((40, 25)), index=dates, columns=assets)
    b_df = pd.DataFrame(rng.standard_normal((40, 25)), index=dates, columns=assets)
    # Younger peer C covers only the last 3 days (disjoint from first 37 days)
    c_df = pd.DataFrame(rng.standard_normal((3, 25)), index=dates[-3:], columns=assets)
    # Candidate is an exact 50/50 linear clone of A + B across all 40 days
    clone_df = 0.7071 * a_df + 0.7071 * b_df
    elig = pd.DataFrame(True, index=dates, columns=assets)

    # 1) _max_library_r2 must detect R^2 ~ 1.0 even though peer C only exists on 3 days
    r2 = _max_library_r2(clone_df, {"a": a_df, "b": b_df, "c_young": c_df}, elig, min_cross_section=10)
    assert r2 > 0.90, f"Younger library peer blinded _max_library_r2: got {r2}"

    # 2) _compact_panel_frame must preserve float64 instead of overflowing >3.4e38 to +inf
    huge_df = pd.DataFrame(1e40, index=dates[:5], columns=assets[:5], dtype=np.float64)
    compacted = _compact_panel_frame(huge_df)
    assert np.all(np.isfinite(compacted.to_numpy(dtype=np.float64)))
    assert compacted.to_numpy().dtype == np.float64

    # 3) evaluate_rebalance_phases & stress_test_portfolios reject empty/duplicate grids
    r_ok = pd.DataFrame(0.0, index=dates, columns=assets)
    bm = pd.Series(0.0, index=dates)
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_rebalance_phases(
            a_df, asset_returns=r_ok, eligible=elig, horizon=5, benchmark_returns=bm, phases=[]
        )
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_rebalance_phases(
            a_df, asset_returns=r_ok, eligible=elig, horizon=5, benchmark_returns=bm, phases=[0, 0]
        )
    with pytest.raises(ValueError, match="non-empty"):
        stress_test_portfolios(
            a_df,
            asset_returns=r_ok,
            eligible=elig,
            decision_dates=dates[::5],
            benchmark_returns=bm,
            cost_multipliers=(),
        )
    with pytest.raises(ValueError, match="non-empty"):
        stress_test_portfolios(
            a_df,
            asset_returns=r_ok,
            eligible=elig,
            decision_dates=dates[::5],
            benchmark_returns=bm,
            entry_shifts=(),
        )


def test_r19_unified_seed_rebalance_dates_and_multi_cutoff_early_validation() -> None:
    """19A: All RNG-seeded public APIs (placebo_test, block_bootstrap_stress, ablation_compare)
    must reject bool/negative seeds via validate_int; placebo_test must reject NaT rebalance_dates;
    audit_pit_truncation_multi_cutoff must validate atol and full_output before empty early return."""
    from factor_evaluation.hygiene import audit_pit_truncation_multi_cutoff
    from factor_evaluation.overfit import block_bootstrap_stress, placebo_test
    from factor_evaluation.research import ablation_compare

    dates = pd.bdate_range("2020-01-02", periods=40)
    assets = [f"A{i:02d}" for i in range(15)]
    rng = np.random.default_rng(1909)
    f_ok = pd.DataFrame(rng.standard_normal((40, 15)), index=dates, columns=assets)
    r_ok = pd.DataFrame(rng.normal(0.0005, 0.01, (40, 15)), index=dates, columns=assets)
    e_ok = pd.DataFrame(True, index=dates, columns=assets)
    bm = pd.Series(rng.normal(0.0002, 0.01, 40), index=dates)

    # 1) block_bootstrap_stress rejects bool/negative seed
    with pytest.raises(TypeError, match="seed"):
        block_bootstrap_stress(bm, block_length=5, n_paths=50, seed=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seed"):
        block_bootstrap_stress(bm, block_length=5, n_paths=50, seed=-1)

    # 2) placebo_test rejects bool/negative seed and NaT rebalance_dates
    with pytest.raises(TypeError, match="seed"):
        placebo_test(bm, r_ok, e_ok, dates[::10], n_holdings=5, n_trials=10, seed=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seed"):
        placebo_test(bm, r_ok, e_ok, dates[::10], n_holdings=5, n_trials=10, seed=-1)
    bad_rebal = pd.DatetimeIndex([dates[0], pd.NaT, dates[10]])
    with pytest.raises(ValueError, match="NaT"):
        placebo_test(bm, r_ok, e_ok, bad_rebal, n_holdings=5, n_trials=10, seed=42)

    # 3) ablation_compare rejects bool/negative seed even on identical baseline/candidate
    with pytest.raises(TypeError, match="seed"):
        ablation_compare(
            f_ok, f_ok, forward_returns=r_ok, eligible=e_ok, entry_shift=0, horizon=1,
            method="rank", min_observations=5, min_dates=10, groups=5, nw_lags=0,
            seed=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="seed"):
        ablation_compare(
            f_ok, f_ok, forward_returns=r_ok, eligible=e_ok, entry_shift=0, horizon=1,
            method="rank", min_observations=5, min_dates=10, groups=5, nw_lags=0, seed=-5,
        )

    # 4) audit_pit_truncation_multi_cutoff validates atol & full_output even when truncated_outputs={}
    with pytest.raises(ValueError, match="atol"):
        audit_pit_truncation_multi_cutoff(f_ok, {}, atol=float("nan"))
    with pytest.raises(TypeError, match="atol"):
        audit_pit_truncation_multi_cutoff(f_ok, {}, atol=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="real numeric dtype"):
        audit_pit_truncation_multi_cutoff(e_ok, {}, atol=1e-12)


def test_r20_staggered_insolvency_preserves_terminal_nav_and_total_return() -> None:
    """20A: When a staggered_factor_portfolios tranche hits INSOLVENT, the composite path must
    preserve terminal net_nav=0.0 and finite gross_nav so summarize_portfolios reports
    total_return=-1.0 and max_drawdown=-1.0 symmetrically with factor_portfolios."""
    from factor_evaluation.performance import summarize_portfolios
    from factor_evaluation.portfolios import staggered_factor_portfolios

    dates = pd.bdate_range("2020-01-02", periods=30)
    assets = [f"A{i:02d}" for i in range(15)]
    rng = np.random.default_rng(2020)
    f_ok = pd.DataFrame(rng.standard_normal((30, 15)), index=dates, columns=assets)
    r_crash = pd.DataFrame(0.001, index=dates, columns=assets)
    r_crash.iloc[12, :] = -1.0  # total wipeout
    e_ok = pd.DataFrame(True, index=dates, columns=assets)
    bm = pd.Series(0.0, index=dates)

    pf = staggered_factor_portfolios(
        f_ok,
        asset_returns=r_crash,
        eligible=e_ok,
        rebalance_every=10,
        n_tranches=2,
        entry_shift=1,
        groups=5,
        min_members=2,
        direction="high",
        benchmark_returns=bm,
    )
    summ = summarize_portfolios(pf, periods_per_year=252, risk_free_annual=0.0, min_periods=2)
    assert (summ["path_reason"] == "INSOLVENT").all()
    assert np.allclose(summ["total_return"].to_numpy(dtype=float), -1.0)
    assert np.allclose(summ["max_drawdown"].to_numpy(dtype=float), -1.0)
    assert np.all(np.isfinite(summ["gross_total_return"].to_numpy(dtype=float)))


def test_r21_entry_overlay_blocks_single_segment_burst_poison() -> None:
    """21A: ENTRY_OVERLAY must enforce max_segment_share so a single-segment midpoint-straddling
    burst poison factor cannot bypass 3-segment concentration guards."""
    rng = np.random.default_rng(123)
    n_days, n_assets = 360, 40
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    assets = [f"A{i:02d}" for i in range(n_assets)]

    daily_ret = rng.normal(0.0, 0.015, (n_days, n_assets))
    sig = rng.normal(0.0, 1.0, (n_days, n_assets))
    for t in range(130, 230):
        daily_ret[t + 2] += 0.025 * sig[t]
        if t + 7 < n_days:
            daily_ret[t + 7] -= 0.022 * sig[t]

    close = pd.DataFrame(10.0 * np.exp(np.cumsum(daily_ret, axis=0)), index=dates, columns=assets)
    elig = pd.DataFrame(True, index=dates, columns=assets)
    factor = pd.DataFrame(sig, index=dates, columns=assets)

    res = audit_factor_admission(
        "r21_burst_overlay_poison",
        factor,
        close,
        eligible=elig,
        primary_horizon=20,
        horizons=(5, 10, 20),
        direction=1,
        buy_cost_bps=0.0,
        sell_cost_bps=0.0,
        max_segment_share=0.75,
    )
    assert res.admitted is False
    assert res.route == "REJECT"


def test_r21_gate1_blocks_untradable_padding_low_tradable_coverage() -> None:
    """21B: Gate 1 must evaluate effective coverage on the tradable subset when tradable is
    provided, blocking poison factors that pad coverage on untradable stocks."""
    rng = np.random.default_rng(2102)
    n_days, n_assets = 300, 40
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    assets = [f"S{i:02d}" for i in range(n_assets)]

    close = pd.DataFrame(
        10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, (n_days, n_assets)), axis=0)),
        index=dates,
        columns=assets,
    )
    elig = pd.DataFrame(True, index=dates, columns=assets)
    # 75% of stocks untradable, 25% tradable; poison populates all untradable stocks (75% overall)
    # but only 20% of tradable stocks (well below min_coverage=0.70).
    tradable = pd.DataFrame(False, index=dates, columns=assets)
    tradable.iloc[:, :10] = True
    factor = pd.DataFrame(np.nan, index=dates, columns=assets)
    factor.iloc[:, 10:] = rng.normal(0.0, 1.0, (n_days, 30))  # untradable padding
    factor.iloc[:, :2] = rng.normal(0.0, 1.0, (n_days, 2))    # 20% of tradable

    res = audit_factor_admission(
        "r21_untradable_padding_poison",
        factor,
        close,
        eligible=elig,
        tradable=tradable,
        min_coverage=0.70,
        min_cross_section=2,
    )
    g1 = next(g for g in res.gates if g.name == "gate1_coverage")
    assert g1.passed is False
    assert g1.metric_value < 0.30
    assert res.admitted is False
    assert res.route == "REJECT"


def test_r21_stream_vs_batch_priority_dedup_and_offset_precision_parity() -> None:
    """21C: audit_factor_stream must match audit_factor_batch in (1) descending ICIR dedup
    priority regardless of input order and (2) float64 precision preservation on large-offset
    panels (1e8 + x) so Gate 4 deduplication cannot be bypassed via float32 collapse."""
    from factor_evaluation.admission import audit_factor_batch

    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2022-01-03", periods=400)
    assets = [f"S{i:02d}" for i in range(40)]
    close = pd.DataFrame(
        10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, (400, 40)), axis=0)),
        index=dates,
        columns=assets,
    )
    elig = pd.DataFrame(True, index=dates, columns=assets)
    fwd20 = close.shift(-21) / close.shift(-1) - 1.0
    sig = fwd20.fillna(0.0)
    f_strong = sig + pd.DataFrame(rng.normal(0.0, 0.06, (400, 40)), index=dates, columns=assets)
    f_weak = f_strong + pd.DataFrame(rng.normal(0.0, 0.04, (400, 40)), index=dates, columns=assets)

    # 1. Priority-order dedup parity when weak arrives before strong
    batch = audit_factor_batch(
        {"f_weak": f_weak, "f_strong": f_strong},
        close,
        eligible=elig,
        fdr_method="BY",
        fdr_alpha=0.05,
        buy_cost_bps=0.0,
        sell_cost_bps=0.0,
    )
    panels = {"f_weak": f_weak, "f_strong": f_strong}
    stream = audit_factor_stream(
        ["f_weak", "f_strong"],
        lambda n: panels[n],
        close,
        eligible=elig,
        fdr_method="BY",
        fdr_alpha=0.05,
        buy_cost_bps=0.0,
        sell_cost_bps=0.0,
    )
    assert stream.main_pool == batch.main_pool == ("f_strong",)
    assert stream.rejected == batch.rejected == ("f_weak",)
    for name in ("f_strong", "f_weak"):
        assert np.isclose(
            stream.results[name].non_overlapping_icir,
            batch.results[name].non_overlapping_icir,
            rtol=1e-12,
        )
        assert np.isclose(
            stream.results[name].non_overlapping_tstat,
            batch.results[name].non_overlapping_tstat,
            rtol=1e-12,
        )
        assert np.isclose(
            stream.results[name].half_life_days,
            batch.results[name].half_life_days,
            rtol=1e-12,
        )

    # 2. Large-offset panel (1e8 + x) must not collapse cross-sectional ranks in float32
    f_off_a = 1e8 + f_strong
    f_off_b = 1e8 + f_strong + pd.DataFrame(rng.normal(0.0, 0.001, (400, 40)), index=dates, columns=assets)
    batch_off = audit_factor_batch(
        {"fa": f_off_a, "fb": f_off_b},
        close,
        eligible=elig,
        fdr_method="BY",
        fdr_alpha=0.05,
        buy_cost_bps=0.0,
        sell_cost_bps=0.0,
    )
    panels_off = {"fa": f_off_a, "fb": f_off_b}
    stream_off = audit_factor_stream(
        ["fa", "fb"],
        lambda n: panels_off[n],
        close,
        eligible=elig,
        fdr_method="BY",
        fdr_alpha=0.05,
        buy_cost_bps=0.0,
        sell_cost_bps=0.0,
    )
    assert stream_off.main_pool == batch_off.main_pool
    assert stream_off.rejected == batch_off.rejected
    assert len(stream_off.main_pool) == 1
    assert len(stream_off.rejected) == 1


def test_r21_manifest_validator_fail_closed_nan_without_sha_and_strict_types() -> None:
    """21D: validate_factor_manifest must reject NaN/Inf even when require_sha256=False and
    must reject float direction/regime_affinity, non-positive eval_window_days, and non-numeric metrics."""
    from factor_evaluation.admission import compute_manifest_sha256, validate_factor_manifest

    # 1. NaN inside manifest when require_sha256=False and manifest_sha256 is absent
    mf_nan = {
        "schema_version": "factor_manifest/1.1",
        "factors": {
            "f_ok": {"route": "MAIN_POOL", "direction": 1, "best_horizon": 20, "icir": float("nan")},
        },
    }
    errs_nan = validate_factor_manifest(mf_nan, require_sha256=False)
    assert errs_nan, "Expected fail-closed error for NaN when require_sha256=False"

    # 2. Float direction=1.0, float regime_affinity=1.0, negative eval_window_days, string icir
    mf_types = {
        "schema_version": "factor_manifest/1.1",
        "factors": {
            "f_ok": {
                "route": "MAIN_POOL",
                "direction": 1.0,
                "best_horizon": 20,
                "regime_affinity": 1.0,
                "eval_window_days": -5,
                "icir": "0.8",
            },
        },
    }
    mf_types["manifest_sha256"] = compute_manifest_sha256(mf_types)
    errs_types = validate_factor_manifest(mf_types)
    assert any("direction" in e for e in errs_types)
    assert any("regime_affinity" in e for e in errs_types)
    assert any("eval_window_days" in e for e in errs_types)
    assert any("icir" in e for e in errs_types)


def test_r21_statistical_boundaries_no_warning_and_never_pass() -> None:
    """21E: Short samples, insufficient cross-sections, constant and near-constant factors must
    emit zero RuntimeWarning/FutureWarning and never receive PASS/admitted=True."""
    rng = np.random.default_rng(2105)
    dates_short = pd.bdate_range("2024-01-02", periods=5)
    assets_small = [f"A{i}" for i in range(4)]
    c_short = pd.DataFrame(
        10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, (5, 4)), axis=0)),
        index=dates_short,
        columns=assets_small,
    )
    e_short = pd.DataFrame(True, index=dates_short, columns=assets_small)
    f_short = pd.DataFrame(rng.normal(0.0, 1.0, (5, 4)), index=dates_short, columns=assets_small)
    r_short = audit_factor_admission(
        "f_short", f_short, c_short, eligible=e_short, min_cross_section=2
    )
    assert r_short.admitted is False and r_short.route == "REJECT"

    dates = pd.bdate_range("2023-01-02", periods=260)
    assets = [f"A{i:02d}" for i in range(30)]
    close = pd.DataFrame(
        10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, (260, 30)), axis=0)),
        index=dates,
        columns=assets,
    )
    elig = pd.DataFrame(True, index=dates, columns=assets)

    f_const = pd.DataFrame(1.0, index=dates, columns=assets)
    f_near_const = pd.DataFrame(1.0 + 1e-16 * rng.normal(0.0, 1.0, (260, 30)), index=dates, columns=assets)
    f_sparse_cs = pd.DataFrame(np.nan, index=dates, columns=assets)
    f_sparse_cs.iloc[:, :3] = rng.normal(0.0, 1.0, (260, 3))

    for name, f_df in (
        ("f_const", f_const),
        ("f_near_const", f_near_const),
        ("f_sparse_cs", f_sparse_cs),
    ):
        res = audit_factor_admission(name, f_df, close, eligible=elig, min_cross_section=10)
        assert res.admitted is False and res.route == "REJECT"


def test_r22_01_gate4_blocks_untradable_dilution_clone_attack() -> None:
    """22A: A clone matching an existing factor on tradable stocks while flipping sign on
    untradable stocks must be blocked by Gate 4 (both existing_library and intra-batch/stream)."""
    t_len, n_assets = 600, 60
    dates = pd.bdate_range("2020-01-01", periods=t_len)
    assets = [f"S{i:02d}" for i in range(n_assets)]
    rng = np.random.default_rng(2201)
    signal = rng.normal(0.0, 1.0, (t_len, n_assets))
    for t in range(1, t_len):
        signal[t] = 0.85 * signal[t - 1] + 0.15 * signal[t]
    daily_r = np.zeros((t_len, n_assets))
    for t in range(2, t_len):
        daily_r[t] = 0.002 * signal[t - 2] + rng.normal(0.0, 0.015, n_assets)
    close = pd.DataFrame(100.0 * np.cumprod(1.0 + daily_r, axis=0), index=dates, columns=assets)
    elig = pd.DataFrame(True, index=dates, columns=assets)
    trad_arr = rng.random((t_len, n_assets)) > 0.30
    tradable = pd.DataFrame(trad_arr, index=dates, columns=assets)
    base_f = pd.DataFrame(signal, index=dates, columns=assets)
    trad_entry = np.zeros_like(trad_arr)
    trad_entry[:-1] = trad_arr[1:]
    clone_f = pd.DataFrame(np.where(trad_entry, signal, -signal), index=dates, columns=assets)

    res_base = audit_factor_admission("base", base_f, close, eligible=elig, tradable=tradable)
    assert res_base.admitted is True

    # 1. Against existing_library
    res_clone = audit_factor_admission(
        "clone", clone_f, close, eligible=elig, tradable=tradable, existing_library={"base": base_f}
    )
    assert res_clone.admitted is False and res_clone.route == "REJECT"
    assert res_clone.max_library_corr >= 0.99

    # 2. Intra-batch and intra-stream dedup
    b_res = audit_factor_batch(
        {"base": base_f, "clone": clone_f},
        close,
        eligible=elig,
        tradable=tradable,
        fdr_method="BY",
        fdr_alpha=0.05,
    )
    s_res = audit_factor_stream(
        ["base", "clone"],
        lambda n: {"base": base_f, "clone": clone_f}[n],
        close,
        eligible=elig,
        tradable=tradable,
        fdr_method="BY",
        fdr_alpha=0.05,
    )
    assert len(b_res.rejected) == 1
    assert len(s_res.rejected) == 1
    assert b_res.rejected == s_res.rejected


def test_r22_02_compact_panel_frame_preserves_mixed_scale_row_precision() -> None:
    """22B: _compact_panel_frame must check row-wise cross-sectional dynamic range so an early
    low-offset row cannot mask a later high-offset row and trigger float32 collapse."""
    from factor_evaluation.admission import _compact_panel_frame

    dates = pd.bdate_range("2020-01-01", periods=20)
    assets = [f"A{i:02d}" for i in range(30)]
    arr = np.zeros((20, 30), dtype=np.float64)
    arr[0, :] = np.linspace(0.0, 1.0, 30)
    for t in range(1, 20):
        arr[t, :] = 1e7 + np.linspace(0.0, 0.05, 30)
    df_mixed = pd.DataFrame(arr, index=dates, columns=assets)
    comp = _compact_panel_frame(df_mixed)
    assert comp.dtypes.iloc[0] == np.float64
    assert len(np.unique(comp.iloc[1])) == 30


def test_r22_03_batch_and_stream_disjoint_candidate_parity() -> None:
    """22C: audit_factor_batch and audit_factor_stream must handle disjoint candidates
    identically (REJECT with gate1_coverage) regardless of isolate_candidate_errors."""
    dates = pd.bdate_range("2020-01-01", periods=40)
    dates_disjoint = pd.bdate_range("2025-01-01", periods=40)
    assets = [f"A{i:02d}" for i in range(20)]
    close = pd.DataFrame(100.0, index=dates, columns=assets)
    elig = pd.DataFrame(True, index=dates, columns=assets)
    f_dis = pd.DataFrame(1.0, index=dates_disjoint, columns=assets)

    b_res = audit_factor_batch({"dis": f_dis}, close, eligible=elig, isolate_candidate_errors=False)
    s_res = audit_factor_stream(
        ["dis"], lambda _: f_dis, close, eligible=elig, isolate_candidate_errors=False
    )
    assert b_res.results["dis"].route == "REJECT"
    assert s_res.results["dis"].route == "REJECT"
    assert b_res.results["dis"].gates[0].name == "gate1_coverage"
    assert s_res.results["dis"].gates[0].name == "gate1_coverage"


def test_r22_04_validate_factor_manifest_conditional_fields() -> None:
    """22D: validate_factor_manifest must fail closed on invalid conditional_icir_by_regime
    and conditional_audit_meta payloads."""
    from factor_evaluation.admission import compute_manifest_sha256, validate_factor_manifest

    bad_cir = {
        "schema_version": "factor_manifest/1.1",
        "factors": {
            "f1": {
                "route": "CONDITIONAL_REGIME",
                "gate6_pass": True,
                "direction": 1,
                "best_horizon": 20,
                "target_regimes": ["bull"],
                "conditional_icir_by_regime": {"bull": "bad", "bear": True, " ": 0.5},
                "conditional_audit_meta": "not_an_object",
            }
        },
    }
    bad_cir["manifest_sha256"] = compute_manifest_sha256(bad_cir)
    errs = validate_factor_manifest(bad_cir)
    assert any("conditional_icir_by_regime" in e for e in errs)
    assert any("conditional_audit_meta" in e for e in errs)

    bad_cir_type = {
        "schema_version": "factor_manifest/1.1",
        "factors": {
            "f1": {
                "route": "CONDITIONAL_REGIME",
                "gate6_pass": True,
                "direction": 1,
                "best_horizon": 20,
                "target_regimes": ["bull"],
                "conditional_icir_by_regime": "not_a_dict",
            }
        },
    }
    bad_cir_type["manifest_sha256"] = compute_manifest_sha256(bad_cir_type)
    assert any("conditional_icir_by_regime" in e for e in validate_factor_manifest(bad_cir_type))


def test_r22_05_checkpoint_deserialization_fail_closed(tmp_path: Path) -> None:
    """22E: Corrupted/forged checkpoint JSONL records with contradictory admitted/route or
    invalid effective_direction must fail closed instead of silently coercing."""
    dates = pd.bdate_range("2020-01-01", periods=30)
    assets = [f"A{i:02d}" for i in range(15)]
    close = pd.DataFrame(100.0, index=dates, columns=assets)
    elig = pd.DataFrame(True, index=dates, columns=assets)
    fac = pd.DataFrame(np.arange(450, dtype=float).reshape(30, 15), index=dates, columns=assets)

    for bad_rec in (
        {"factor_name": "f1", "admitted": True, "route": "REJECT", "effective_direction": 1, "gates": []},
        {"factor_name": "f1", "admitted": True, "route": "MAIN_POOL", "effective_direction": 0, "gates": []},
        {"factor_name": "f1", "admitted": True, "route": "BOGUS", "effective_direction": 1, "gates": []},
    ):
        ckpt = tmp_path / "bad_ckpt.jsonl"
        ckpt.write_text(json.dumps(bad_rec) + "\n", encoding="utf-8")
        with pytest.raises(ValueError):
            audit_factor_stream(["f1"], lambda _: fac, close, eligible=elig, checkpoint_path=ckpt)


def test_r22_06_scale_relative_near_constant_attribution_and_nullable_validation() -> None:
    """22F: pure_factor_returns must not amplify float64 rounding noise on huge-offset
    near-constant factors, and validate_and_sort_time_series must handle nullable Int64/Float64."""
    from factor_evaluation._validate import validate_and_sort_time_series
    from factor_evaluation.attribution import pure_factor_returns

    rng = np.random.default_rng(2206)
    dates = pd.bdate_range("2020-01-01", periods=50)
    assets = [f"A{i:02d}" for i in range(40)]
    ret = pd.DataFrame(rng.normal(0.0, 0.02, (50, 40)), index=dates, columns=assets)
    near_const = pd.DataFrame(1e12 + 1e-3 * ret.to_numpy(), index=dates, columns=assets)
    res = pure_factor_returns(near_const, ret)
    assert res.n_dates == 0
    assert res.pure_sharpe == 0.0

    s_null = pd.Series([1, pd.NA, 3], index=dates[:3], dtype="Int64")
    out = validate_and_sort_time_series(s_null, "s_null", expected_type="series")
    assert len(out) == 3


def test_r23_01_near_constant_spearman_corr_matrix_returns_nan() -> None:
    """23A: factor_correlation_matrix(method='spearman') must check is_constant_1d before
    ranking so near-constant float64 dust (1e12 + 1e-4*i) returns NaN, matching spearman_1d
    and method='pearson' instead of amplifying ULP noise into corr=1.0."""
    from factor_evaluation import factor_correlation_matrix, spearman_1d

    dates = pd.date_range("2024-01-01", periods=20, freq="B")
    assets = [f"S{i:02d}" for i in range(20)]
    row = 1e12 + 1e-4 * np.arange(20, dtype=np.float64)
    assert np.isnan(spearman_1d(row, row))

    df1 = pd.DataFrame(np.tile(row, (20, 1)), index=dates, columns=assets)
    df2 = pd.DataFrame(np.tile(row, (20, 1)), index=dates, columns=assets)
    # Test both identical-mask fast path and mismatched-mask pairwise path
    df2_miss = df2.copy()
    df2_miss.iloc[0, 0] = np.nan

    res_fast = factor_correlation_matrix({"a": df1, "b": df2}, method="spearman")
    assert np.isnan(res_fast.correlation_matrix.loc["a", "b"])
    assert res_fast.redundant_pairs == ()

    res_pair = factor_correlation_matrix({"a": df1, "b": df2_miss}, method="spearman")
    assert np.isnan(res_pair.correlation_matrix.loc["a", "b"])
    assert res_pair.redundant_pairs == ()


def test_r23_02_pbo_constant_returns_no_catastrophic_cancellation() -> None:
    """23B: probability_of_backtest_overfitting must shift returns before computing
    block variance so exact constant columns ([0.001, 0.002, 0.003, 0.004]) do not
    suffer catastrophic cancellation (sd=5.3e-11) that flips PBO from 1.0 to 0.0."""
    from factor_evaluation import probability_of_backtest_overfitting

    dates = pd.date_range("2024-01-01", periods=40, freq="B")
    df = pd.DataFrame(
        np.tile([0.001, 0.002, 0.003, 0.004], (40, 1)),
        index=dates,
        columns=["C0", "C1", "C2", "C3"],
    )
    res = probability_of_backtest_overfitting(df, n_partitions=4)
    assert res.pbo == pytest.approx(1.0)
    assert not res.passes_red_line


def test_r23_03_near_constant_rank_gaussian_and_monotonicity() -> None:
    """23C: _rank_gaussian_1d and _spearman_monotonicity must guard with is_constant_1d
    so near-constant float64 dust is never amplified into normal scores or +1.0 monotonicity."""
    from factor_evaluation.admission import _rank_gaussian_1d, _spearman_monotonicity

    near_const_big = 1e12 + 1e-4 * np.arange(20, dtype=np.float64)
    rg = _rank_gaussian_1d(near_const_big)
    assert np.all(rg == 0.0)

    flat_q = np.array([0.05 + 1e-17 * i for i in range(5)], dtype=np.float64)
    assert _spearman_monotonicity(flat_q) == 0.0


def test_r23_04_duplicate_json_keys_rejected_in_manifest_cli_and_checkpoint(
    tmp_path: Path,
) -> None:
    """23D: Duplicate JSON keys in manifest files (verify-manifest CLI) or JSONL checkpoints
    must fail closed instead of silently overwriting earlier keys."""
    from factor_evaluation import compute_manifest_sha256
    from factor_evaluation.cli import main as cli_main

    base_manifest = {
        "schema_version": "factor_manifest/1.0",
        "factor_compute_commit": "abc1111",
        "factor_evaluation_commit": "def1111",
        "generated_at": "2026-12-27T00:00:00Z",
        "factors": {
            "f1": {
                "route": "MAIN_POOL",
                "direction": 1,
                "best_horizon": 20,
                "gate6_pass": True,
            }
        },
    }
    sha = compute_manifest_sha256(base_manifest)
    # Craft raw JSON with duplicate 'route' key ("REJECT" shadowed by "MAIN_POOL")
    smuggled_json = (
        '{"schema_version":"factor_manifest/1.0",'
        '"factor_compute_commit":"abc","factor_evaluation_commit":"def",'
        '"generated_at":"2026-12-27T00:00:00Z",'
        '"factors":{"f1":{"route":"REJECT","route":"MAIN_POOL",'
        '"direction":1,"best_horizon":20,"gate6_pass":true}},'
        f'"manifest_sha256":"{sha}"}}'
    )
    mpath = tmp_path / "smuggled_manifest.json"
    mpath.write_text(smuggled_json, encoding="utf-8")
    assert cli_main(["verify-manifest", str(mpath)]) == 2

    # Duplicate key in JSONL checkpoint must also fail closed
    dates = pd.date_range("2024-01-01", periods=60, freq="B")
    assets = [f"S{i:02d}" for i in range(20)]
    rng = np.random.default_rng(99)
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, (60, 20)), axis=0)), index=dates, columns=assets)
    elig = pd.DataFrame(True, index=dates, columns=assets)
    fac = pd.DataFrame(rng.normal(0, 1, (60, 20)), index=dates, columns=assets)
    ckpt = tmp_path / "dup_ckpt.jsonl"
    ckpt.write_text(
        '{"factor_name":"f1","admitted":false,"admitted":true,"route":"MAIN_POOL","effective_direction":1}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        audit_factor_stream(["f1"], lambda _: fac, close, eligible=elig, checkpoint_path=ckpt)


def test_r24_01_scale_invariant_constant_guards_across_overfit_attribution_and_fwl() -> None:
    """24A: Large-offset near-constant series (1e12 + 1e-4*i, std/|mean| < 1e-15) must be
    treated as constant across deflated_sharpe_ratio, _annualized_cagr_sharpe, _zero_vol_sharpe,
    attribution._const_safe_sharpe_and_t, and Gate 7 FWL non-rank neutralization."""
    from factor_evaluation import deflated_sharpe_ratio
    from factor_evaluation.admission import _neutralize_for_gate7
    from factor_evaluation.attribution import _const_safe_sharpe_and_t
    from factor_evaluation.overfit import _annualized_cagr_sharpe, _zero_vol_sharpe

    dates = pd.date_range("2024-01-01", periods=80, freq="B")
    near_const_1d = 1e12 + 1e-4 * np.arange(80, dtype=np.float64)

    dsr = deflated_sharpe_ratio(pd.Series(near_const_1d, index=dates), num_trials=10)
    assert np.isinf(dsr.observed_sharpe) and dsr.observed_sharpe > 0
    assert dsr.skewness == 0.0 and dsr.kurtosis == 3.0

    _, sh = _annualized_cagr_sharpe(near_const_1d, 252)
    assert np.isinf(sh) and sh > 0

    zvs = _zero_vol_sharpe(
        np.array([float(near_const_1d.mean())]),
        np.array([float(near_const_1d.std(ddof=1))]),
        float(np.sqrt(252.0)),
    )
    assert np.isinf(zvs[0]) and zvs[0] > 0

    t_val, sh_att, _ = _const_safe_sharpe_and_t(near_const_1d, 252)
    assert np.isinf(t_val) and np.isinf(sh_att)

    # Gate 7 FWL non-rank path must reject near-constant factor panel (all-NaN residual)
    assets = [f"S{i:02d}" for i in range(25)]
    fac_nc = pd.DataFrame(
        np.tile(1e12 + 1e-4 * np.arange(25, dtype=np.float64), (30, 1)),
        index=dates[:30],
        columns=assets,
    )
    elig = pd.DataFrame(True, index=dates[:30], columns=assets)
    style = pd.DataFrame(
        np.random.default_rng(0).normal(0, 1, (30, 25)),
        index=dates[:30],
        columns=assets,
    )
    resid = _neutralize_for_gate7(
        fac_nc, elig, style_controls={"size": style}, robust_rank=False
    )
    assert resid.isna().all().all()
