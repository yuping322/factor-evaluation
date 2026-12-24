"""Layer 1 data hygiene and signal-integrity diagnostics (zero SciPy)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from factor_evaluation._groups import spearman_1d
from factor_evaluation._validate import (
    validate_aligned_axes,
    validate_and_reindex_eligible,
    validate_and_sort_time_series,
    validate_eligible_frame,
    validate_float,
    validate_int,
    validate_naive_timestamp,
    validate_numeric_frame,
    validate_unique_axes,
    validate_wide_frame_axes,
)


@dataclass(frozen=True, slots=True)
class LeadLagDiagnosticResult:
    """Result of checking factor IC across negative (lead) and positive (lag) shifts."""

    ic_by_shift: dict[int, float]
    max_lead_abs_ic: float
    max_lag_abs_ic: float
    best_shift: int | None
    suspect_leakage: bool
    lead_lag_ratio: float


@dataclass(frozen=True, slots=True)
class PitTruncationAuditResult:
    """Result of auditing strict point-in-time truncation invariance."""

    cutoff_date: pd.Timestamp
    max_abs_diff: float
    n_changed_cells: int
    n_compared_cells: int
    passes: bool


@dataclass(frozen=True, slots=True)
class MultiCutoffPitAuditResult:
    """Result of auditing strict point-in-time truncation invariance across multiple cutoffs."""

    per_cutoff: tuple[PitTruncationAuditResult, ...]
    worst_cutoff: pd.Timestamp | None
    max_abs_diff: float
    total_changed_cells: int
    passes: bool


@dataclass(frozen=True, slots=True)
class ReturnPanelAuditResult:
    """Data-quality audit summary for a wide forward/period return panel."""

    n_dates: int
    n_assets: int
    nan_ratio: float
    zero_ratio: float
    extreme_count: int
    extreme_threshold: float
    min_return: float
    max_return: float
    has_infinite: bool
    has_below_minus_one: bool


@dataclass(frozen=True, slots=True)
class ZeroInflationResult:
    """Diagnostic for excessive zeros/ties collapsing cross-sectional signal rankability."""

    mean_zero_ratio: float
    max_zero_ratio: float
    mean_top_tie_ratio: float
    n_dates: int
    flagged: bool
    threshold: float
    pooled_zero_ratio: float = math.nan


@dataclass(frozen=True, slots=True)
class ScaleExposureResult:
    """Diagnostic for factor correlation with cross-sectional scale (e.g. log market cap)."""

    mean_corr: float
    max_abs_corr: float
    n_dates: int
    flagged: bool
    threshold: float


def signal_quality(
    factor: pd.DataFrame,
    *,
    eligible: pd.DataFrame,
    min_cross_section: int = 2,
) -> pd.DataFrame:
    """Compute per-date signal coverage, uniqueness, and cross-sectional persistence."""
    v_min_cs = validate_int(min_cross_section, "min_cross_section", min_value=2)
    dates, _ = validate_wide_frame_axes(factor, "factor")
    validate_wide_frame_axes(eligible, "eligible")
    validate_aligned_axes(factor, eligible, "factor", "eligible")
    f_arr = validate_numeric_frame(factor, "factor")
    e_arr = validate_eligible_frame(eligible, "eligible")

    n_dates = f_arr.shape[0]
    n_elig = np.zeros(n_dates, dtype=np.int64)
    n_fac = np.zeros(n_dates, dtype=np.int64)
    n_uniq = np.zeros(n_dates, dtype=np.int64)
    cov = np.full(n_dates, np.nan, dtype=np.float64)
    uniq_ratio = np.full(n_dates, np.nan, dtype=np.float64)
    autocorr = np.full(n_dates, np.nan, dtype=np.float64)
    unchanged = np.full(n_dates, np.nan, dtype=np.float64)

    for i in range(n_dates):
        u_mask = e_arr[i]
        x_mask = u_mask & ~np.isnan(f_arr[i])
        nu = int(u_mask.sum())
        nx = int(x_mask.sum())
        n_elig[i] = nu
        n_fac[i] = nx
        if nu > 0:
            cov[i] = nx / nu
        if nx > 0:
            vals = f_arr[i, x_mask]
            uq = int(np.unique(vals).size)
            n_uniq[i] = uq
            uniq_ratio[i] = uq / nx
        if i > 0:
            both = x_mask & e_arr[i - 1] & ~np.isnan(f_arr[i - 1])
            nb = int(both.sum())
            if nb > 0:
                cur_b = f_arr[i, both]
                prev_b = f_arr[i - 1, both]
                unchanged[i] = float(np.mean(cur_b == prev_b))
                if nb >= v_min_cs:
                    autocorr[i] = spearman_1d(prev_b, cur_b)

    return pd.DataFrame(
        {
            "n_eligible": n_elig,
            "n_factor": n_fac,
            "coverage": cov,
            "n_unique": n_uniq,
            "unique_ratio": uniq_ratio,
            "autocorr": autocorr,
            "unchanged_ratio": unchanged,
        },
        index=dates,
    )


def diagnose_lead_lag(
    factor: pd.DataFrame,
    period_returns: pd.DataFrame,
    *,
    eligible: pd.DataFrame | None = None,
    max_shift: int = 5,
    min_cross_section: int = 10,
    leak_ratio_threshold: float = 1.5,
) -> LeadLagDiagnosticResult:
    """Detect lookahead leakage by comparing IC at lead shifts (<0) vs lag shifts (>0).

    For shift ``s``, pairs ``factor.iloc[t]`` with ``period_returns.iloc[t + s]``.
    A clean causal signal should peak at ``s >= 1``; strong IC at ``s <= 0`` relative
    to ``s >= 1`` flags potential contemporaneous/future leakage.
    """
    v_max = validate_int(max_shift, "max_shift", min_value=1)
    v_min_cs = validate_int(min_cross_section, "min_cross_section", min_value=2)
    v_ratio = validate_float(leak_ratio_threshold, "leak_ratio_threshold", min_exclusive=0.0)
    factor = validate_and_sort_time_series(factor, "factor", expected_type="dataframe")
    period_returns = validate_and_sort_time_series(period_returns, "period_returns", expected_type="dataframe")
    if eligible is not None:
        validate_unique_axes(eligible, "eligible")

    common_dates = factor.index.intersection(period_returns.index)
    common_assets = factor.columns.intersection(period_returns.columns)
    if eligible is not None:
        common_dates = common_dates.intersection(eligible.index)
        common_assets = common_assets.intersection(eligible.columns)
    common_dates = common_dates.sort_values()
    if len(common_dates) < 3 or len(common_assets) < v_min_cs:
        return LeadLagDiagnosticResult({}, math.nan, math.nan, None, False, math.nan)

    f_arr = factor.reindex(index=common_dates, columns=common_assets).to_numpy(dtype=np.float64)
    r_arr = period_returns.reindex(index=common_dates, columns=common_assets).to_numpy(
        dtype=np.float64
    )
    e_arr = (
        validate_and_reindex_eligible(eligible, common_dates, common_assets, "eligible")
        if eligible is not None
        else np.ones((len(common_dates), len(common_assets)), dtype=bool)
    )

    t_len = len(common_dates)
    ic_by_shift: dict[int, float] = {}
    for s in range(-v_max, v_max + 1):
        f_start = max(0, -s)
        f_end = min(t_len, t_len - s)
        if f_end - f_start <= 0:
            ic_by_shift[s] = math.nan
            continue
        corrs: list[float] = []
        for t in range(f_start, f_end):
            tr = t + s
            mask = e_arr[t] & np.isfinite(f_arr[t]) & np.isfinite(r_arr[tr])
            if int(mask.sum()) >= v_min_cs:
                c = spearman_1d(f_arr[t, mask], r_arr[tr, mask])
                if math.isfinite(c):
                    corrs.append(c)
        ic_by_shift[s] = float(np.mean(corrs)) if corrs else math.nan

    lead_abs = [abs(ic_by_shift[s]) for s in range(-v_max, 1) if math.isfinite(ic_by_shift[s])]
    lag_abs = [abs(ic_by_shift[s]) for s in range(1, v_max + 1) if math.isfinite(ic_by_shift[s])]
    max_lead = max(lead_abs) if lead_abs else math.nan
    max_lag = max(lag_abs) if lag_abs else math.nan
    finite_items = [(s, abs(v)) for s, v in ic_by_shift.items() if math.isfinite(v)]
    best_shift = max(finite_items, key=lambda kv: kv[1])[0] if finite_items else None

    if math.isfinite(max_lead) and math.isfinite(max_lag) and max_lag > 1e-12:
        ratio = float(max_lead / max_lag)
        suspect = bool(ratio >= v_ratio and max_lead > 0.02)
    elif math.isfinite(max_lead) and max_lead > 0.02 and (
        not math.isfinite(max_lag) or max_lag <= 1e-12
    ):
        ratio = math.inf
        suspect = True
    else:
        ratio = math.nan
        suspect = False

    return LeadLagDiagnosticResult(
        ic_by_shift=ic_by_shift,
        max_lead_abs_ic=max_lead,
        max_lag_abs_ic=max_lag,
        best_shift=best_shift,
        suspect_leakage=suspect,
        lead_lag_ratio=ratio,
    )


def audit_pit_truncation(
    full_output: pd.DataFrame,
    truncated_output: pd.DataFrame,
    *,
    cutoff_date: pd.Timestamp | None = None,
    atol: float = 1e-12,
) -> PitTruncationAuditResult:
    """Verify historical factor/signal outputs up to ``cutoff_date`` do not change when future data is truncated."""
    v_atol = validate_float(atol, "atol", min_value=0.0)
    full_output = validate_and_sort_time_series(full_output, "full_output", allow_inf=True, expected_type="dataframe")
    truncated_output = validate_and_sort_time_series(truncated_output, "truncated_output", allow_inf=True, expected_type="dataframe")
    if cutoff_date is None:
        if len(truncated_output.index) == 0:
            return PitTruncationAuditResult(pd.NaT, math.nan, 0, 0, False)
        cutoff = validate_naive_timestamp(truncated_output.index.max(), "cutoff_date")
    else:
        cutoff = validate_naive_timestamp(cutoff_date, "cutoff_date")
    if pd.isna(cutoff):
        return PitTruncationAuditResult(pd.NaT, math.nan, 0, 0, False)

    full_dates_le = full_output.index[full_output.index <= cutoff]
    trunc_dates_le = truncated_output.index[truncated_output.index <= cutoff]
    # Use union of dates <= cutoff and union of columns so survivorship-dropped assets
    # or missing historical dates trigger nan_mismatch instead of being silently ignored,
    # while future-IPO assets (NaN on <= cutoff in full, absent in truncated) stay matched.
    union_dates = full_dates_le.union(trunc_dates_le).sort_values()
    union_cols = full_output.columns.union(truncated_output.columns)
    if len(union_dates) == 0 or len(union_cols) == 0:
        return PitTruncationAuditResult(cutoff, math.nan, 0, 0, False)

    a = full_output.reindex(index=union_dates, columns=union_cols).to_numpy(dtype=np.float64)
    b = truncated_output.reindex(index=union_dates, columns=union_cols).to_numpy(dtype=np.float64)
    na_a = np.isnan(a)
    na_b = np.isnan(b)
    nan_mismatch = na_a != na_b
    fin_a = np.isfinite(a)
    fin_b = np.isfinite(b)
    both_fin = fin_a & fin_b
    inf_equal = np.isinf(a) & np.isinf(b) & (np.sign(a) == np.sign(b))
    inf_mismatch = (np.isinf(a) | np.isinf(b)) & (~inf_equal) & (~nan_mismatch)
    diff = np.zeros(a.shape, dtype=np.float64)
    if np.any(both_fin):
        diff[both_fin] = np.abs(a[both_fin] - b[both_fin])
    changed = nan_mismatch | inf_mismatch | (both_fin & (diff > v_atol))
    max_diff = float(np.max(diff)) if np.any(both_fin) else 0.0
    if np.any(nan_mismatch) or np.any(inf_mismatch):
        max_diff = math.inf
    n_changed = int(changed.sum())
    return PitTruncationAuditResult(
        cutoff_date=cutoff,
        max_abs_diff=max_diff,
        n_changed_cells=n_changed,
        n_compared_cells=int(a.size),
        passes=n_changed == 0,
    )


def audit_pit_truncation_multi_cutoff(
    full_output: pd.DataFrame,
    truncated_outputs: Mapping[pd.Timestamp | str, pd.DataFrame],
    *,
    atol: float = 1e-12,
) -> MultiCutoffPitAuditResult:
    """Verify historical outputs across multiple cutoffs to catch late-window lookahead."""
    v_atol = validate_float(atol, "atol", min_value=0.0)
    full_output = validate_and_sort_time_series(
        full_output, "full_output", allow_inf=True, expected_type="dataframe"
    )
    if not truncated_outputs:
        return MultiCutoffPitAuditResult((), None, math.nan, 0, False)
    results: list[PitTruncationAuditResult] = []
    for raw_cutoff, trunc_df in truncated_outputs.items():
        res = audit_pit_truncation(
            full_output,
            trunc_df,
            cutoff_date=validate_naive_timestamp(raw_cutoff, "cutoff_date"),
            atol=v_atol,
        )
        results.append(res)
    results.sort(key=lambda r: r.cutoff_date)
    total_changed = sum(r.n_changed_cells for r in results)
    all_pass = all(r.passes for r in results)
    worst: PitTruncationAuditResult | None = None
    max_diff = 0.0
    for r in results:
        if not r.passes and worst is None:
            worst = r
        if math.isnan(r.max_abs_diff):
            max_diff = math.nan
            worst = r
        elif not math.isnan(max_diff) and r.max_abs_diff > max_diff:
            max_diff = r.max_abs_diff
            if not r.passes:
                worst = r
    return MultiCutoffPitAuditResult(
        per_cutoff=tuple(results),
        worst_cutoff=worst.cutoff_date if worst is not None else None,
        max_abs_diff=max_diff,
        total_changed_cells=total_changed,
        passes=all_pass,
    )


def audit_return_panel(
    returns: pd.DataFrame,
    *,
    extreme_threshold: float = 0.50,
) -> ReturnPanelAuditResult:
    """Audit a wide return panel for missingness, zero-return padding, infinities, and extremes."""
    v_ext = validate_float(extreme_threshold, "extreme_threshold", min_exclusive=0.0)
    returns = validate_and_sort_time_series(returns, "returns", allow_inf=True, expected_type="dataframe")
    arr = returns.to_numpy(dtype=np.float64, copy=False)
    total = arr.size
    if total == 0:
        return ReturnPanelAuditResult(
            returns.shape[0],
            returns.shape[1],
            math.nan,
            math.nan,
            0,
            v_ext,
            math.nan,
            math.nan,
            False,
            False,
        )
    has_inf = bool(np.isinf(arr).any())
    fin_mask = np.isfinite(arr)
    fin = arr[fin_mask]
    nan_ratio = float(np.isnan(arr).sum() / total)
    zero_ratio = float((fin == 0.0).sum() / fin.size) if fin.size > 0 else math.nan
    ext_count = int((np.abs(fin) > v_ext).sum()) if fin.size > 0 else 0
    min_ret = float(np.min(fin)) if fin.size > 0 else math.nan
    max_ret = float(np.max(fin)) if fin.size > 0 else math.nan
    below_m1 = bool(fin.size > 0 and min_ret < -1.0)
    return ReturnPanelAuditResult(
        n_dates=int(returns.shape[0]),
        n_assets=int(returns.shape[1]),
        nan_ratio=nan_ratio,
        zero_ratio=zero_ratio,
        extreme_count=ext_count,
        extreme_threshold=v_ext,
        min_return=min_ret,
        max_return=max_ret,
        has_infinite=has_inf,
        has_below_minus_one=below_m1,
    )


def detect_zero_inflation(
    factor: pd.DataFrame,
    *,
    eligible: pd.DataFrame | None = None,
    threshold: float = 0.50,
    min_cross_section: int = 5,
) -> ZeroInflationResult:
    """Flag factors dominated by exact zeros or a single repeated tie value."""
    v_thr = validate_float(threshold, "threshold", min_exclusive=0.0, max_inclusive=1.0)
    v_min = validate_int(min_cross_section, "min_cross_section", min_value=1)
    factor = validate_and_sort_time_series(factor, "factor", expected_type="dataframe")
    f_arr = factor.to_numpy(dtype=np.float64, copy=False)
    e_arr = (
        validate_and_reindex_eligible(eligible, factor.index, factor.columns, "eligible")
        if eligible is not None
        else np.ones(f_arr.shape, dtype=bool)
    )

    zero_ratios: list[float] = []
    tie_ratios: list[float] = []
    total_zeros = 0
    total_finite = 0
    for i in range(f_arr.shape[0]):
        mask = e_arr[i] & np.isfinite(f_arr[i])
        n = int(mask.sum())
        if n < v_min:
            continue
        vals = f_arr[i, mask]
        n_zeros = int(np.sum(vals == 0.0))
        total_zeros += n_zeros
        total_finite += n
        zero_ratios.append(float(n_zeros / n))
        _, counts = np.unique(vals, return_counts=True)
        tie_ratios.append(float(np.max(counts) / n))

    if not zero_ratios:
        return ZeroInflationResult(math.nan, math.nan, math.nan, 0, False, v_thr, math.nan)
    mean_z = float(np.mean(zero_ratios))
    max_z = float(np.max(zero_ratios))
    mean_t = float(np.mean(tie_ratios))
    pooled_z = float(total_zeros / total_finite) if total_finite > 0 else math.nan
    return ZeroInflationResult(
        mean_zero_ratio=mean_z,
        max_zero_ratio=max_z,
        mean_top_tie_ratio=mean_t,
        n_dates=len(zero_ratios),
        flagged=bool(mean_z >= v_thr or mean_t >= v_thr),
        threshold=v_thr,
        pooled_zero_ratio=pooled_z,
    )


def diagnose_scale_exposure(
    factor: pd.DataFrame,
    market_cap: pd.DataFrame,
    *,
    eligible: pd.DataFrame | None = None,
    use_log_cap: bool = True,
    threshold: float = 0.30,
    min_cross_section: int = 10,
) -> ScaleExposureResult:
    """Measure average cross-sectional Spearman exposure of a factor to market-cap scale."""
    v_thr = validate_float(threshold, "threshold", min_exclusive=0.0, max_inclusive=1.0)
    v_min = validate_int(min_cross_section, "min_cross_section", min_value=2)
    factor = validate_and_sort_time_series(factor, "factor", expected_type="dataframe")
    market_cap = validate_and_sort_time_series(market_cap, "market_cap", expected_type="dataframe")
    if eligible is not None:
        validate_unique_axes(eligible, "eligible")

    common_dates = factor.index.intersection(market_cap.index)
    common_assets = factor.columns.intersection(market_cap.columns)
    if eligible is not None:
        common_dates = common_dates.intersection(eligible.index)
        common_assets = common_assets.intersection(eligible.columns)
    common_dates = common_dates.sort_values()
    if len(common_dates) == 0 or len(common_assets) < v_min:
        return ScaleExposureResult(math.nan, math.nan, 0, False, v_thr)

    f_arr = factor.reindex(index=common_dates, columns=common_assets).to_numpy(dtype=np.float64)
    c_arr = market_cap.reindex(index=common_dates, columns=common_assets).to_numpy(dtype=np.float64)
    e_arr = (
        validate_and_reindex_eligible(eligible, common_dates, common_assets, "eligible")
        if eligible is not None
        else np.ones((len(common_dates), len(common_assets)), dtype=bool)
    )

    corrs: list[float] = []
    for i in range(len(common_dates)):
        mask = e_arr[i] & np.isfinite(f_arr[i]) & np.isfinite(c_arr[i])
        if use_log_cap:
            mask &= c_arr[i] > 0.0
        if int(mask.sum()) >= v_min:
            scale_v = np.log(c_arr[i, mask]) if use_log_cap else c_arr[i, mask]
            r = spearman_1d(f_arr[i, mask], scale_v)
            if math.isfinite(r):
                corrs.append(r)

    if not corrs:
        return ScaleExposureResult(math.nan, math.nan, 0, False, v_thr)
    mean_c = float(np.mean(corrs))
    max_abs = float(np.max(np.abs(corrs)))
    return ScaleExposureResult(
        mean_corr=mean_c,
        max_abs_corr=max_abs,
        n_dates=len(corrs),
        flagged=bool(abs(mean_c) >= v_thr),
        threshold=v_thr,
    )


__all__ = [
    "LeadLagDiagnosticResult",
    "MultiCutoffPitAuditResult",
    "PitTruncationAuditResult",
    "ReturnPanelAuditResult",
    "ScaleExposureResult",
    "ZeroInflationResult",
    "audit_pit_truncation",
    "audit_pit_truncation_multi_cutoff",
    "audit_return_panel",
    "detect_zero_inflation",
    "diagnose_lead_lag",
    "diagnose_scale_exposure",
    "signal_quality",
]
