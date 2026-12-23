"""Conditional slice evaluation, paired/Welch Delta-IC comparison, and causal effectiveness gating."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from quant_core.evaluation import newey_west_tstat

from factor_evaluation._inference import _has_internal_gap, _newey_west_variance
from factor_evaluation._math import student_t_two_sided_pvalue
from factor_evaluation._validate import (
    validate_aligned_axes,
    validate_date_index,
    validate_eligible_frame,
    validate_float,
    validate_int,
    validate_real_numeric_dtype,
    validate_wide_frame_axes,
)
from factor_evaluation.overfit import adjust_pvalues
from factor_evaluation.results import EvaluationResult
from factor_evaluation.statistics import evaluate


@dataclass(frozen=True, slots=True)
class SliceComparisonResult:
    """Statistical comparison of factor IC between two conditional slices."""

    slice_a: str
    slice_b: str
    mode: Literal["paired", "welch"]
    n_obs: int
    mean_diff: float
    t_stat: float
    p_value: float
    reason: str | None


@dataclass(frozen=True, slots=True)
class SliceEvaluationResult:
    """Joint multi-slice evaluation with FDR-adjusted p-values and optional slice comparisons."""

    results: dict[str, EvaluationResult]
    summary: pd.DataFrame
    comparisons: pd.DataFrame


def compare_slices(
    res_a: EvaluationResult,
    res_b: EvaluationResult,
    *,
    slice_a: str = "slice_a",
    slice_b: str = "slice_b",
    mode: Literal["auto", "paired", "welch"] = "auto",
    nw_lags: int = 0,
    min_dates: int = 15,
) -> SliceComparisonResult:
    """Test whether factor IC differs significantly between two conditional slices.

    - ``paired``: Newey-West t-test on ``ic_a - ic_b`` across common valid dates
      (appropriate for cross-sectional pool splits such as Large-Cap vs Small-Cap).
    - ``welch``: Two-sample Welch t-test on disjoint date slices
      (appropriate for time-regime splits such as Bull vs Bear or High-Vol vs Low-Vol).
    - ``auto``: Uses ``paired`` when common valid dates >= ``min_dates``, otherwise ``welch``.
    """
    v_lags = validate_int(nw_lags, "nw_lags", min_value=0)
    v_min = validate_int(min_dates, "min_dates", min_value=2)
    if mode not in ("auto", "paired", "welch"):
        raise ValueError(f"mode must be 'auto', 'paired', or 'welch', got {mode!r}.")

    ic_a = res_a.daily["ic"]
    ic_b = res_b.daily["ic"]
    aligned = pd.concat([ic_a.rename("a"), ic_b.rename("b")], axis=1)
    common = aligned.dropna()

    chosen_mode: Literal["paired", "welch"]
    if mode == "auto":
        chosen_mode = "paired" if len(common) >= v_min else "welch"
    else:
        chosen_mode = mode

    if chosen_mode == "paired":
        n_obs = int(len(common))
        if n_obs < v_min:
            return SliceComparisonResult(
                slice_a=slice_a,
                slice_b=slice_b,
                mode="paired",
                n_obs=n_obs,
                mean_diff=math.nan,
                t_stat=math.nan,
                p_value=math.nan,
                reason="INSUFFICIENT_COMMON_DATES",
            )
        diff = common["a"] - common["b"]
        diff_arr = diff.to_numpy(dtype=np.float64)
        mean_diff = float(diff_arr.mean())
        if float(diff_arr.std(ddof=1)) <= 1e-15:
            return SliceComparisonResult(
                slice_a=slice_a,
                slice_b=slice_b,
                mode="paired",
                n_obs=n_obs,
                mean_diff=mean_diff,
                t_stat=math.nan,
                p_value=math.nan,
                reason="ZERO_VARIANCE",
            )
        common_mask = aligned["a"].notna().to_numpy() & aligned["b"].notna().to_numpy()
        if _has_internal_gap(common_mask):
            return SliceComparisonResult(
                slice_a=slice_a,
                slice_b=slice_b,
                mode="paired",
                n_obs=n_obs,
                mean_diff=mean_diff,
                t_stat=math.nan,
                p_value=math.nan,
                reason="IC_GAP",
            )
        if n_obs <= v_lags + 1:
            return SliceComparisonResult(
                slice_a=slice_a,
                slice_b=slice_b,
                mode="paired",
                n_obs=n_obs,
                mean_diff=mean_diff,
                t_stat=math.nan,
                p_value=math.nan,
                reason="LAGS_TOO_LONG",
            )
        var_hat = _newey_west_variance(diff_arr, v_lags)
        if not math.isfinite(var_hat) or var_hat <= 0.0:
            return SliceComparisonResult(
                slice_a=slice_a,
                slice_b=slice_b,
                mode="paired",
                n_obs=n_obs,
                mean_diff=mean_diff,
                t_stat=math.nan,
                p_value=math.nan,
                reason="INVALID_VARIANCE",
            )
        t_val, p_val = newey_west_tstat(diff, maxlags=v_lags)
        return SliceComparisonResult(
            slice_a=slice_a,
            slice_b=slice_b,
            mode="paired",
            n_obs=n_obs,
            mean_diff=mean_diff,
            t_stat=float(t_val),
            p_value=float(p_val),
            reason=None,
        )

    # Welch two-sample test for disjoint regime slices (Welch-Satterthwaite Student-t df)
    arr_a_full = ic_a.to_numpy(dtype=np.float64, copy=False)
    arr_b_full = ic_b.to_numpy(dtype=np.float64, copy=False)
    mask_a = ~np.isnan(arr_a_full)
    mask_b = ~np.isnan(arr_b_full)
    xa = arr_a_full[mask_a]
    xb = arr_b_full[mask_b]
    n_min = int(min(xa.size, xb.size))
    if xa.size < v_min or xb.size < v_min:
        return SliceComparisonResult(
            slice_a=slice_a,
            slice_b=slice_b,
            mode="welch",
            n_obs=n_min,
            mean_diff=math.nan,
            t_stat=math.nan,
            p_value=math.nan,
            reason="INSUFFICIENT_SLICE_DATES",
        )
    mean_diff = float(xa.mean() - xb.mean())
    if v_lags > 0:
        if _has_internal_gap(mask_a) or _has_internal_gap(mask_b):
            return SliceComparisonResult(
                slice_a=slice_a,
                slice_b=slice_b,
                mode="welch",
                n_obs=n_min,
                mean_diff=mean_diff,
                t_stat=math.nan,
                p_value=math.nan,
                reason="IC_GAP",
            )
        if xa.size <= v_lags + 1 or xb.size <= v_lags + 1:
            return SliceComparisonResult(
                slice_a=slice_a,
                slice_b=slice_b,
                mode="welch",
                n_obs=n_min,
                mean_diff=mean_diff,
                t_stat=math.nan,
                p_value=math.nan,
                reason="LAGS_TOO_LONG",
            )
        lrv_a = _newey_west_variance(xa, v_lags)
        lrv_b = _newey_west_variance(xb, v_lags)
        if not (math.isfinite(lrv_a) and math.isfinite(lrv_b) and lrv_a >= 0.0 and lrv_b >= 0.0):
            return SliceComparisonResult(
                slice_a=slice_a,
                slice_b=slice_b,
                mode="welch",
                n_obs=n_min,
                mean_diff=mean_diff,
                t_stat=math.nan,
                p_value=math.nan,
                reason="INVALID_VARIANCE",
            )
        va = lrv_a / float(xa.size)
        vb = lrv_b / float(xb.size)
    else:
        va = float(xa.var(ddof=1)) / xa.size
        vb = float(xb.var(ddof=1)) / xb.size
    var_sum = va + vb
    se = math.sqrt(var_sum)
    if se <= 1e-15:
        return SliceComparisonResult(
            slice_a=slice_a,
            slice_b=slice_b,
            mode="welch",
            n_obs=n_min,
            mean_diff=mean_diff,
            t_stat=math.nan,
            p_value=math.nan,
            reason="ZERO_VARIANCE",
        )
    denom_df = (va * va) / float(xa.size - 1) + (vb * vb) / float(xb.size - 1)
    df_w = (var_sum * var_sum) / denom_df if denom_df > 0.0 else float(xa.size + xb.size - 2)
    t_w = mean_diff / se
    p_w = student_t_two_sided_pvalue(t_w, df_w)
    return SliceComparisonResult(
        slice_a=slice_a,
        slice_b=slice_b,
        mode="welch",
        n_obs=n_min,
        mean_diff=mean_diff,
        t_stat=float(t_w),
        p_value=float(p_w),
        reason=None,
    )


def evaluate_slices(
    factor: pd.DataFrame,
    *,
    forward_returns: pd.DataFrame,
    eligible: pd.DataFrame,
    slices: Mapping[str, pd.DataFrame],
    entry_shift: int = 0,
    horizon: int = 1,
    method: Literal["rank", "pearson"] = "rank",
    min_observations: int = 10,
    min_dates: int = 15,
    groups: int = 5,
    nw_lags: int = 0,
    fdr_method: Literal["BH", "BY"] = "BY",
    compare_pairs: Sequence[tuple[str, str]] = (),
    compare_mode: Literal["auto", "paired", "welch"] = "auto",
) -> SliceEvaluationResult:
    """Evaluate a factor across multiple conditional slices with joint FDR adjustment.

    Each entry in ``slices`` is a boolean mask aligned with ``eligible``; the effective
    slice eligibility is ``eligible & slice_mask``. All slice p-values are jointly
    adjusted using ``adjust_pvalues(..., method=fdr_method)`` to control multiple-testing
    inflation across slices.
    """
    if not slices:
        raise ValueError("Parameter 'slices' must be a non-empty mapping.")
    for a_name, b_name in compare_pairs:
        if a_name not in slices or b_name not in slices:
            raise KeyError(f"compare_pairs references unknown slice ({a_name!r}, {b_name!r}).")

    validate_wide_frame_axes(factor, "factor")
    validate_wide_frame_axes(eligible, "eligible")
    validate_aligned_axes(factor, eligible, "factor", "eligible")
    base_elig = validate_eligible_frame(eligible, "eligible")

    results: dict[str, EvaluationResult] = {}
    p_map: dict[str, float | None] = {}
    rows: list[dict[str, object]] = []

    for s_name, s_mask in slices.items():
        validate_wide_frame_axes(s_mask, f"slices[{s_name!r}]")
        validate_aligned_axes(eligible, s_mask, "eligible", f"slices[{s_name!r}]")
        s_arr = validate_eligible_frame(s_mask, f"slices[{s_name!r}]")
        eff_elig = pd.DataFrame(
            base_elig & s_arr,
            index=eligible.index,
            columns=eligible.columns,
        )
        res = evaluate(
            factor,
            forward_returns=forward_returns,
            eligible=eff_elig,
            entry_shift=entry_shift,
            horizon=horizon,
            method=method,
            min_observations=min_observations,
            min_dates=min_dates,
            groups=groups,
            nw_lags=nw_lags,
        )
        results[s_name] = res
        s = res.summary
        p_map[s_name] = s.nw_p
        rows.append(
            {
                "slice": s_name,
                "n_dates": s.n_dates,
                "n_ic": s.n_ic,
                "ic_mean": s.ic_mean,
                "ic_std": s.ic_std,
                "ic_ir": s.ic_ir,
                "ic_positive_ratio": s.ic_positive_ratio,
                "nw_t": s.nw_t,
                "nw_p": s.nw_p,
                "spread_mean": s.spread_mean,
            }
        )

    adj_df = adjust_pvalues(p_map, method=fdr_method).set_index("hypothesis_id")
    summary_df = pd.DataFrame(rows)
    summary_df["adjusted_p"] = [float(adj_df.loc[s, "adjusted_p"]) for s in summary_df["slice"]]
    summary_df["fdr_method"] = fdr_method

    comp_rows: list[dict[str, object]] = []
    for a_name, b_name in compare_pairs:
        cr = compare_slices(
            results[a_name],
            results[b_name],
            slice_a=a_name,
            slice_b=b_name,
            mode=compare_mode,
            nw_lags=nw_lags,
            min_dates=min_dates,
        )
        comp_rows.append(
            {
                "slice_a": cr.slice_a,
                "slice_b": cr.slice_b,
                "mode": cr.mode,
                "n_obs": cr.n_obs,
                "mean_diff": cr.mean_diff,
                "t_stat": cr.t_stat,
                "p_value": cr.p_value,
                "reason": cr.reason,
            }
        )

    comp_cols = ["slice_a", "slice_b", "mode", "n_obs", "mean_diff", "t_stat", "p_value", "reason"]
    comparisons_df = pd.DataFrame(comp_rows, columns=comp_cols)
    return SliceEvaluationResult(results=results, summary=summary_df, comparisons=comparisons_df)


def dynamic_effectiveness_gate(
    ic_series: pd.Series,
    *,
    window: int = 12,
    min_periods: int = 6,
    lag: int = 1,
    entry_shift: int = 0,
    horizon: int = 1,
    threshold: float = 0.0,
    default_active: bool = True,
) -> pd.Series:
    """Strictly causal rolling factor-effectiveness gate.

    Activates a sleeve on date ``t`` only when its strictly realized trailing IC
    over ``[t - lag - window + 1, t - lag]`` exceeds ``threshold``. Enforces
    ``lag >= entry_shift + horizon`` so unsettled forward returns cannot leak.
    """
    if not isinstance(ic_series, pd.Series):
        raise TypeError("Parameter 'ic_series' must be a pandas Series.")
    validate_date_index(ic_series.index, "ic_series")
    validate_real_numeric_dtype(ic_series.dtype, "ic_series")
    v_win = validate_int(window, "window", min_value=1)
    v_min = validate_int(min_periods, "min_periods", min_value=1)
    v_entry = validate_int(entry_shift, "entry_shift", min_value=0)
    v_horizon = validate_int(horizon, "horizon", min_value=1)
    v_lag = validate_int(lag, "lag", min_value=1)
    min_causal_lag = v_entry + v_horizon
    if v_lag < min_causal_lag:
        raise ValueError(
            f"Parameter 'lag' ({v_lag}) must be >= entry_shift + horizon ({min_causal_lag}) "
            "to prevent unsettled forward-return leakage."
        )
    v_thresh = validate_float(threshold, "threshold")
    if v_min > v_win:
        raise ValueError(f"min_periods ({v_min}) cannot exceed window ({v_win}).")

    vals = ic_series.astype(np.float64)
    if np.isinf(vals.to_numpy()).any():
        raise ValueError("Parameter 'ic_series' must not contain infinite values.")

    roll_mean = vals.shift(v_lag).rolling(v_win, min_periods=v_min).mean()
    gate = roll_mean > v_thresh
    gate = gate.where(roll_mean.notna(), bool(default_active)).astype(bool)
    return gate


def dynamic_effectiveness_gate_from_result(
    eval_result: EvaluationResult,
    *,
    window: int = 12,
    min_periods: int = 6,
    lag: int | None = None,
    threshold: float = 0.0,
    default_active: bool = True,
) -> pd.Series:
    """Build a strictly causal effectiveness gate directly from an ``EvaluationResult``."""
    entry_shift = eval_result.parameters.entry_shift
    horizon = eval_result.parameters.horizon
    eff_lag = entry_shift + horizon if lag is None else lag
    return dynamic_effectiveness_gate(
        eval_result.daily["ic"],
        window=window,
        min_periods=min_periods,
        lag=eff_lag,
        entry_shift=entry_shift,
        horizon=horizon,
        threshold=threshold,
        default_active=default_active,
    )


__all__ = [
    "SliceComparisonResult",
    "SliceEvaluationResult",
    "compare_slices",
    "evaluate_slices",
    "dynamic_effectiveness_gate",
    "dynamic_effectiveness_gate_from_result",
]
