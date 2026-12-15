"""Cross-sectional factor evaluation: sample counts, IC, group returns, and monotonicity."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pandas as pd
from quant_core.evaluation import cross_sectional_ic

from factor_evaluation._groups import (
    STD_TOL,
    assign_cross_section_groups,
    average_rank_times_two,
)
from factor_evaluation._inference import summarize_evaluation
from factor_evaluation._validate import (
    validate_aligned_axes,
    validate_eligible_frame,
    validate_int,
    validate_method,
    validate_numeric_frame,
    validate_wide_frame_axes,
)
from factor_evaluation.results import (
    BY_GROUP_COLUMNS,
    DAILY_COLUMNS,
    METHOD_VERSION,
    EvaluationParameters,
    EvaluationResult,
)

_GROUP_REASON_ORDER: dict[str, int] = {
    "NO_ELIGIBLE": 0,
    "NO_FACTOR": 1,
    "TOO_FEW_MEMBERS": 2,
    "CONSTANT_INPUT": 3,
    "EMPTY_GROUP": 4,
    "TOO_FEW_PAIRS": 5,
    "MISSING_LABEL": 6,
}


def _first_group_reason(reasons: list[str | None]) -> str | None:
    """Return the highest-priority non-None group reason according to the spec."""
    present = [r for r in reasons if r is not None]
    if not present:
        return None
    return min(present, key=lambda r: _GROUP_REASON_ORDER[r])


def _group_monotonicity(group_means: np.ndarray, date_label: str) -> tuple[float, str | None]:
    """Spearman correlation between group index 1..G and group mean returns."""
    pop_std = float(np.std(group_means, ddof=0))
    if not math.isfinite(pop_std):
        raise FloatingPointError(f"Non-finite group return standard deviation on {date_label}.")
    if pop_std < STD_TOL:
        return math.nan, "CONSTANT_GROUP_RETURNS"

    g = group_means.size
    ranks = average_rank_times_two(group_means).astype(np.float64) * 0.5
    idx = np.arange(1, g + 1, dtype=np.float64)
    dx = idx - np.mean(idx)
    dy = ranks - np.mean(ranks)
    denom = math.sqrt(float(np.dot(dx, dx) * np.dot(dy, dy)))
    if denom <= 0.0:
        return math.nan, "CONSTANT_GROUP_RETURNS"
    corr = float(np.dot(dx, dy) / denom)
    if not math.isfinite(corr):
        raise FloatingPointError(f"Non-finite monotonicity on {date_label}.")
    # Clamp tiny floating overshoot beyond [-1, 1]
    if corr > 1.0:
        corr = 1.0
    elif corr < -1.0:
        corr = -1.0
    return corr, None


def evaluate(
    factor: pd.DataFrame,
    *,
    forward_returns: pd.DataFrame,
    eligible: pd.DataFrame,
    entry_shift: int,
    horizon: int,
    method: Literal["rank", "pearson"],
    min_observations: int,
    min_dates: int,
    groups: int,
    nw_lags: int,
) -> EvaluationResult:
    """Evaluate a cross-sectional factor panel against pre-aligned forward returns."""
    # 1. Validate parameters (types, ranges, enums)
    v_entry_shift = validate_int(entry_shift, "entry_shift", min_value=0)
    v_horizon = validate_int(horizon, "horizon", min_value=1)
    v_method = validate_method(method)
    v_min_obs = validate_int(min_observations, "min_observations", min_value=2)
    v_min_dates = validate_int(min_dates, "min_dates", min_value=2)
    v_groups = validate_int(groups, "groups", min_value=2)
    v_nw_lags = validate_int(nw_lags, "nw_lags", min_value=0)
    if v_nw_lags < v_horizon - 1:
        raise ValueError(
            f"Parameter 'nw_lags' must be >= horizon - 1 ({v_horizon - 1}), got {v_nw_lags}."
        )

    # 2. Validate axes
    dates, symbols = validate_wide_frame_axes(factor, "factor")
    validate_wide_frame_axes(forward_returns, "forward_returns")
    validate_wide_frame_axes(eligible, "eligible")
    validate_aligned_axes(factor, forward_returns, "factor", "forward_returns")
    validate_aligned_axes(factor, eligible, "factor", "eligible")

    # 3. Validate data and materialize private numpy arrays
    factor_arr = validate_numeric_frame(factor, "factor")
    fwd_arr = validate_numeric_frame(forward_returns, "forward_returns", min_value=-1.0)
    elig_arr = validate_eligible_frame(eligible, "eligible")

    n_dates, n_cols = factor_arr.shape

    # Pre-allocate daily arrays
    n_eligible_arr = np.empty(n_dates, dtype=np.int64)
    n_factor_arr = np.empty(n_dates, dtype=np.int64)
    n_pairs_arr = np.empty(n_dates, dtype=np.int64)
    n_unique_arr = np.empty(n_dates, dtype=np.int64)
    factor_cov_arr = np.full(n_dates, np.nan, dtype=np.float64)
    label_cov_arr = np.full(n_dates, np.nan, dtype=np.float64)
    factor_mean_arr = np.full(n_dates, np.nan, dtype=np.float64)
    factor_std_arr = np.full(n_dates, np.nan, dtype=np.float64)
    p01_arr = np.full(n_dates, np.nan, dtype=np.float64)
    p50_arr = np.full(n_dates, np.nan, dtype=np.float64)
    p99_arr = np.full(n_dates, np.nan, dtype=np.float64)
    ic_arr = np.full(n_dates, np.nan, dtype=np.float64)
    spread_arr = np.full(n_dates, np.nan, dtype=np.float64)
    mono_arr = np.full(n_dates, np.nan, dtype=np.float64)

    ic_reasons: list[object] = [pd.NA] * n_dates
    spread_reasons: list[object] = [pd.NA] * n_dates
    mono_reasons: list[object] = [pd.NA] * n_dates

    # Pre-allocate by_group arrays (n_dates * v_groups rows)
    total_group_rows = n_dates * v_groups
    bg_n_members = np.zeros(total_group_rows, dtype=np.int64)
    bg_n_returns = np.zeros(total_group_rows, dtype=np.int64)
    bg_mean_return = np.full(total_group_rows, np.nan, dtype=np.float64)
    bg_reasons: list[object] = [pd.NA] * total_group_rows

    # Masked panels for quant_core.evaluation.cross_sectional_ic
    ic_factor_masked = np.full((n_dates, n_cols), np.nan, dtype=np.float64)
    ic_fwd_masked = np.full((n_dates, n_cols), np.nan, dtype=np.float64)
    ic_valid_row = np.zeros(n_dates, dtype=bool)

    for i in range(n_dates):
        date_str = dates[i].date().isoformat()
        u_mask = elig_arr[i]
        f_row = factor_arr[i]
        r_row = fwd_arr[i]

        x_mask = u_mask & ~np.isnan(f_row)
        p_mask = x_mask & ~np.isnan(r_row)

        n_u = int(u_mask.sum())
        n_x = int(x_mask.sum())
        n_p = int(p_mask.sum())

        n_eligible_arr[i] = n_u
        n_factor_arr[i] = n_x
        n_pairs_arr[i] = n_p

        if n_u > 0:
            factor_cov_arr[i] = n_x / n_u
        if n_x > 0:
            label_cov_arr[i] = n_p / n_x
            x_vals = f_row[x_mask]
            n_unique_arr[i] = int(np.unique(x_vals).size)
            f_mean = float(np.mean(x_vals))
            f_std = float(np.std(x_vals, ddof=0))
            q01, q50, q99 = np.quantile(x_vals, [0.01, 0.50, 0.99], method="linear")
            if not (
                math.isfinite(f_mean)
                and math.isfinite(f_std)
                and math.isfinite(float(q01))
                and math.isfinite(float(q50))
                and math.isfinite(float(q99))
            ):
                raise FloatingPointError(f"Non-finite factor distribution statistic on {date_str}.")
            factor_mean_arr[i] = f_mean
            factor_std_arr[i] = f_std
            p01_arr[i] = float(q01)
            p50_arr[i] = float(q50)
            p99_arr[i] = float(q99)
        else:
            n_unique_arr[i] = 0

        # Daily IC eligibility and raw-value near-constant check
        if n_u == 0:
            ic_reasons[i] = "NO_ELIGIBLE"
        elif n_x == 0:
            ic_reasons[i] = "NO_FACTOR"
        elif n_p < v_min_obs:
            ic_reasons[i] = "TOO_FEW_PAIRS"
        else:
            f_p = f_row[p_mask]
            r_p = r_row[p_mask]
            std_f = float(np.std(f_p, ddof=0))
            std_r = float(np.std(r_p, ddof=0))
            if not (math.isfinite(std_f) and math.isfinite(std_r)):
                raise FloatingPointError(f"Non-finite paired std during IC check on {date_str}.")
            if std_f < STD_TOL or std_r < STD_TOL:
                ic_reasons[i] = "CONSTANT_INPUT"
            else:
                ic_factor_masked[i, p_mask] = f_p
                ic_fwd_masked[i, p_mask] = r_p
                ic_valid_row[i] = True

        # Cross-sectional grouping (strictly independent of forward_returns)
        labels, grp_fail_reason = assign_cross_section_groups(
            f_row, u_mask, v_groups, date_label=date_str
        )
        base = i * v_groups
        day_group_reasons: list[str | None] = [None] * v_groups
        day_group_means = np.full(v_groups, np.nan, dtype=np.float64)

        if grp_fail_reason is not None:
            for g_idx in range(v_groups):
                bg_reasons[base + g_idx] = grp_fail_reason
                day_group_reasons[g_idx] = grp_fail_reason
        else:
            for g_idx in range(v_groups):
                g_num = g_idx + 1
                m_mask = labels == g_num
                n_mem = int(m_mask.sum())
                bg_n_members[base + g_idx] = n_mem

                if n_mem == 0:
                    bg_n_returns[base + g_idx] = 0
                    bg_reasons[base + g_idx] = "EMPTY_GROUP"
                    day_group_reasons[g_idx] = "EMPTY_GROUP"
                    continue

                ret_mask = m_mask & ~np.isnan(r_row)
                n_ret = int(ret_mask.sum())
                bg_n_returns[base + g_idx] = n_ret

                if n_p < v_min_obs:
                    bg_reasons[base + g_idx] = "TOO_FEW_PAIRS"
                    day_group_reasons[g_idx] = "TOO_FEW_PAIRS"
                elif n_ret < n_mem:
                    bg_reasons[base + g_idx] = "MISSING_LABEL"
                    day_group_reasons[g_idx] = "MISSING_LABEL"
                else:
                    g_mean = float(np.mean(r_row[m_mask]))
                    if not math.isfinite(g_mean):
                        raise FloatingPointError(
                            f"Non-finite mean return for group {g_num} on {date_str}."
                        )
                    bg_mean_return[base + g_idx] = g_mean
                    day_group_means[g_idx] = g_mean

        # Daily spread (end groups 1 and G only)
        low_reason = day_group_reasons[0]
        high_reason = day_group_reasons[v_groups - 1]
        if low_reason is None and high_reason is None:
            sp_val = float(day_group_means[v_groups - 1] - day_group_means[0])
            if not math.isfinite(sp_val):
                raise FloatingPointError(f"Non-finite spread on {date_str}.")
            spread_arr[i] = sp_val
        else:
            sp_reason = _first_group_reason([low_reason, high_reason])
            spread_reasons[i] = sp_reason if sp_reason is not None else pd.NA

        # Daily monotonicity (all groups 1..G)
        all_grp_reason = _first_group_reason(day_group_reasons)
        if all_grp_reason is not None:
            mono_reasons[i] = all_grp_reason
        else:
            m_val, m_reason = _group_monotonicity(day_group_means, date_str)
            mono_arr[i] = m_val
            mono_reasons[i] = m_reason if m_reason is not None else pd.NA

    # Vectorized IC computation via quant_core on non-degenerate rows
    if np.any(ic_valid_row):
        valid_indices = np.flatnonzero(ic_valid_row)
        sub_dates = dates[valid_indices]
        ic_f_df = pd.DataFrame(ic_factor_masked[valid_indices], index=sub_dates, columns=symbols)
        ic_r_df = pd.DataFrame(ic_fwd_masked[valid_indices], index=sub_dates, columns=symbols)
        qc_ic = cross_sectional_ic(
            ic_f_df,
            ic_r_df,
            method=v_method,
            min_observations=v_min_obs,
        )
        computed = qc_ic.to_numpy(dtype=np.float64, copy=False)
        for pos, val in zip(valid_indices, computed, strict=True):
            if not math.isfinite(float(val)):
                raise FloatingPointError(
                    f"Non-finite IC computed on {dates[pos].date().isoformat()}."
                )
            ic_arr[pos] = float(val)

    daily = pd.DataFrame(
        {
            "n_eligible": n_eligible_arr,
            "n_factor": n_factor_arr,
            "n_pairs": n_pairs_arr,
            "n_unique": n_unique_arr,
            "factor_coverage": factor_cov_arr,
            "label_coverage": label_cov_arr,
            "factor_mean": factor_mean_arr,
            "factor_std": factor_std_arr,
            "p01": p01_arr,
            "p50": p50_arr,
            "p99": p99_arr,
            "ic": ic_arr,
            "spread": spread_arr,
            "monotonicity": mono_arr,
            "ic_reason": pd.Series(ic_reasons, index=dates, dtype="string"),
            "spread_reason": pd.Series(spread_reasons, index=dates, dtype="string"),
            "monotonicity_reason": pd.Series(mono_reasons, index=dates, dtype="string"),
        },
        index=dates,
        columns=list(DAILY_COLUMNS),
    )

    bg_index = pd.MultiIndex.from_product(
        [dates, pd.Index(range(1, v_groups + 1), dtype="int64")],
        names=["date", "group"],
    )
    by_group = pd.DataFrame(
        {
            "n_members": bg_n_members,
            "n_returns": bg_n_returns,
            "mean_return": bg_mean_return,
            "reason": pd.Series(bg_reasons, index=bg_index, dtype="string"),
        },
        index=bg_index,
        columns=list(BY_GROUP_COLUMNS),
    )

    summary = summarize_evaluation(
        ic_arr,
        spread_arr,
        min_dates=v_min_dates,
        nw_lags=v_nw_lags,
    )

    parameters = EvaluationParameters(
        entry_shift=v_entry_shift,
        horizon=v_horizon,
        method=v_method,
        min_observations=v_min_obs,
        min_dates=v_min_dates,
        groups=v_groups,
        nw_lags=v_nw_lags,
        method_version=METHOD_VERSION,
    )

    return EvaluationResult(
        parameters=parameters,
        daily=daily,
        by_group=by_group,
        summary=summary,
    )
