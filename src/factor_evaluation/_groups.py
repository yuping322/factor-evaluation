"""Single shared cross-sectional grouping implementation.

Both ``evaluate`` and ``factor_portfolios`` call ``assign_cross_section_groups``
(or its vectorized 2D counterpart ``assign_cross_section_groups_batch``) so that
group membership depends exclusively on point-in-time eligibility and factor
values, never on forward returns or column ordering.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

STD_TOL: float = 1e-15


def is_constant_1d(values: np.ndarray) -> bool:
    """Return True if a 1D finite array is empty, exact-constant, or numerically constant.

    Uses the scale-invariant tolerance ``STD_TOL * max(1.0, |mean|)`` consistent
    with ``evaluate``'s ``CONSTANT_INPUT`` check.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return True
    v_min = float(np.min(arr))
    v_max = float(np.max(arr))
    if v_min == v_max:
        return True
    mean = float(np.mean(arr))
    pop_std = float(np.std(arr, ddof=0))
    if not math.isfinite(pop_std):
        raise FloatingPointError("Non-finite standard deviation during constant-input check.")
    tol = STD_TOL * max(1.0, abs(mean))
    return pop_std <= tol


def average_rank_times_two(values: np.ndarray) -> np.ndarray:
    """Return exact integer ``2 * average_rank`` (1-based) for a 1D finite array.

    Invariant to element permutation: tied values spanning 1-based sorted
    positions ``[start, end]`` receive ``start + end``, which equals
    ``2 * ((start + end) / 2)`` without floating-point rounding.
    """
    n = values.size
    if n == 0:
        return np.empty(0, dtype=np.int64)
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]

    # Identify starts of distinct value runs
    diff = np.empty(n, dtype=bool)
    diff[0] = True
    if n > 1:
        diff[1:] = sorted_vals[1:] != sorted_vals[:-1]
    run_starts = np.flatnonzero(diff)
    run_ends = np.empty_like(run_starts)
    run_ends[:-1] = run_starts[1:]
    run_ends[-1] = n

    # For 1-based positions [start+1, end], 2 * average_rank = (start + 1) + end
    run_r2 = (run_starts + 1) + run_ends
    run_lengths = run_ends - run_starts
    sorted_r2 = np.repeat(run_r2, run_lengths)

    r2 = np.empty(n, dtype=np.int64)
    r2[order] = sorted_r2
    return r2


def spearman_1d(a: np.ndarray, b: np.ndarray) -> float:
    """Exact Spearman correlation on 1D finite arrays using average ranks."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.size < 2 or arr_b.size != arr_a.size:
        return math.nan
    if not (np.all(np.isfinite(arr_a)) and np.all(np.isfinite(arr_b))):
        return math.nan
    if is_constant_1d(arr_a) or is_constant_1d(arr_b):
        return math.nan
    ra = average_rank_times_two(arr_a).astype(np.float64) * 0.5
    rb = average_rank_times_two(arr_b).astype(np.float64) * 0.5
    da = ra - float(np.mean(ra))
    db = rb - float(np.mean(rb))
    denom = math.sqrt(float(np.dot(da, da) * np.dot(db, db)))
    if denom <= 0.0:
        return math.nan
    corr = float(np.dot(da, db) / denom)
    return max(-1.0, min(1.0, corr))


def average_rank_times_two_2d(
    values: np.ndarray,
    valid_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact integer ``2 * average_rank`` (1-based) per row of a 2D array.

    Parameters
    ----------
    values : np.ndarray
        2D float64 array of shape ``(n_rows, n_cols)``.
    valid_mask : np.ndarray
        2D boolean array of shape ``(n_rows, n_cols)`` marking valid finite entries.

    Returns
    -------
    r2 : np.ndarray
        2D int64 array of shape ``(n_rows, n_cols)`` containing ``2 * average_rank``
        at valid positions and ``0`` at invalid positions.
    sorted_vals : np.ndarray
        2D float64 array of sorted values (with ``+inf`` at invalid tail positions).
    n_valid : np.ndarray
        1D int64 array of valid counts per row.
    """
    n_rows, n_cols = values.shape
    n_valid = valid_mask.sum(axis=1, dtype=np.int64)
    if n_rows == 0 or n_cols == 0:
        return (
            np.zeros((n_rows, n_cols), dtype=np.int64),
            np.empty((n_rows, n_cols), dtype=np.float64),
            n_valid,
        )

    work = np.where(valid_mask, values, np.inf)
    order = np.argsort(work, axis=1, kind="mergesort")
    row_idx = np.arange(n_rows, dtype=np.int64)[:, None]
    sorted_vals = work[row_idx, order]

    col_idx = np.arange(n_cols, dtype=np.int64)[None, :]
    in_bounds = col_idx < n_valid[:, None]

    # Run starts (0-based inclusive)
    is_start = np.empty((n_rows, n_cols), dtype=bool)
    is_start[:, 0] = True
    if n_cols > 1:
        is_start[:, 1:] = sorted_vals[:, 1:] != sorted_vals[:, :-1]
    start_idx = np.maximum.accumulate(np.where(is_start, col_idx, 0), axis=1)

    # Run ends (0-based inclusive)
    is_end = np.empty((n_rows, n_cols), dtype=bool)
    is_end[:, -1] = True
    if n_cols > 1:
        is_end[:, :-1] = sorted_vals[:, :-1] != sorted_vals[:, 1:]
    is_end |= col_idx == (n_valid[:, None] - 1)
    end_idx = np.minimum.accumulate(
        np.where(is_end, col_idx, n_cols - 1)[:, ::-1], axis=1
    )[:, ::-1]

    sorted_r2 = np.where(in_bounds, (start_idx + 1) + (end_idx + 1), 0)
    r2 = np.zeros((n_rows, n_cols), dtype=np.int64)
    r2[row_idx, order] = sorted_r2
    return r2, sorted_vals, n_valid


def assign_cross_section_groups(
    factor_row: np.ndarray,
    eligible_row: np.ndarray,
    groups: int,
    *,
    date_label: str = "",
) -> tuple[np.ndarray, str | None]:
    """Assign 1..G cross-sectional group labels on a single decision date.

    Returns ``(labels, reason)`` where ``labels`` is an int64 array of length N
    with ``0`` denoting non-members / ungrouped securities and ``1..groups``
    denoting assigned group numbers. ``reason`` is ``None`` when grouping
    succeeds, otherwise one of:
    ``NO_ELIGIBLE``, ``NO_FACTOR``, ``TOO_FEW_MEMBERS``, ``CONSTANT_INPUT``.
    """
    n_cols = factor_row.size
    labels = np.zeros(n_cols, dtype=np.int64)

    if not np.any(eligible_row):
        return labels, "NO_ELIGIBLE"

    members = eligible_row & ~np.isnan(factor_row)
    n_members = int(members.sum())
    if n_members == 0:
        return labels, "NO_FACTOR"

    if n_members < groups:
        return labels, "TOO_FEW_MEMBERS"

    member_vals = factor_row[members]
    pop_std = float(np.std(member_vals, ddof=0))
    if not np.isfinite(pop_std):
        ctx = f" on {date_label}" if date_label else ""
        raise FloatingPointError(f"Non-finite factor standard deviation during grouping{ctx}.")
    if is_constant_1d(member_vals):
        return labels, "CONSTANT_INPUT"

    r2 = average_rank_times_two(member_vals)
    # 1 + floor(groups * (rank - 0.5) / n) == 1 + ((r2 - 1) * groups) // (2 * n)
    group_ids = 1 + ((r2 - 1) * groups) // (2 * n_members)
    labels[members] = group_ids
    return labels, None


def assign_cross_section_groups_batch(
    factor_arr: np.ndarray,
    elig_arr: np.ndarray,
    groups: int,
    *,
    dates: pd.DatetimeIndex | None = None,
    r2_precomputed: np.ndarray | None = None,
    pop_std_precomputed: np.ndarray | None = None,
) -> tuple[np.ndarray, list[str | None]]:
    """Vectorized 2D equivalent of ``assign_cross_section_groups`` across all dates.

    Produces identical int64 labels (0 for non-members, 1..groups for members) and
    identical per-date failure reasons (``None``, ``NO_ELIGIBLE``, ``NO_FACTOR``,
    ``TOO_FEW_MEMBERS``, ``CONSTANT_INPUT``).
    """
    n_dates, n_cols = factor_arr.shape
    labels = np.zeros((n_dates, n_cols), dtype=np.int64)
    reasons: list[str | None] = [None] * n_dates

    n_u = elig_arr.sum(axis=1, dtype=np.int64)
    members = elig_arr & ~np.isnan(factor_arr)
    n_m = members.sum(axis=1, dtype=np.int64)

    has_enough = n_m >= groups

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        safe_n = np.where(has_enough, n_m, 1)
        f_sum = np.where(members, factor_arr, 0.0).sum(axis=1)
        f_mean = np.where(has_enough, f_sum / safe_n, 0.0)
        if pop_std_precomputed is not None:
            pop_std = pop_std_precomputed
        else:
            diff = np.where(members, factor_arr - f_mean[:, None], 0.0)
            pop_std = np.sqrt(np.where(has_enough, (diff * diff).sum(axis=1) / safe_n, 0.0))
        f_min = np.where(members, factor_arr, np.inf).min(axis=1)
        f_max = np.where(members, factor_arr, -np.inf).max(axis=1)

    bad_std = has_enough & ~np.isfinite(pop_std)
    if np.any(bad_std):
        first_bad = int(np.flatnonzero(bad_std)[0])
        ctx = f" on {dates[first_bad].date().isoformat()}" if dates is not None else ""
        raise FloatingPointError(f"Non-finite factor standard deviation during grouping{ctx}.")

    f_tol = STD_TOL * np.maximum(1.0, np.abs(f_mean))
    is_const = has_enough & ((pop_std <= f_tol) | (f_min == f_max))
    ok_rows = has_enough & ~is_const

    for i in np.flatnonzero(~ok_rows):
        idx = int(i)
        if n_u[idx] == 0:
            reasons[idx] = "NO_ELIGIBLE"
        elif n_m[idx] == 0:
            reasons[idx] = "NO_FACTOR"
        elif n_m[idx] < groups:
            reasons[idx] = "TOO_FEW_MEMBERS"
        else:
            reasons[idx] = "CONSTANT_INPUT"

    if np.any(ok_rows):
        ok_idx = np.flatnonzero(ok_rows)
        if r2_precomputed is not None:
            r2_ok = r2_precomputed[ok_idx]
        else:
            r2_ok, _, _ = average_rank_times_two_2d(factor_arr[ok_idx], members[ok_idx])
        m_ok = members[ok_idx]
        denom = (2 * n_m[ok_idx])[:, None]
        g_ids = 1 + ((r2_ok - 1) * groups) // denom
        labels[ok_idx] = np.where(m_ok, g_ids, 0)

    return labels, reasons


def masked_corr_2d(
    x: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    *,
    method: str = "pearson",
) -> np.ndarray:
    """Vectorized scale-invariant Pearson or Spearman correlation on masked 2D panels.

    Applies the exact same ``STD_TOL * max(1.0, |mean|)`` constant-input guard as
    ``is_constant_1d`` on raw ``x`` and ``y`` before ranking or correlating, so:
    - Large-offset floating-point dust (e.g. ``1e10 + 1e-5``) returns ``NaN``.
    - Small-scale non-constant signals (e.g. ``1e-8``) return exact correlation.
    """
    n_p = mask.sum(axis=1, dtype=np.int64).astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mx_raw = np.where(mask, x, 0.0).sum(axis=1) / n_p
        my_raw = np.where(mask, y, 0.0).sum(axis=1) / n_p
        dx_raw = np.where(mask, x - mx_raw[:, None], 0.0)
        dy_raw = np.where(mask, y - my_raw[:, None], 0.0)
        std_x = np.sqrt((dx_raw * dx_raw).sum(axis=1) / n_p)
        std_y = np.sqrt((dy_raw * dy_raw).sum(axis=1) / n_p)
        tol_x = STD_TOL * np.maximum(1.0, np.abs(mx_raw))
        tol_y = STD_TOL * np.maximum(1.0, np.abs(my_raw))
        non_const = (n_p >= 2.0) & (std_x > tol_x) & (std_y > tol_y)

        if method == "rank":
            rx, _, _ = average_rank_times_two_2d(x, mask)
            ry, _, _ = average_rank_times_two_2d(y, mask)
            xv = rx.astype(np.float64)
            yv = ry.astype(np.float64)
            mx = np.where(mask, xv, 0.0).sum(axis=1) / n_p
            my = np.where(mask, yv, 0.0).sum(axis=1) / n_p
            dx = np.where(mask, xv - mx[:, None], 0.0)
            dy = np.where(mask, yv - my[:, None], 0.0)
        else:
            dx = dx_raw
            dy = dy_raw

        num = (dx * dy).sum(axis=1)
        denom = np.sqrt((dx * dx).sum(axis=1)) * np.sqrt((dy * dy).sum(axis=1))
        corr = np.where(non_const & (denom > 0.0), num / denom, np.nan)
    return np.clip(corr, -1.0, 1.0)
