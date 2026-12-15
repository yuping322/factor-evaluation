"""Single shared cross-sectional grouping implementation.

Both ``evaluate`` and ``factor_portfolios`` call ``assign_cross_section_groups``
so that group membership depends exclusively on point-in-time eligibility and
factor values, never on forward returns or column ordering.
"""

from __future__ import annotations

import numpy as np

STD_TOL: float = 1e-15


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
    if pop_std < STD_TOL:
        return labels, "CONSTANT_INPUT"

    r2 = average_rank_times_two(member_vals)
    # 1 + floor(groups * (rank - 0.5) / n) == 1 + ((r2 - 1) * groups) // (2 * n)
    group_ids = 1 + ((r2 - 1) * groups) // (2 * n_members)
    labels[members] = group_ids
    return labels, None
