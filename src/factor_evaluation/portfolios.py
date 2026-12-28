"""Canonical equal-weight factor portfolios with auditable daily return paths."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pandas as pd

from factor_evaluation._groups import assign_cross_section_groups
from factor_evaluation._settlement import solve_rebalance
from factor_evaluation._validate import (
    validate_aligned_axes,
    validate_and_sort_time_series,
    validate_benchmark_series,
    validate_decision_dates,
    validate_direction,
    validate_eligible_frame,
    validate_float,
    validate_int,
    validate_numeric_frame,
    validate_wide_frame_axes,
)
from factor_evaluation.results import (
    GROUPS_COLUMNS,
    ISSUES_COLUMNS,
    METHOD_VERSION,
    REBALANCES_COLUMNS,
    RELATIVE_COLUMNS,
    SCHEDULE_COLUMNS,
    PortfolioParameters,
    PortfolioResult,
    empty_groups_frame,
    empty_issues_frame,
    empty_rebalances_frame,
    empty_relative_frame,
)

_TERMINAL_REASONS: frozenset[str] = frozenset({"MISSING_HELD_RETURN", "INSOLVENT", "TERMINATED"})


def _solve_constrained_weights(
    raw_w: np.ndarray,
    *,
    lb: np.ndarray | None = None,
    ub: np.ndarray | None = None,
    industry_codes: np.ndarray | None = None,
    max_industry_weight: float | None = None,
) -> np.ndarray:
    """Exact monotonic water-filling allocation subject to box and industry caps.

    Simultaneously enforces:
    - ``w >= lb`` (e.g., sell-blocked floor weights)
    - ``w <= ub`` (e.g., buy-blocked ceilings and single-name ``max_weight``;
      where ``lb > ub`` due to drifted sell-blocked holdings, ``lb`` takes precedence)
    - ``sum_{i in c} w[i] <= max(max_industry_weight, sum_{i in c} lb[i])``
    - ``sum(w) <= 1.0`` (residual stays in cash if constraints are infeasible at 1.0)
    """
    n = raw_w.size
    desired = np.maximum(raw_w.astype(np.float64, copy=False), 0.0)
    w = np.zeros(n, dtype=np.float64) if lb is None else np.maximum(lb.astype(np.float64, copy=True), 0.0)
    if ub is None:
        eff_ub = np.ones(n, dtype=np.float64)
    else:
        eff_ub = np.maximum(ub.astype(np.float64, copy=False), w)

    rem = max(0.0, 1.0 - float(w.sum()))
    if rem <= 1e-15 or not np.any(desired > 0.0):
        return w

    use_ind = max_industry_weight is not None and industry_codes is not None
    if use_ind:
        assert industry_codes is not None
        assert max_industry_weight is not None
        cats, inv = np.unique(industry_codes, return_inverse=True)
        n_cats = cats.size
    else:
        inv = None
        n_cats = 0

    max_iters = n + n_cats + 4
    for _ in range(max_iters):
        if rem <= 1e-12:
            break
        asset_room = np.maximum(0.0, eff_ub - w)
        elig = (desired > 0.0) & (asset_room > 1e-12)
        if use_ind:
            assert inv is not None
            assert max_industry_weight is not None
            ind_w = np.bincount(inv, weights=w, minlength=n_cats)
            ind_room = np.maximum(0.0, max_industry_weight - ind_w)
            elig &= ind_room[inv] > 1e-12
        if not np.any(elig):
            break

        d_elig = desired[elig]
        d_sum = float(d_elig.sum())
        if d_sum <= 0.0:
            break

        # Exact largest step alpha such that no asset cap, industry cap, or total budget is exceeded
        alpha = rem / d_sum
        asset_alpha = float(np.min(asset_room[elig] / d_elig))
        if asset_alpha < alpha:
            alpha = asset_alpha

        if use_ind:
            assert inv is not None
            ind_d = np.bincount(inv[elig], weights=d_elig, minlength=n_cats)
            active_cats = ind_d > 0.0
            if np.any(active_cats):
                ind_alpha = float(np.min(ind_room[active_cats] / ind_d[active_cats]))
                if ind_alpha < alpha:
                    alpha = ind_alpha

        if alpha <= 0.0:
            break
        step = alpha * d_elig
        w[elig] += step
        rem = max(0.0, 1.0 - float(w.sum()))

    return w


def _project_capped_weights(
    raw_w: np.ndarray,
    *,
    max_weight: float | None = None,
    industry_codes: np.ndarray | None = None,
    max_industry_weight: float | None = None,
) -> np.ndarray:
    """Project non-negative weights onto the simplex with single-name and industry caps."""
    w = np.maximum(raw_w.astype(np.float64, copy=True), 0.0)
    total = float(w.sum())
    if total <= 0.0:
        return np.zeros_like(w)
    if max_weight is None and max_industry_weight is None:
        return w / total
    ub = np.full(w.size, max_weight, dtype=np.float64) if max_weight is not None else None
    return _solve_constrained_weights(
        w,
        lb=None,
        ub=ub,
        industry_codes=industry_codes,
        max_industry_weight=max_industry_weight,
    )


def _compute_target_weights(
    members_g: np.ndarray,
    *,
    weighting: Literal["equal", "cap", "sqrt_cap"],
    cap_row: np.ndarray | None,
    max_weight: float | None,
    ind_row: np.ndarray | None,
    max_industry_weight: float | None,
    buy_block_row: np.ndarray | None,
    sell_block_row: np.ndarray | None,
    a_pre: np.ndarray,
    v_pre: float,
    rank_buffer: int,
    factor_row: np.ndarray,
    elig_row: np.ndarray,
) -> np.ndarray:
    """Compute target weights supporting weighting, caps, blocked trades, and rank buffer."""
    n_cols = members_g.size
    eff_members = members_g.copy()

    # Apply sticky rank buffer: retain currently held assets slightly outside group boundary.
    # Use tie-invariant dense/competition rank bounds so column permutation never alters results.
    if rank_buffer > 0 and np.any(a_pre > 0.0):
        valid_u = elig_row & np.isfinite(factor_row)
        u_idx = np.flatnonzero(valid_u)
        if u_idx.size > 0:
            vals_u = factor_row[u_idx]
            sorted_vals = np.sort(vals_u)
            # For each element: min_rank = count strictly smaller, max_rank = count <= minus 1
            min_r = np.searchsorted(sorted_vals, vals_u, side="left")
            max_r = np.searchsorted(sorted_vals, vals_u, side="right") - 1
            lo_ranks = np.full(n_cols, -1, dtype=np.int64)
            hi_ranks = np.full(n_cols, -1, dtype=np.int64)
            lo_ranks[u_idx] = min_r
            hi_ranks[u_idx] = max_r
            grp_lo = lo_ranks[members_g & valid_u]
            grp_hi = hi_ranks[members_g & valid_u]
            if grp_lo.size > 0:
                lo_bound = int(grp_lo.min()) - rank_buffer
                hi_bound = int(grp_hi.max()) + rank_buffer
                keep_buf = (
                    (a_pre > 0.0)
                    & valid_u
                    & (hi_ranks >= lo_bound)
                    & (lo_ranks <= hi_bound)
                )
                eff_members = eff_members | keep_buf

    # Base weights before blocking
    if weighting == "equal":
        raw_w = np.where(eff_members, 1.0, 0.0)
    elif weighting == "cap":
        assert cap_row is not None
        raw_w = np.where(eff_members & np.isfinite(cap_row) & (cap_row > 0.0), cap_row, 0.0)
    elif weighting == "sqrt_cap":
        assert cap_row is not None
        valid_cap = eff_members & np.isfinite(cap_row) & (cap_row > 0.0)
        raw_w = np.where(valid_cap, np.sqrt(np.where(valid_cap, cap_row, 0.0)), 0.0)
    else:
        raise ValueError(f"Unsupported weighting={weighting!r}.")

    prev_w = a_pre / v_pre if v_pre > 0.0 else np.zeros(n_cols, dtype=np.float64)

    # Lower bounds: sell-blocked holdings cannot drop below current pre-trade weight.
    lb: np.ndarray | None = None
    if sell_block_row is not None and v_pre > 0.0:
        lb = np.where(sell_block_row & (prev_w > 0.0), prev_w, 0.0)

    # Upper bounds: combine single-name max_weight and buy_blocked ceilings.
    ub = np.ones(n_cols, dtype=np.float64)
    if max_weight is not None:
        ub = np.minimum(ub, max_weight)
    if buy_block_row is not None and v_pre > 0.0:
        ub = np.where(buy_block_row, np.minimum(ub, prev_w), ub)
        # Also zero out raw_w for buy-blocked assets not currently held
        raw_w = np.where(buy_block_row & (prev_w <= 0.0), 0.0, raw_w)

    return _solve_constrained_weights(
        raw_w,
        lb=lb,
        ub=ub,
        industry_codes=ind_row,
        max_industry_weight=max_industry_weight,
    )

def factor_portfolios(
    factor: pd.DataFrame,
    *,
    asset_returns: pd.DataFrame,
    eligible: pd.DataFrame,
    decision_dates: pd.DatetimeIndex,
    entry_shift: int,
    groups: int,
    min_members: int,
    direction: Literal["high", "low"],
    benchmark_returns: pd.Series,
    buy_cost_bps: float,
    sell_cost_bps: float,
    weighting: Literal["equal", "cap", "sqrt_cap"] = "equal",
    market_cap: pd.DataFrame | None = None,
    max_weight: float | None = None,
    industry: pd.DataFrame | None = None,
    max_industry_weight: float | None = None,
    buy_blocked: pd.DataFrame | None = None,
    sell_blocked: pd.DataFrame | None = None,
    rank_buffer: int = 0,
) -> PortfolioResult:
    """Construct independent long-only group portfolios and daily paths.

    When all optional real-world constraint arguments remain at their defaults
    (``weighting='equal'``, caps/blocks ``None``, ``rank_buffer=0``), output is
    bit-exact with the canonical equal-weight reference contract.
    """
    # 1. Validate scalar parameters
    v_entry_shift = validate_int(entry_shift, "entry_shift", min_value=0)
    v_groups = validate_int(groups, "groups", min_value=2)
    v_min_members = validate_int(min_members, "min_members", min_value=1)
    v_direction = validate_direction(direction)
    v_buy_bps = validate_float(buy_cost_bps, "buy_cost_bps", min_value=0.0, max_exclusive=10000.0)
    v_sell_bps = validate_float(
        sell_cost_bps, "sell_cost_bps", min_value=0.0, max_exclusive=10000.0
    )
    if weighting not in ("equal", "cap", "sqrt_cap"):
        raise ValueError(f"weighting must be 'equal', 'cap', or 'sqrt_cap', got {weighting!r}.")
    if weighting in ("cap", "sqrt_cap") and market_cap is None:
        raise ValueError(f"weighting={weighting!r} requires market_cap.")
    v_max_weight = (
        validate_float(max_weight, "max_weight", min_exclusive=0.0, max_inclusive=1.0)
        if max_weight is not None
        else None
    )
    v_max_ind_weight = (
        validate_float(
            max_industry_weight, "max_industry_weight", min_exclusive=0.0, max_inclusive=1.0
        )
        if max_industry_weight is not None
        else None
    )
    if v_max_ind_weight is not None and industry is None:
        raise ValueError("max_industry_weight requires industry.")
    v_rank_buf = validate_int(rank_buffer, "rank_buffer", min_value=0)

    # 2. Validate axes
    dates, symbols = validate_wide_frame_axes(factor, "factor")
    validate_wide_frame_axes(asset_returns, "asset_returns")
    validate_wide_frame_axes(eligible, "eligible")
    validate_aligned_axes(factor, asset_returns, "factor", "asset_returns")
    validate_aligned_axes(factor, eligible, "factor", "eligible")
    dec_dates, dec_positions = validate_decision_dates(decision_dates, dates, "decision_dates")

    # 3. Validate data arrays
    factor_arr = validate_numeric_frame(factor, "factor")
    ret_arr = validate_numeric_frame(asset_returns, "asset_returns", min_value=-1.0)
    elig_arr = validate_eligible_frame(eligible, "eligible")
    bench_arr = validate_benchmark_series(benchmark_returns, dates, "benchmark_returns")

    cap_arr: np.ndarray | None = None
    if market_cap is not None:
        validate_aligned_axes(factor, market_cap, "factor", "market_cap")
        cap_arr = validate_numeric_frame(market_cap, "market_cap")

    ind_arr: np.ndarray | None = None
    if industry is not None:
        validate_aligned_axes(factor, industry, "factor", "industry")
        raw_ind = industry.to_numpy(dtype=object, copy=False)
        ind_missing = pd.isna(raw_ind)
        ind_arr = np.where(ind_missing, "__MISSING__", raw_ind.astype(str))

    buy_blk_arr: np.ndarray | None = None
    if buy_blocked is not None:
        validate_aligned_axes(factor, buy_blocked, "factor", "buy_blocked")
        buy_blk_arr = validate_eligible_frame(buy_blocked, "buy_blocked")

    sell_blk_arr: np.ndarray | None = None
    if sell_blocked is not None:
        validate_aligned_axes(factor, sell_blocked, "factor", "sell_blocked")
        sell_blk_arr = validate_eligible_frame(sell_blocked, "sell_blocked")

    use_custom_weights = (
        weighting != "equal"
        or v_max_weight is not None
        or v_max_ind_weight is not None
        or buy_blk_arr is not None
        or sell_blk_arr is not None
        or v_rank_buf > 0
    )

    n_dates, n_cols = factor_arr.shape
    end_date = dates[-1]
    dates_ns = dates.to_numpy(dtype="datetime64[ns]", copy=False)
    symbol_names = np.array([str(s) for s in symbols], dtype=object)
    sorted_sym_order = np.argsort(symbol_names, kind="mergesort")
    sorted_sym_names = symbol_names[sorted_sym_order]

    # 4. Build schedule table
    exec_dates_list: list[pd.Timestamp] = []
    sched_reasons: list[object] = []
    exec_to_dec: dict[int, int] = {}

    for dec_pos in dec_positions:
        exec_pos = int(dec_pos) + v_entry_shift
        if exec_pos >= n_dates:
            exec_dates_list.append(pd.NaT)
            sched_reasons.append("OUT_OF_RANGE")
        elif exec_pos == n_dates - 1:
            exec_dates_list.append(dates[exec_pos])
            sched_reasons.append("NO_HOLDING_PERIOD")
        else:
            exec_dates_list.append(dates[exec_pos])
            sched_reasons.append(pd.NA)
            exec_to_dec[exec_pos] = int(dec_pos)

    schedule_index = pd.DatetimeIndex(dec_dates, name="decision_date")
    schedule = pd.DataFrame(
        {
            "execution_date": pd.Series(exec_dates_list, index=schedule_index, dtype="datetime64[ns]"),
            "reason": pd.Series(sched_reasons, index=schedule_index, dtype="string"),
        },
        index=schedule_index,
        columns=list(SCHEDULE_COLUMNS),
    )

    if not exec_to_dec:
        params = PortfolioParameters(
            decision_dates=tuple(dec_dates),
            entry_shift=v_entry_shift,
            groups=v_groups,
            min_members=v_min_members,
            direction=v_direction,
            buy_cost_bps=v_buy_bps,
            sell_cost_bps=v_sell_bps,
            first_execution=None,
            end_date=end_date,
            method_version=METHOD_VERSION,
        )
        return PortfolioResult(
            parameters=params,
            schedule=schedule,
            groups=empty_groups_frame(),
            rebalances=empty_rebalances_frame(),
            relative=empty_relative_frame(),
            issues=empty_issues_frame(),
        )

    first_exec_pos = min(exec_to_dec.keys())
    first_execution = dates[first_exec_pos]
    path_dates = dates[first_exec_pos:]
    n_path_days = len(path_dates)

    buy_rate = v_buy_bps / 10000.0
    sell_rate = v_sell_bps / 10000.0

    # Precompute NaN mask and 1 + r once for the path slice
    ret_nan_arr = np.isnan(ret_arr)
    ret_gross_mult = 1.0 + np.where(ret_nan_arr, 0.0, ret_arr)

    # Per-group state (2D array for fast vectorized non-rebalance drift)
    holdings = np.zeros((v_groups, n_cols), dtype=np.float64)
    held_counts = np.zeros(v_groups, dtype=np.int64)
    cashes = np.ones(v_groups, dtype=np.float64)
    gross_navs = np.ones(v_groups, dtype=np.float64)
    terminated = np.zeros(v_groups, dtype=bool)
    zero_row = np.zeros(n_cols, dtype=np.float64)

    # Pre-allocate groups table columns (n_path_days * v_groups rows)
    total_rows = n_path_days * v_groups
    g_start_val = np.full(total_rows, np.nan, dtype=np.float64)
    g_pre_val = np.full(total_rows, np.nan, dtype=np.float64)
    g_gross_ret = np.full(total_rows, np.nan, dtype=np.float64)
    g_buy_val = np.full(total_rows, np.nan, dtype=np.float64)
    g_sell_val = np.full(total_rows, np.nan, dtype=np.float64)
    g_buy_ratio = np.full(total_rows, np.nan, dtype=np.float64)
    g_sell_ratio = np.full(total_rows, np.nan, dtype=np.float64)
    g_traded_ratio = np.full(total_rows, np.nan, dtype=np.float64)
    g_fee = np.full(total_rows, np.nan, dtype=np.float64)
    g_fee_rate = np.full(total_rows, np.nan, dtype=np.float64)
    g_net_ret = np.full(total_rows, np.nan, dtype=np.float64)
    g_gross_nav = np.full(total_rows, np.nan, dtype=np.float64)
    g_net_nav = np.full(total_rows, np.nan, dtype=np.float64)
    g_n_selected: list[object] = [pd.NA] * total_rows
    g_n_held: list[object] = [pd.NA] * total_rows
    g_cash_weight = np.full(total_rows, np.nan, dtype=np.float64)
    g_reason: list[object] = [pd.NA] * total_rows

    # Vectorized chunk accumulators for rebalances and issues
    reb_date_chunks: list[np.ndarray] = []
    reb_group_chunks: list[np.ndarray] = []
    reb_sym_chunks: list[np.ndarray] = []
    reb_dec_chunks: list[np.ndarray] = []
    reb_pre_chunks: list[np.ndarray] = []
    reb_tw_chunks: list[np.ndarray] = []
    reb_post_chunks: list[np.ndarray] = []
    reb_trade_chunks: list[np.ndarray] = []
    reb_fee_chunks: list[np.ndarray] = []

    issue_keys: list[tuple[pd.Timestamp, int, str]] = []
    issue_reasons: list[str] = []

    # Relative table arrays
    rel_bench_ret = np.full(n_path_days, np.nan, dtype=np.float64)
    rel_bench_nav = np.full(n_path_days, np.nan, dtype=np.float64)
    rel_high_act = np.full(n_path_days, np.nan, dtype=np.float64)
    rel_low_act = np.full(n_path_days, np.nan, dtype=np.float64)
    rel_sel_act = np.full(n_path_days, np.nan, dtype=np.float64)
    rel_sel_nav = np.full(n_path_days, np.nan, dtype=np.float64)
    rel_hml = np.full(n_path_days, np.nan, dtype=np.float64)
    rel_reasons: list[object] = [pd.NA] * n_path_days

    bench_nav_running = 1.0
    bench_gap_seen = False

    # Daily simulation loop from first_exec_pos to n_dates - 1
    for step in range(n_path_days):
        idx = first_exec_pos + step
        r_nan_row = ret_nan_arr[idx]
        r_mult_row = ret_gross_mult[idx]
        is_rebalance_day = idx in exec_to_dec

        if is_rebalance_day:
            dec_pos = exec_to_dec[idx]
            cur_date_ns = dates_ns[idx]
            dec_date_ns = dates_ns[dec_pos]
            rebal_labels, _ = assign_cross_section_groups(
                factor_arr[dec_pos],
                elig_arr[dec_pos],
                v_groups,
                date_label=dates[dec_pos].date().isoformat(),
            )
        else:
            rebal_labels = None
            cur_date_ns = np.datetime64("NaT", "ns")
            dec_date_ns = np.datetime64("NaT", "ns")

        row_base = step * v_groups
        # Precompute drifted holdings & start values across all groups in 2D
        start_vals = cashes + holdings.sum(axis=1)
        has_any_nan = bool(r_nan_row.any())

        for g_idx in range(v_groups):
            g_num = g_idx + 1
            pos_row = row_base + g_idx

            if terminated[g_idx]:
                g_reason[pos_row] = "TERMINATED"
                continue

            a_prev = holdings[g_idx]
            cash_prev = float(cashes[g_idx])
            start_val = float(start_vals[g_idx])
            g_start_val[pos_row] = start_val

            n_held_prev = int(held_counts[g_idx])
            if n_held_prev > 0:
                if has_any_nan:
                    missing_held = (a_prev > 0.0) & r_nan_row
                    if missing_held.any():
                        cur_date = dates[idx]
                        miss_sorted = np.flatnonzero(missing_held[sorted_sym_order])
                        for s_pos in miss_sorted:
                            issue_keys.append((cur_date, g_num, str(sorted_sym_names[s_pos])))
                            issue_reasons.append("MISSING_HELD_RETURN")
                        g_reason[pos_row] = "MISSING_HELD_RETURN"
                        terminated[g_idx] = True
                        continue
                a_pre = a_prev * r_mult_row
            else:
                a_pre = zero_row

            v_pre = cash_prev + float(a_pre.sum())
            gross_ret = v_pre / start_val - 1.0
            if not (math.isfinite(v_pre) and math.isfinite(gross_ret)):
                cur_date_str = dates[idx].date().isoformat()
                raise FloatingPointError(
                    f"Non-finite pre-trade value or gross return for group {g_num} on {cur_date_str}."
                )

            g_pre_val[pos_row] = v_pre
            g_gross_ret[pos_row] = gross_ret

            # Insolvency check (V == 0)
            if v_pre <= 0.0:
                gross_navs[g_idx] = 0.0
                holdings[g_idx] = 0.0
                held_counts[g_idx] = 0
                cashes[g_idx] = 0.0
                g_buy_val[pos_row] = 0.0
                g_sell_val[pos_row] = 0.0
                g_fee[pos_row] = 0.0
                g_net_ret[pos_row] = -1.0
                g_gross_nav[pos_row] = 0.0
                g_net_nav[pos_row] = 0.0
                g_n_held[pos_row] = 0
                g_reason[pos_row] = "INSOLVENT"
                terminated[g_idx] = True
                continue

            if is_rebalance_day:
                assert rebal_labels is not None
                members_g = rebal_labels == g_num
                n_sel = int(members_g.sum())
                g_n_selected[pos_row] = n_sel

                floors_val: np.ndarray | None = None
                if sell_blk_arr is not None and v_pre > 0.0:
                    sb_mask = sell_blk_arr[idx] & (a_pre > 0.0)
                    if np.any(sb_mask):
                        floors_val = np.where(sb_mask, a_pre, 0.0)

                target_w = np.zeros(n_cols, dtype=np.float64)
                if n_sel == 0:
                    g_reason[pos_row] = "NO_SELECTION"
                    if floors_val is not None:
                        target_w = floors_val / v_pre
                elif n_sel < v_min_members:
                    g_reason[pos_row] = "BELOW_MIN_MEMBERS"
                    if floors_val is not None:
                        target_w = floors_val / v_pre
                elif not use_custom_weights:
                    target_w[members_g] = 1.0 / n_sel
                else:
                    dec_pos_cur = exec_to_dec[idx]
                    target_w = _compute_target_weights(
                        members_g,
                        weighting=weighting,
                        cap_row=cap_arr[dec_pos_cur] if cap_arr is not None else None,
                        max_weight=v_max_weight,
                        ind_row=ind_arr[dec_pos_cur] if ind_arr is not None else None,
                        max_industry_weight=v_max_ind_weight,
                        buy_block_row=buy_blk_arr[idx] if buy_blk_arr is not None else None,
                        sell_block_row=sell_blk_arr[idx] if sell_blk_arr is not None else None,
                        a_pre=a_pre,
                        v_pre=v_pre,
                        rank_buffer=v_rank_buf,
                        factor_row=factor_arr[dec_pos_cur],
                        elig_row=elig_arr[dec_pos_cur],
                    )

                settled = solve_rebalance(
                    a_pre,
                    cash_prev,
                    target_w,
                    buy_rate,
                    sell_rate,
                    min_post_values=floors_val,
                )
                z_val = settled.post_value_total
                holdings[g_idx] = settled.post_values
                held_counts[g_idx] = int((settled.post_values > 0.0).sum())
                cashes[g_idx] = settled.cash_after
                buy_val = settled.buy_value
                sell_val = settled.sell_value
                fee_val = settled.fee

                # Record rebalances for union of pre_value > 0 or target_weight > 0, sorted by symbol
                active_mask = (a_pre > 0.0) | (target_w > 0.0)
                active_sorted_pos = np.flatnonzero(active_mask[sorted_sym_order])
                if active_sorted_pos.size > 0:
                    active_orig = sorted_sym_order[active_sorted_pos]
                    k = active_sorted_pos.size
                    reb_date_chunks.append(np.full(k, cur_date_ns, dtype="datetime64[ns]"))
                    reb_group_chunks.append(np.full(k, g_num, dtype=np.int64))
                    reb_sym_chunks.append(sorted_sym_names[active_sorted_pos])
                    reb_dec_chunks.append(np.full(k, dec_date_ns, dtype="datetime64[ns]"))
                    reb_pre_chunks.append(a_pre[active_orig])
                    reb_tw_chunks.append(target_w[active_orig])
                    reb_post_chunks.append(settled.post_values[active_orig])
                    reb_trade_chunks.append(settled.trade_values[active_orig])
                    reb_fee_chunks.append(settled.symbol_fees[active_orig])
            else:
                z_val = v_pre
                if n_held_prev > 0:
                    holdings[g_idx] = a_pre
                    held_counts[g_idx] = int((a_pre > 0.0).sum())
                buy_val = 0.0
                sell_val = 0.0
                fee_val = 0.0

            net_ret = z_val / start_val - 1.0
            new_gross_nav = float(gross_navs[g_idx]) * (1.0 + gross_ret)
            gross_navs[g_idx] = new_gross_nav
            cash_w = float(cashes[g_idx]) / z_val

            if not (
                math.isfinite(net_ret)
                and math.isfinite(new_gross_nav)
                and math.isfinite(cash_w)
            ):
                cur_date_str = dates[idx].date().isoformat()
                raise FloatingPointError(
                    f"Non-finite daily portfolio metric for group {g_num} on {cur_date_str}."
                )

            g_buy_val[pos_row] = buy_val
            g_sell_val[pos_row] = sell_val
            g_buy_ratio[pos_row] = buy_val / v_pre
            g_sell_ratio[pos_row] = sell_val / v_pre
            g_traded_ratio[pos_row] = (buy_val + sell_val) / v_pre
            g_fee[pos_row] = fee_val
            g_fee_rate[pos_row] = fee_val / v_pre
            g_net_ret[pos_row] = net_ret
            g_gross_nav[pos_row] = new_gross_nav
            g_net_nav[pos_row] = z_val
            g_n_held[pos_row] = int(held_counts[g_idx])
            g_cash_weight[pos_row] = cash_w

        # Populate relative table row for this date
        if step == 0:
            b_ret = 0.0
            b_nav = 1.0
        else:
            b_ret = float(bench_arr[idx])
            if math.isnan(b_ret):
                bench_gap_seen = True
                b_nav = math.nan
            elif bench_gap_seen:
                b_nav = math.nan
            else:
                bench_nav_running *= 1.0 + b_ret
                if not math.isfinite(bench_nav_running):
                    cur_date_str = dates[idx].date().isoformat()
                    raise FloatingPointError(f"Non-finite benchmark NAV on {cur_date_str}.")
                b_nav = bench_nav_running

        rel_bench_ret[step] = b_ret
        rel_bench_nav[step] = b_nav

        low_pos = row_base
        high_pos = row_base + (v_groups - 1)
        sel_pos = high_pos if v_direction == "high" else low_pos

        low_net = g_net_ret[low_pos]
        high_net = g_net_ret[high_pos]
        low_gross = g_gross_ret[low_pos]
        high_gross = g_gross_ret[high_pos]
        sel_net_nav = g_net_nav[sel_pos]

        if not (math.isnan(high_net) or math.isnan(b_ret)):
            rel_high_act[step] = high_net - b_ret
        if not (math.isnan(low_net) or math.isnan(b_ret)):
            rel_low_act[step] = low_net - b_ret
        rel_sel_act[step] = rel_high_act[step] if v_direction == "high" else rel_low_act[step]
        if not (math.isnan(sel_net_nav) or math.isnan(b_nav)) and b_nav > 0.0:
            with np.errstate(over="ignore"):
                ratio = float(sel_net_nav) / float(b_nav)
            if math.isfinite(ratio):
                rel_sel_nav[step] = ratio
        if not (math.isnan(high_gross) or math.isnan(low_gross)):
            rel_hml[step] = high_gross - low_gross

        low_r = g_reason[low_pos]
        high_r = g_reason[high_pos]
        path_incomplete = (isinstance(low_r, str) and low_r in _TERMINAL_REASONS) or (
            isinstance(high_r, str) and high_r in _TERMINAL_REASONS
        )
        if path_incomplete:
            rel_reasons[step] = "PATH_INCOMPLETE"
        elif bench_gap_seen:
            rel_reasons[step] = "BENCHMARK_GAP"

    # Build output DataFrames
    groups_index = pd.MultiIndex.from_product(
        [path_dates, pd.Index(range(1, v_groups + 1), dtype="int64")],
        names=["date", "group"],
    )
    groups_df = pd.DataFrame(
        {
            "start_value": g_start_val,
            "pre_trade_value": g_pre_val,
            "gross_return": g_gross_ret,
            "buy_value": g_buy_val,
            "sell_value": g_sell_val,
            "buy_ratio": g_buy_ratio,
            "sell_ratio": g_sell_ratio,
            "traded_ratio": g_traded_ratio,
            "fee": g_fee,
            "fee_rate": g_fee_rate,
            "net_return": g_net_ret,
            "gross_nav": g_gross_nav,
            "net_nav": g_net_nav,
            "n_selected": pd.Series(g_n_selected, index=groups_index, dtype="Int64"),
            "n_held": pd.Series(g_n_held, index=groups_index, dtype="Int64"),
            "cash_weight": g_cash_weight,
            "reason": pd.Series(g_reason, index=groups_index, dtype="string"),
        },
        index=groups_index,
        columns=list(GROUPS_COLUMNS),
    )

    if reb_date_chunks:
        reb_index = pd.MultiIndex.from_arrays(
            [
                pd.DatetimeIndex(np.concatenate(reb_date_chunks)),
                pd.Index(np.concatenate(reb_group_chunks), dtype="int64"),
                pd.Index(np.concatenate(reb_sym_chunks), dtype="object"),
            ],
            names=["date", "group", "symbol"],
        )
        rebalances_df = pd.DataFrame(
            {
                "decision_date": np.concatenate(reb_dec_chunks),
                "pre_value": np.concatenate(reb_pre_chunks),
                "target_weight": np.concatenate(reb_tw_chunks),
                "post_value": np.concatenate(reb_post_chunks),
                "trade_value": np.concatenate(reb_trade_chunks),
                "fee": np.concatenate(reb_fee_chunks),
            },
            index=reb_index,
            columns=list(REBALANCES_COLUMNS),
        )
    else:
        rebalances_df = empty_rebalances_frame()

    relative_df = pd.DataFrame(
        {
            "benchmark_return": rel_bench_ret,
            "benchmark_nav": rel_bench_nav,
            "high_active": rel_high_act,
            "low_active": rel_low_act,
            "selected_active": rel_sel_act,
            "selected_relative_nav": rel_sel_nav,
            "high_minus_low": rel_hml,
            "reason": pd.Series(rel_reasons, index=path_dates, dtype="string"),
        },
        index=path_dates,
        columns=list(RELATIVE_COLUMNS),
    )

    if issue_keys:
        issue_index = pd.MultiIndex.from_tuples(issue_keys, names=["date", "group", "symbol"])
        issues_df = pd.DataFrame(
            {"reason": pd.Series(issue_reasons, index=issue_index, dtype="string")},
            index=issue_index,
            columns=list(ISSUES_COLUMNS),
        )
    else:
        issues_df = empty_issues_frame()

    params = PortfolioParameters(
        decision_dates=tuple(dec_dates),
        entry_shift=v_entry_shift,
        groups=v_groups,
        min_members=v_min_members,
        direction=v_direction,
        buy_cost_bps=v_buy_bps,
        sell_cost_bps=v_sell_bps,
        first_execution=first_execution,
        end_date=end_date,
        method_version=METHOD_VERSION,
    )

    return PortfolioResult(
        parameters=params,
        schedule=schedule,
        groups=groups_df,
        rebalances=rebalances_df,
        relative=relative_df,
        issues=issues_df,
    )


def build_pool_benchmarks(
    asset_returns: pd.DataFrame,
    eligible: pd.DataFrame,
    *,
    market_cap: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build daily pool benchmark return series (equal-weight and optional lagged cap-weight)."""
    dates, _ = validate_wide_frame_axes(asset_returns, "asset_returns")
    validate_wide_frame_axes(eligible, "eligible")
    validate_aligned_axes(asset_returns, eligible, "asset_returns", "eligible")
    r_arr = validate_numeric_frame(asset_returns, "asset_returns", min_value=-1.0)
    e_arr = validate_eligible_frame(eligible, "eligible")

    mask_ew = e_arr & np.isfinite(r_arr)
    cnt_ew = mask_ew.sum(axis=1)
    ew = np.full(len(dates), np.nan, dtype=np.float64)
    has_ew = cnt_ew > 0
    ew[has_ew] = np.where(mask_ew[has_ew], r_arr[has_ew], 0.0).sum(axis=1) / cnt_ew[has_ew]

    data: dict[str, np.ndarray] = {"equal_weight": ew}

    if market_cap is not None:
        validate_wide_frame_axes(market_cap, "market_cap")
        validate_aligned_axes(asset_returns, market_cap, "asset_returns", "market_cap")
        cap_arr = validate_numeric_frame(market_cap, "market_cap")
        # Lag market cap by 1 bar so weights are strictly known prior to day t's return.
        cap_lag = np.full_like(cap_arr, np.nan)
        if cap_arr.shape[0] > 1:
            cap_lag[1:] = cap_arr[:-1]
        mask_cw = mask_ew & np.isfinite(cap_lag) & (cap_lag > 0.0)
        w_sum = np.where(mask_cw, cap_lag, 0.0).sum(axis=1)
        cw = np.full(len(dates), np.nan, dtype=np.float64)
        has_cw = w_sum > 0.0
        cw[has_cw] = (
            np.where(mask_cw[has_cw], cap_lag[has_cw] * r_arr[has_cw], 0.0).sum(axis=1)
            / w_sum[has_cw]
        )
        data["cap_weight"] = cw

    return pd.DataFrame(data, index=dates)


def decompose_active_return(
    portfolio_returns: pd.Series,
    market_returns: pd.Series,
    pool_returns: pd.Series,
    *,
    periods_per_year: int = 252,
) -> dict[str, float]:
    """Decompose total active return (portfolio - market) into pool beta and selection alpha."""
    v_ppy = validate_int(periods_per_year, "periods_per_year", min_value=1)
    port_s = validate_and_sort_time_series(portfolio_returns, "portfolio_returns", expected_type="series")
    mkt_s = validate_and_sort_time_series(market_returns, "market_returns", expected_type="series")
    pool_s = validate_and_sort_time_series(pool_returns, "pool_returns", expected_type="series")
    for s_name, s_obj in (
        ("portfolio_returns", port_s),
        ("market_returns", mkt_s),
        ("pool_returns", pool_s),
    ):
        arr = s_obj.to_numpy(dtype=np.float64, copy=False)
        if np.isinf(arr).any():
            raise ValueError(f"Parameter '{s_name}' must not contain +/-inf values.")
        finite = arr[np.isfinite(arr)]
        if finite.size > 0 and float(np.min(finite)) < -1.0:
            raise ValueError(f"Parameter '{s_name}' must be >= -1.0.")
    aligned = pd.concat(
        [
            port_s.rename("port"),
            mkt_s.rename("mkt"),
            pool_s.rename("pool"),
        ],
        axis=1,
    ).dropna()
    n = int(len(aligned))
    if n == 0:
        return {
            "n_obs": 0.0,
            "total_active_ann": math.nan,
            "pool_beta_ann": math.nan,
            "stock_selection_ann": math.nan,
            "total_active_cum": math.nan,
            "pool_beta_cum": math.nan,
            "stock_selection_cum": math.nan,
            "selection_hit_rate": math.nan,
            "pool_beta_hit_rate": math.nan,
        }

    port = aligned["port"].to_numpy(dtype=np.float64)
    mkt = aligned["mkt"].to_numpy(dtype=np.float64)
    pool = aligned["pool"].to_numpy(dtype=np.float64)

    total_act = port - mkt
    pool_beta = pool - mkt
    selection = port - pool

    def _safe_compound(arr: np.ndarray) -> float:
        if arr.size == 0:
            return 1.0
        if np.all(arr > -1.0):
            log_w = float(np.sum(np.log1p(arr)))
            if log_w > 709.0:
                return math.inf
            if log_w < -709.0:
                return 0.0
            return math.exp(log_w)
        with np.errstate(over="ignore"):
            return float(np.prod(1.0 + arr))

    w_port = _safe_compound(port)
    w_mkt = _safe_compound(mkt)
    w_pool = _safe_compound(pool)

    return {
        "n_obs": float(n),
        "total_active_ann": float(np.mean(total_act) * v_ppy),
        "pool_beta_ann": float(np.mean(pool_beta) * v_ppy),
        "stock_selection_ann": float(np.mean(selection) * v_ppy),
        "total_active_cum": float(w_port - w_mkt),
        "pool_beta_cum": float(w_pool - w_mkt),
        "stock_selection_cum": float(w_port - w_pool),
        "selection_hit_rate": float(np.mean(selection > 0.0)),
        "pool_beta_hit_rate": float(np.mean(pool_beta > 0.0)),
    }


def evaluate_rebalance_phases(
    factor: pd.DataFrame,
    *,
    asset_returns: pd.DataFrame,
    eligible: pd.DataFrame,
    horizon: int,
    entry_shift: int = 0,
    groups: int = 5,
    min_members: int = 1,
    direction: Literal["high", "low"] = "high",
    benchmark_returns: pd.Series,
    buy_cost_bps: float = 0.0,
    sell_cost_bps: float = 0.0,
    phases: list[int] | tuple[int, ...] | None = None,
    periods_per_year: int = 252,
    min_periods: int = 2,
    **portfolio_kwargs: object,
) -> pd.DataFrame:
    """Evaluate portfolio performance across calendar rebalance start-date phases."""
    from factor_evaluation.performance import summarize_portfolios

    validate_wide_frame_axes(factor, "factor")
    v_h = validate_int(horizon, "horizon", min_value=1)
    v_groups = validate_int(groups, "groups", min_value=2)
    v_dir = validate_direction(direction)
    sel_group = v_groups if v_dir == "high" else 1

    if phases is None:
        if v_h <= 5:
            phase_list = list(range(v_h))
        else:
            phase_list = sorted({int(round(x)) for x in np.linspace(0, v_h - 1, num=5)})
    else:
        phase_list = []
        for p in phases:
            vp = validate_int(p, "phase", min_value=0)
            if vp >= v_h:
                raise ValueError(f"Parameter 'phase' must be < horizon ({v_h}), got {vp}.")
            phase_list.append(vp)
        if not phase_list:
            raise ValueError("Parameter 'phases' must be non-empty.")
        if len(set(phase_list)) != len(phase_list):
            raise ValueError("Parameter 'phases' must not contain duplicate values.")

    rows: list[dict[str, float | int]] = []
    dates = factor.index
    for p in phase_list:
        dec = dates[p::v_h]
        if len(dec) == 0:
            continue
        pf = factor_portfolios(
            factor,
            asset_returns=asset_returns,
            eligible=eligible,
            decision_dates=dec,
            entry_shift=entry_shift,
            groups=v_groups,
            min_members=min_members,
            direction=v_dir,
            benchmark_returns=benchmark_returns,
            buy_cost_bps=buy_cost_bps,
            sell_cost_bps=sell_cost_bps,
            **portfolio_kwargs,  # type: ignore[arg-type]
        )
        summ = summarize_portfolios(
            pf,
            periods_per_year=periods_per_year,
            risk_free_annual=0.0,
            min_periods=min_periods,
        )
        row = summ.loc[sel_group]
        rows.append(
            {
                "phase": int(p),
                "cagr": float(row["cagr"]),
                "sharpe": float(row["sharpe"]),
                "max_drawdown": float(row["max_drawdown"]),
                "total_return": float(row["total_return"]),
                "information_ratio": float(row["information_ratio"]),
            }
        )
    return pd.DataFrame(
        rows,
        columns=["phase", "cagr", "sharpe", "max_drawdown", "total_return", "information_ratio"],
    )


def stress_test_portfolios(
    factor: pd.DataFrame,
    *,
    asset_returns: pd.DataFrame,
    eligible: pd.DataFrame,
    decision_dates: pd.DatetimeIndex,
    entry_shift: int = 0,
    groups: int = 5,
    min_members: int = 1,
    direction: Literal["high", "low"] = "high",
    benchmark_returns: pd.Series,
    cost_multipliers: tuple[float, ...] = (1.0, 2.0, 3.0),
    base_buy_cost_bps: float = 10.0,
    base_sell_cost_bps: float = 15.0,
    entry_shifts: tuple[int, ...] | None = None,
    periods_per_year: int = 252,
    min_periods: int = 2,
    **portfolio_kwargs: object,
) -> pd.DataFrame:
    """Run a cost-multiplier and execution-delay stress grid for the selected group."""
    from factor_evaluation.performance import summarize_portfolios

    v_groups = validate_int(groups, "groups", min_value=2)
    v_dir = validate_direction(direction)
    sel_group = v_groups if v_dir == "high" else 1
    v_base_buy = validate_float(base_buy_cost_bps, "base_buy_cost_bps", min_value=0.0)
    v_base_sell = validate_float(base_sell_cost_bps, "base_sell_cost_bps", min_value=0.0)
    shifts = (validate_int(entry_shift, "entry_shift", min_value=0),) if entry_shifts is None else tuple(
        validate_int(s, "entry_shift", min_value=0) for s in entry_shifts
    )
    if not shifts:
        raise ValueError("Parameter 'entry_shifts' must be non-empty.")
    if not cost_multipliers:
        raise ValueError("Parameter 'cost_multipliers' must be non-empty.")

    rows: list[dict[str, float | int]] = []
    for sh in shifts:
        for mult in cost_multipliers:
            v_mult = validate_float(mult, "cost_multiplier", min_value=0.0)
            buy_bps = v_base_buy * v_mult
            sell_bps = v_base_sell * v_mult
            pf = factor_portfolios(
                factor,
                asset_returns=asset_returns,
                eligible=eligible,
                decision_dates=decision_dates,
                entry_shift=sh,
                groups=v_groups,
                min_members=min_members,
                direction=v_dir,
                benchmark_returns=benchmark_returns,
                buy_cost_bps=buy_bps,
                sell_cost_bps=sell_bps,
                **portfolio_kwargs,  # type: ignore[arg-type]
            )
            summ = summarize_portfolios(
                pf,
                periods_per_year=periods_per_year,
                risk_free_annual=0.0,
                min_periods=min_periods,
            )
            row = summ.loc[sel_group]
            rows.append(
                {
                    "cost_multiplier": float(v_mult),
                    "buy_cost_bps": float(buy_bps),
                    "sell_cost_bps": float(sell_bps),
                    "entry_shift": int(sh),
                    "cagr": float(row["cagr"]),
                    "sharpe": float(row["sharpe"]),
                    "max_drawdown": float(row["max_drawdown"]),
                    "total_return": float(row["total_return"]),
                    "cost_drag": float(row["cost_drag"]),
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "cost_multiplier",
            "buy_cost_bps",
            "sell_cost_bps",
            "entry_shift",
            "cagr",
            "sharpe",
            "max_drawdown",
            "total_return",
            "cost_drag",
        ],
    )



def staggered_factor_portfolios(
    factor: pd.DataFrame,
    *,
    asset_returns: pd.DataFrame,
    eligible: pd.DataFrame,
    rebalance_every: int,
    n_tranches: int = 4,
    entry_shift: int = 1,
    groups: int = 5,
    min_members: int = 2,
    direction: Literal["high", "low"] = "high",
    benchmark_returns: pd.Series,
    buy_cost_bps: float = 0.0,
    sell_cost_bps: float = 0.0,
    weighting: Literal["equal", "cap", "sqrt_cap"] = "equal",
    market_cap: pd.DataFrame | None = None,
    max_weight: float | None = None,
    industry: pd.DataFrame | None = None,
    max_industry_weight: float | None = None,
    buy_blocked: pd.DataFrame | None = None,
    sell_blocked: pd.DataFrame | None = None,
    rank_buffer: int = 0,
) -> PortfolioResult:
    """Average ``n_tranches`` evenly phase-shifted quantile portfolios to eliminate single-day phase luck.

    Each tranche ``k`` uses decision dates offset by ``round(k * rebalance_every / n_tranches)``.
    Daily net/gross returns, turnovers, and costs are equal-weighted across active tranches so
    the composite portfolio mirrors live staggered-tranche execution.
    """
    rebalance_every = validate_int(rebalance_every, "rebalance_every", min_value=1)
    n_tranches = validate_int(n_tranches, "n_tranches", min_value=1)
    validate_wide_frame_axes(asset_returns, "asset_returns")
    valid_dates = asset_returns.index
    eff_tranches = min(n_tranches, rebalance_every)
    offsets = sorted({int(round(k * rebalance_every / eff_tranches)) % rebalance_every for k in range(eff_tranches)})

    tranche_results: list[PortfolioResult] = []
    for off in offsets:
        d_dates = pd.DatetimeIndex(valid_dates[off::rebalance_every])
        if len(d_dates) < 2:
            continue
        pf_k = factor_portfolios(
            factor,
            asset_returns=asset_returns,
            eligible=eligible,
            decision_dates=d_dates,
            entry_shift=entry_shift,
            groups=groups,
            min_members=min_members,
            direction=direction,
            benchmark_returns=benchmark_returns,
            buy_cost_bps=buy_cost_bps,
            sell_cost_bps=sell_cost_bps,
            weighting=weighting,
            market_cap=market_cap,
            max_weight=max_weight,
            industry=industry,
            max_industry_weight=max_industry_weight,
            buy_blocked=buy_blocked,
            sell_blocked=sell_blocked,
            rank_buffer=rank_buffer,
        )
        tranche_results.append(pf_k)

    if not tranche_results:
        d_dates = pd.DatetimeIndex(valid_dates[::rebalance_every])
        return factor_portfolios(
            factor,
            asset_returns=asset_returns,
            eligible=eligible,
            decision_dates=d_dates,
            entry_shift=entry_shift,
            groups=groups,
            min_members=min_members,
            direction=direction,
            benchmark_returns=benchmark_returns,
            buy_cost_bps=buy_cost_bps,
            sell_cost_bps=sell_cost_bps,
            weighting=weighting,
            market_cap=market_cap,
            max_weight=max_weight,
            industry=industry,
            max_industry_weight=max_industry_weight,
            buy_blocked=buy_blocked,
            sell_blocked=sell_blocked,
            rank_buffer=rank_buffer,
        )

    if len(tranche_results) == 1:
        return tranche_results[0]

    active_tranches = [
        r for r in tranche_results if r.parameters.first_execution is not None and not r.groups.empty
    ]
    if not active_tranches:
        return tranche_results[0]
    if len(active_tranches) == 1:
        return active_tranches[0]

    tranche_results = active_tranches
    base = min(tranche_results, key=lambda r: r.groups.index.get_level_values("date").min())
    num_group_cols = [c for c in GROUPS_COLUMNS if c != "reason"]
    all_dates = (
        pd.DatetimeIndex(
            sorted({d for r in tranche_results for d in r.groups.index.get_level_values("date").unique()})
        )
    )
    all_group_ids = pd.Index(range(1, int(groups) + 1), dtype="int64")
    full_idx = pd.MultiIndex.from_product([all_dates, all_group_ids], names=["date", "group"])

    # Each tranche is a fixed 1/K capital sleeve: before a tranche's start date it sits in
    # 100% cash (0 return, 0 fee, 0 turnover, cash_weight=1.0) so staggered entry fees sum
    # to exactly 1.0x rather than H_K = 1 + 1/2 + ... + 1/K.
    aligned_tranches: list[pd.DataFrame] = []
    aligned_reasons: list[pd.Series] = []
    zero_fill_cols = [
        c
        for c in num_group_cols
        if c not in ("gross_nav", "net_nav", "cash_weight")
    ]
    for r in tranche_results:
        r_start = r.groups.index.get_level_values("date").min()
        df_r = r.groups[num_group_cols].reindex(full_idx)
        pre_start = df_r.index.get_level_values("date") < r_start
        if bool(pre_start.any()):
            df_r.loc[pre_start, zero_fill_cols] = 0.0
            df_r.loc[pre_start, ["gross_nav", "net_nav", "cash_weight"]] = 1.0
        aligned_tranches.append(df_r)
        r_reason = r.groups["reason"].fillna("").reindex(full_idx, fill_value="")
        aligned_reasons.append(r_reason)

    avg_groups = sum(aligned_tranches) / float(len(aligned_tranches))
    # Propagate terminal tranche failures instead of silently wiping reasons to "".
    all_reasons = pd.concat(aligned_reasons, axis=0)
    term_priority = ("MISSING_HELD_RETURN", "INSOLVENT", "TERMINATED")

    def _merge_reason(s: pd.Series) -> str:
        vals = set(s.tolist())
        for tr in term_priority:
            if tr in vals:
                return tr
        return ""

    merged_reasons = all_reasons.groupby(level=["date", "group"], sort=True).apply(_merge_reason)
    merged_reasons_al = merged_reasons.reindex(avg_groups.index).fillna("")
    raw_avg_gross_nav = avg_groups["gross_nav"].copy()
    has_term = merged_reasons_al.isin(term_priority)
    if bool(has_term.any()):
        avg_groups.loc[has_term, ["gross_return", "net_return"]] = np.nan
    gross_nav = (1.0 + avg_groups["gross_return"].fillna(0.0)).groupby(level="group").cumprod()
    net_nav = (1.0 + avg_groups["net_return"].fillna(0.0)).groupby(level="group").cumprod()
    avg_groups["gross_nav"] = gross_nav.where(avg_groups["gross_return"].notna(), np.nan)
    avg_groups["net_nav"] = net_nav.where(avg_groups["net_return"].notna(), np.nan)
    is_insolvent = merged_reasons_al.eq("INSOLVENT")
    if bool(is_insolvent.any()):
        avg_groups.loc[is_insolvent, "net_nav"] = 0.0
        avg_groups.loc[is_insolvent, "gross_nav"] = (
            raw_avg_gross_nav.loc[is_insolvent].fillna(0.0).clip(lower=0.0)
        )
    avg_groups["reason"] = merged_reasons_al.astype("string")
    avg_groups = avg_groups.reindex(columns=list(GROUPS_COLUMNS))

    path_dates = avg_groups.index.get_level_values("date").unique().sort_values()
    # Use the earliest tranche's benchmark path so later tranches' step==0 (0.0) never dilute benchmark_return.
    bench_ret = base.relative["benchmark_return"].reindex(path_dates).astype(np.float64)
    bench_nav_arr = np.full(len(path_dates), np.nan, dtype=np.float64)
    bench_gap_flags = np.zeros(len(path_dates), dtype=bool)
    bench_gap_seen = False
    bench_nav_running = 1.0
    for i, b_val in enumerate(bench_ret.to_numpy(dtype=np.float64, copy=False)):
        if i == 0:
            bench_nav_arr[i] = 1.0
            continue
        if math.isnan(b_val):
            bench_gap_seen = True
            bench_nav_arr[i] = np.nan
        elif bench_gap_seen:
            bench_nav_arr[i] = np.nan
        else:
            bench_nav_running *= 1.0 + b_val
            if not math.isfinite(bench_nav_running):
                cur_date_str = path_dates[i].date().isoformat()
                raise FloatingPointError(f"Non-finite benchmark NAV on {cur_date_str}.")
            bench_nav_arr[i] = bench_nav_running
        bench_gap_flags[i] = bench_gap_seen
    bench_nav = pd.Series(bench_nav_arr, index=path_dates, dtype=np.float64)

    net_unstacked = avg_groups["net_return"].unstack("group").reindex(path_dates)  # noqa: PD010
    gross_unstacked = avg_groups["gross_return"].unstack("group").reindex(path_dates)  # noqa: PD010
    net_nav_unstacked = avg_groups["net_nav"].unstack("group").reindex(path_dates)  # noqa: PD010
    reason_unstacked = avg_groups["reason"].unstack("group").reindex(path_dates).fillna("")  # noqa: PD010

    top_g = int(groups)
    bot_g = 1
    high_net = net_unstacked[top_g] if top_g in net_unstacked.columns else pd.Series(np.nan, index=path_dates)
    low_net = net_unstacked[bot_g] if bot_g in net_unstacked.columns else pd.Series(np.nan, index=path_dates)
    high_gross = gross_unstacked[top_g] if top_g in gross_unstacked.columns else pd.Series(np.nan, index=path_dates)
    low_gross = gross_unstacked[bot_g] if bot_g in gross_unstacked.columns else pd.Series(np.nan, index=path_dates)
    sel_net_nav = (
        (net_nav_unstacked[top_g] if top_g in net_nav_unstacked.columns else pd.Series(np.nan, index=path_dates))
        if direction == "high"
        else (net_nav_unstacked[bot_g] if bot_g in net_nav_unstacked.columns else pd.Series(np.nan, index=path_dates))
    )
    high_active = high_net - bench_ret
    low_active = low_net - bench_ret
    sel_active = high_active if direction == "high" else low_active
    with np.errstate(over="ignore", invalid="ignore"):
        _raw_rel = np.where(
            np.isfinite(sel_net_nav.to_numpy(dtype=np.float64))
            & np.isfinite(bench_nav_arr)
            & (bench_nav_arr > 0.0),
            sel_net_nav.to_numpy(dtype=np.float64) / np.where(bench_nav_arr > 0.0, bench_nav_arr, np.nan),
            np.nan,
        )
    sel_rel_nav = pd.Series(
        np.where(np.isfinite(_raw_rel), _raw_rel, np.nan),
        index=path_dates,
        dtype=np.float64,
    )
    high_r = reason_unstacked[top_g] if top_g in reason_unstacked.columns else pd.Series("", index=path_dates)
    low_r = reason_unstacked[bot_g] if bot_g in reason_unstacked.columns else pd.Series("", index=path_dates)
    path_incomplete = high_r.isin(term_priority) | low_r.isin(term_priority)
    rel_reason = pd.Series(
        np.where(
            path_incomplete.to_numpy(dtype=bool),
            "PATH_INCOMPLETE",
            np.where(bench_gap_flags, "BENCHMARK_GAP", ""),
        ),
        index=path_dates,
        dtype="string",
    )
    rel_df = pd.DataFrame(
        {
            "benchmark_return": bench_ret,
            "benchmark_nav": bench_nav,
            "high_active": high_active,
            "low_active": low_active,
            "selected_active": sel_active,
            "selected_relative_nav": sel_rel_nav,
            "high_minus_low": high_gross - low_gross,
            "reason": rel_reason,
        },
        index=path_dates,
        columns=list(RELATIVE_COLUMNS),
    )

    return PortfolioResult(
        parameters=base.parameters,
        schedule=base.schedule,
        groups=avg_groups,
        rebalances=base.rebalances,
        relative=rel_df,
        issues=(
            (
                lambda _iss: _iss.loc[~_iss.index.duplicated(keep="first")].sort_index()
            )(pd.concat([r.issues for r in tranche_results if not r.issues.empty], axis=0))
            if any(not r.issues.empty for r in tranche_results)
            else base.issues
        ),
    )
