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
) -> PortfolioResult:
    """Construct independent long-only equal-weight group portfolios and daily paths."""
    # 1. Validate scalar parameters
    v_entry_shift = validate_int(entry_shift, "entry_shift", min_value=0)
    v_groups = validate_int(groups, "groups", min_value=2)
    v_min_members = validate_int(min_members, "min_members", min_value=1)
    v_direction = validate_direction(direction)
    v_buy_bps = validate_float(buy_cost_bps, "buy_cost_bps", min_value=0.0, max_exclusive=10000.0)
    v_sell_bps = validate_float(
        sell_cost_bps, "sell_cost_bps", min_value=0.0, max_exclusive=10000.0
    )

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

    n_dates, n_cols = factor_arr.shape
    end_date = dates[-1]
    dates_ns = dates.to_numpy(dtype="datetime64[ns]", copy=False)
    symbol_names = np.array([str(s) for s in symbols], dtype=object)
    # Deterministic ascending symbol sort order for rebalances and issues indices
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

                target_w = np.zeros(n_cols, dtype=np.float64)
                if n_sel == 0:
                    g_reason[pos_row] = "NO_SELECTION"
                elif n_sel < v_min_members:
                    g_reason[pos_row] = "BELOW_MIN_MEMBERS"
                else:
                    target_w[members_g] = 1.0 / n_sel

                settled = solve_rebalance(a_pre, cash_prev, target_w, buy_rate, sell_rate)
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
            rel_sel_nav[step] = sel_net_nav / b_nav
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
