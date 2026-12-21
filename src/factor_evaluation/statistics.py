"""Cross-sectional factor evaluation: sample counts, IC, group returns, and monotonicity."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from factor_evaluation._groups import (
    STD_TOL,
    assign_cross_section_groups_batch,
    average_rank_times_two_2d,
)
from factor_evaluation._inference import summarize_evaluation
from factor_evaluation._validate import (
    validate_aligned_axes,
    validate_eligible_frame,
    validate_int,
    validate_method,
    validate_numeric_frame,
    validate_sign,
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

_GROUP_REASON_CODES: tuple[str, ...] = (
    "NO_ELIGIBLE",
    "NO_FACTOR",
    "TOO_FEW_MEMBERS",
    "CONSTANT_INPUT",
    "EMPTY_GROUP",
    "TOO_FEW_PAIRS",
    "MISSING_LABEL",
)
_NO_REASON_CODE: int = 99


def _vectorized_masked_corr(
    x: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    method: Literal["rank", "pearson"],
) -> np.ndarray:
    """Vectorized cross-sectional Pearson or Spearman correlation on masked 2D panels."""
    if method == "rank":
        rx, _, _ = average_rank_times_two_2d(x, mask)
        ry, _, _ = average_rank_times_two_2d(y, mask)
        xv = rx.astype(np.float64)
        yv = ry.astype(np.float64)
    else:
        xv = x
        yv = y

    n_p = mask.sum(axis=1, dtype=np.int64).astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mx = np.where(mask, xv, 0.0).sum(axis=1) / n_p
        my = np.where(mask, yv, 0.0).sum(axis=1) / n_p
        dx = np.where(mask, xv - mx[:, None], 0.0)
        dy = np.where(mask, yv - my[:, None], 0.0)
        num = (dx * dy).sum(axis=1)
        denom = np.sqrt((dx * dx).sum(axis=1)) * np.sqrt((dy * dy).sum(axis=1))
        corr = np.where(denom > 0.0, num / denom, np.nan)
    return np.clip(corr, -1.0, 1.0)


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
    dates, _symbols = validate_wide_frame_axes(factor, "factor")
    validate_wide_frame_axes(forward_returns, "forward_returns")
    validate_wide_frame_axes(eligible, "eligible")
    validate_aligned_axes(factor, forward_returns, "factor", "forward_returns")
    validate_aligned_axes(factor, eligible, "factor", "eligible")

    # 3. Validate data and materialize private numpy arrays
    factor_arr = validate_numeric_frame(factor, "factor")
    fwd_arr = validate_numeric_frame(forward_returns, "forward_returns", min_value=-1.0)
    elig_arr = validate_eligible_frame(eligible, "eligible")

    n_dates, n_cols = factor_arr.shape

    # 4. Vectorized masks & counts
    fwd_valid = ~np.isnan(fwd_arr)
    x_mask = elig_arr & ~np.isnan(factor_arr)
    p_mask = x_mask & fwd_valid

    n_eligible_arr = elig_arr.sum(axis=1, dtype=np.int64)
    n_factor_arr = x_mask.sum(axis=1, dtype=np.int64)
    n_pairs_arr = p_mask.sum(axis=1, dtype=np.int64)

    has_u = n_eligible_arr > 0
    has_x = n_factor_arr > 0

    factor_cov_arr = np.full(n_dates, np.nan, dtype=np.float64)
    label_cov_arr = np.full(n_dates, np.nan, dtype=np.float64)
    factor_cov_arr[has_u] = n_factor_arr[has_u] / n_eligible_arr[has_u]
    label_cov_arr[has_x] = n_pairs_arr[has_x] / n_factor_arr[has_x]

    # 5. Single 2D sort + rank over x_mask for n_unique, quantiles, mean/std, and grouping
    r2_all, sorted_x, _ = average_rank_times_two_2d(factor_arr, x_mask)

    n_unique_arr = np.zeros(n_dates, dtype=np.int64)
    factor_mean_arr = np.full(n_dates, np.nan, dtype=np.float64)
    factor_std_arr = np.full(n_dates, np.nan, dtype=np.float64)
    p01_arr = np.full(n_dates, np.nan, dtype=np.float64)
    p50_arr = np.full(n_dates, np.nan, dtype=np.float64)
    p99_arr = np.full(n_dates, np.nan, dtype=np.float64)

    if np.any(has_x) and n_cols > 0:
        x_rows = np.flatnonzero(has_x)
        nx_valid = n_factor_arr[x_rows]
        sx_valid = sorted_x[x_rows]

        # n_unique from sorted values
        if n_cols == 1:
            n_unique_arr[x_rows] = 1
        else:
            col_idx = np.arange(1, n_cols, dtype=np.int64)[None, :]
            diffs = (sx_valid[:, 1:] != sx_valid[:, :-1]) & (col_idx < nx_valid[:, None])
            n_unique_arr[x_rows] = 1 + diffs.sum(axis=1, dtype=np.int64)

        # Exact method="linear" quantiles from sorted values
        row_arange = np.arange(x_rows.size, dtype=np.int64)
        nm1 = (nx_valid - 1).astype(np.float64)
        q_out = []
        for q in (0.01, 0.50, 0.99):
            pos = q * nm1
            lo = np.floor(pos).astype(np.int64)
            hi = np.ceil(pos).astype(np.int64)
            frac = pos - lo
            v_lo = sx_valid[row_arange, lo]
            v_hi = sx_valid[row_arange, hi]
            q_out.append(v_lo + frac * (v_hi - v_lo))
        q01_v, q50_v, q99_v = q_out

        # Mean and population std (ddof=0) over x_mask
        xm_sub = x_mask[x_rows]
        f_sub = factor_arr[x_rows]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            f_mean_v = np.where(xm_sub, f_sub, 0.0).sum(axis=1) / nx_valid
            diff_v = np.where(xm_sub, f_sub - f_mean_v[:, None], 0.0)
            f_std_v = np.sqrt((diff_v * diff_v).sum(axis=1) / nx_valid)

        bad_dist = ~(
            np.isfinite(f_mean_v)
            & np.isfinite(f_std_v)
            & np.isfinite(q01_v)
            & np.isfinite(q50_v)
            & np.isfinite(q99_v)
        )
        if np.any(bad_dist):
            bad_pos = int(x_rows[int(np.flatnonzero(bad_dist)[0])])
            raise FloatingPointError(
                f"Non-finite factor distribution statistic on {dates[bad_pos].date().isoformat()}."
            )

        factor_mean_arr[x_rows] = f_mean_v
        factor_std_arr[x_rows] = f_std_v
        p01_arr[x_rows] = q01_v
        p50_arr[x_rows] = q50_v
        p99_arr[x_rows] = q99_v

    # 6. Vectorized daily IC eligibility, constant-input check, and IC computation
    ic_arr = np.full(n_dates, np.nan, dtype=np.float64)
    ic_reasons: list[object] = [pd.NA] * n_dates
    ic_valid_row = np.zeros(n_dates, dtype=bool)

    ic_cand = n_pairs_arr >= v_min_obs
    for i in np.flatnonzero(~ic_cand):
        idx = int(i)
        if n_eligible_arr[idx] == 0:
            ic_reasons[idx] = "NO_ELIGIBLE"
        elif n_factor_arr[idx] == 0:
            ic_reasons[idx] = "NO_FACTOR"
        else:
            ic_reasons[idx] = "TOO_FEW_PAIRS"

    if np.any(ic_cand):
        cand_idx = np.flatnonzero(ic_cand)
        pm_sub = p_mask[cand_idx]
        fp_sub = factor_arr[cand_idx]
        rp_sub = fwd_arr[cand_idx]
        np_sub = n_pairs_arr[cand_idx].astype(np.float64)

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            mf = np.where(pm_sub, fp_sub, 0.0).sum(axis=1) / np_sub
            mr = np.where(pm_sub, rp_sub, 0.0).sum(axis=1) / np_sub
            df_p = np.where(pm_sub, fp_sub - mf[:, None], 0.0)
            dr_p = np.where(pm_sub, rp_sub - mr[:, None], 0.0)
            std_f = np.sqrt((df_p * df_p).sum(axis=1) / np_sub)
            std_r = np.sqrt((dr_p * dr_p).sum(axis=1) / np_sub)

        bad_pstd = ~(np.isfinite(std_f) & np.isfinite(std_r))
        if np.any(bad_pstd):
            bad_pos = int(cand_idx[int(np.flatnonzero(bad_pstd)[0])])
            raise FloatingPointError(
                f"Non-finite paired std during IC check on {dates[bad_pos].date().isoformat()}."
            )

        with np.errstate(invalid="ignore"):
            f_min = np.where(pm_sub, fp_sub, np.inf).min(axis=1)
            f_max = np.where(pm_sub, fp_sub, -np.inf).max(axis=1)
            r_min = np.where(pm_sub, rp_sub, np.inf).min(axis=1)
            r_max = np.where(pm_sub, rp_sub, -np.inf).max(axis=1)
        f_tol = STD_TOL * np.maximum(1.0, np.abs(mf))
        r_tol = STD_TOL * np.maximum(1.0, np.abs(mr))
        const_p = (std_f <= f_tol) | (std_r <= r_tol) | (f_min == f_max) | (r_min == r_max)
        for loc in np.flatnonzero(const_p):
            ic_reasons[int(cand_idx[int(loc)])] = "CONSTANT_INPUT"

        ok_local = np.flatnonzero(~const_p)
        if ok_local.size > 0:
            valid_indices = cand_idx[ok_local]
            ic_valid_row[valid_indices] = True
            computed = _vectorized_masked_corr(
                fp_sub[ok_local],
                rp_sub[ok_local],
                pm_sub[ok_local],
                v_method,
            )
            bad_ic = ~np.isfinite(computed)
            if np.any(bad_ic):
                bad_pos = int(valid_indices[int(np.flatnonzero(bad_ic)[0])])
                raise FloatingPointError(
                    f"Non-finite IC computed on {dates[bad_pos].date().isoformat()}."
                )
            ic_arr[valid_indices] = computed

    # 7. Vectorized cross-sectional grouping (strictly independent of forward_returns)
    labels_2d, grp_fail_reasons = assign_cross_section_groups_batch(
        factor_arr,
        elig_arr,
        v_groups,
        dates=dates,
        r2_precomputed=r2_all,
        pop_std_precomputed=factor_std_arr,
    )

    # Per-(date, group) stats in shape (n_dates, v_groups)
    bg_n_mem_2d = np.zeros((n_dates, v_groups), dtype=np.int64)
    bg_n_ret_2d = np.zeros((n_dates, v_groups), dtype=np.int64)
    bg_mean_2d = np.full((n_dates, v_groups), np.nan, dtype=np.float64)
    bg_rc_2d = np.full((n_dates, v_groups), _NO_REASON_CODE, dtype=np.int64)

    grp_ok_mask = np.array([r is None for r in grp_fail_reasons], dtype=bool)
    for i in np.flatnonzero(~grp_ok_mask):
        idx = int(i)
        r_str = grp_fail_reasons[idx]
        assert r_str is not None
        bg_rc_2d[idx, :] = _GROUP_REASON_ORDER[r_str]

    if np.any(grp_ok_mask):
        ok_g_idx = np.flatnonzero(grp_ok_mask)
        lbl_ok = labels_2d[ok_g_idx]
        fwd_ok = fwd_arr[ok_g_idx]
        fval_ok = fwd_valid[ok_g_idx]
        too_few_p_ok = n_pairs_arr[ok_g_idx] < v_min_obs

        for g_idx in range(v_groups):
            g_num = g_idx + 1
            m_mask = lbl_ok == g_num
            n_mem = m_mask.sum(axis=1, dtype=np.int64)
            ret_mask = m_mask & fval_ok
            n_ret = ret_mask.sum(axis=1, dtype=np.int64)

            bg_n_mem_2d[ok_g_idx, g_idx] = n_mem
            bg_n_ret_2d[ok_g_idx, g_idx] = n_ret

            empty_g = n_mem == 0
            too_few_g = (~empty_g) & too_few_p_ok
            miss_lbl_g = (~empty_g) & (~too_few_p_ok) & (n_ret < n_mem)
            valid_g = (~empty_g) & (~too_few_p_ok) & (n_ret == n_mem)

            rc_col = np.full(ok_g_idx.size, _NO_REASON_CODE, dtype=np.int64)
            rc_col[empty_g] = _GROUP_REASON_ORDER["EMPTY_GROUP"]
            rc_col[too_few_g] = _GROUP_REASON_ORDER["TOO_FEW_PAIRS"]
            rc_col[miss_lbl_g] = _GROUP_REASON_ORDER["MISSING_LABEL"]
            bg_rc_2d[ok_g_idx, g_idx] = rc_col

            if np.any(valid_g):
                vg_local = np.flatnonzero(valid_g)
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    g_means = (
                        np.where(m_mask[vg_local], fwd_ok[vg_local], 0.0).sum(axis=1)
                        / n_mem[vg_local]
                    )
                bad_gm = ~np.isfinite(g_means)
                if np.any(bad_gm):
                    bad_pos = int(ok_g_idx[int(vg_local[int(np.flatnonzero(bad_gm)[0])])])
                    raise FloatingPointError(
                        f"Non-finite mean return for group {g_num} on {dates[bad_pos].date().isoformat()}."
                    )
                bg_mean_2d[ok_g_idx[vg_local], g_idx] = g_means

    # 8. Vectorized daily spread (end groups 1 and G only)
    spread_arr = np.full(n_dates, np.nan, dtype=np.float64)
    spread_reasons: list[object] = [pd.NA] * n_dates
    low_rc = bg_rc_2d[:, 0]
    high_rc = bg_rc_2d[:, v_groups - 1]
    sp_ok = (low_rc == _NO_REASON_CODE) & (high_rc == _NO_REASON_CODE)

    if np.any(sp_ok):
        sp_idx = np.flatnonzero(sp_ok)
        sp_vals = bg_mean_2d[sp_idx, v_groups - 1] - bg_mean_2d[sp_idx, 0]
        bad_sp = ~np.isfinite(sp_vals)
        if np.any(bad_sp):
            bad_pos = int(sp_idx[int(np.flatnonzero(bad_sp)[0])])
            raise FloatingPointError(
                f"Non-finite spread on {dates[bad_pos].date().isoformat()}."
            )
        spread_arr[sp_idx] = sp_vals

    for i in np.flatnonzero(~sp_ok):
        idx = int(i)
        rc = min(int(low_rc[idx]), int(high_rc[idx]))
        if rc != _NO_REASON_CODE:
            spread_reasons[idx] = _GROUP_REASON_CODES[rc]

    # 9. Vectorized daily monotonicity (all groups 1..G)
    mono_arr = np.full(n_dates, np.nan, dtype=np.float64)
    mono_reasons: list[object] = [pd.NA] * n_dates
    min_rc_all = bg_rc_2d.min(axis=1)
    mono_ok = min_rc_all == _NO_REASON_CODE

    for i in np.flatnonzero(~mono_ok):
        idx = int(i)
        mono_reasons[idx] = _GROUP_REASON_CODES[int(min_rc_all[idx])]

    if np.any(mono_ok):
        m_idx = np.flatnonzero(mono_ok)
        gm_sub = bg_mean_2d[m_idx]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            gm_mean = gm_sub.mean(axis=1, keepdims=True)
            gm_std = np.sqrt(((gm_sub - gm_mean) ** 2).mean(axis=1))

        bad_mstd = ~np.isfinite(gm_std)
        if np.any(bad_mstd):
            bad_pos = int(m_idx[int(np.flatnonzero(bad_mstd)[0])])
            raise FloatingPointError(
                f"Non-finite group return standard deviation on {dates[bad_pos].date().isoformat()}."
            )

        const_gm = gm_std < STD_TOL
        for loc in np.flatnonzero(const_gm):
            mono_reasons[int(m_idx[int(loc)])] = "CONSTANT_GROUP_RETURNS"

        m_valid_local = np.flatnonzero(~const_gm)
        if m_valid_local.size > 0:
            gm_v = gm_sub[m_valid_local]
            valid_ones = np.ones(gm_v.shape, dtype=bool)
            r2_g, _, _ = average_rank_times_two_2d(gm_v, valid_ones)
            ranks_g = r2_g.astype(np.float64) * 0.5
            g_seq = np.arange(1, v_groups + 1, dtype=np.float64)
            dx = g_seq - g_seq.mean()
            dx_ss = float(np.dot(dx, dx))
            dy = ranks_g - ranks_g.mean(axis=1, keepdims=True)
            dy_ss = (dy * dy).sum(axis=1)
            denom = np.sqrt(dx_ss * dy_ss)
            zero_d = denom <= 0.0
            for loc in np.flatnonzero(zero_d):
                mono_reasons[int(m_idx[int(m_valid_local[int(loc)])])] = "CONSTANT_GROUP_RETURNS"
            nz_local = np.flatnonzero(~zero_d)
            if nz_local.size > 0:
                corr_m = (dy[nz_local] @ dx) / denom[nz_local]
                bad_mc = ~np.isfinite(corr_m)
                if np.any(bad_mc):
                    bad_pos = int(
                        m_idx[int(m_valid_local[int(nz_local[int(np.flatnonzero(bad_mc)[0])])])]
                    )
                    raise FloatingPointError(
                        f"Non-finite monotonicity on {dates[bad_pos].date().isoformat()}."
                    )
                mono_arr[m_idx[m_valid_local[nz_local]]] = np.clip(corr_m, -1.0, 1.0)

    # Flatten by_group arrays
    bg_rc_flat = bg_rc_2d.ravel()
    bg_reasons: list[object] = [
        pd.NA if rc == _NO_REASON_CODE else _GROUP_REASON_CODES[int(rc)] for rc in bg_rc_flat
    ]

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
            "n_members": bg_n_mem_2d.ravel(),
            "n_returns": bg_n_ret_2d.ravel(),
            "mean_return": bg_mean_2d.ravel(),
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


@dataclass(frozen=True, slots=True)
class LongShortAttributionResult:
    """Decomposition of long-short factor spread into long-leg and short-leg excess vs midpoint."""

    long_mean: float
    short_mean: float
    midpoint_mean: float
    spread_mean: float
    long_excess: float
    short_excess: float
    long_share: float
    short_share: float
    n_dates: int
    direction: Literal[1, -1]


def long_short_attribution(
    eval_result: EvaluationResult,
    *,
    direction: Literal[1, -1] = 1,
) -> LongShortAttributionResult:
    """Decompose an ``EvaluationResult``'s end-group spread into long-leg vs short-leg contributions.

    For ``direction=1``, the long leg is group ``G`` and the short leg is group ``1``.
    For ``direction=-1``, the long leg is group ``1`` and the short leg is group ``G``.
    Excess is measured against the equal-weight cross-sectional group mean (midpoint of
    all valid groups on each date where all groups are present, or average of end groups
    if interior groups are missing).
    """
    v_dir = validate_sign(direction, "direction")
    groups = eval_result.parameters.groups
    bg_reset = eval_result.by_group["mean_return"].reset_index()
    bg = bg_reset.pivot_table(
        index="date", columns="group", values="mean_return", aggfunc="first", dropna=False
    )
    long_g = groups if v_dir == 1 else 1
    short_g = 1 if v_dir == 1 else groups
    if long_g not in bg.columns or short_g not in bg.columns:
        return LongShortAttributionResult(
            long_mean=math.nan,
            short_mean=math.nan,
            midpoint_mean=math.nan,
            spread_mean=math.nan,
            long_excess=math.nan,
            short_excess=math.nan,
            long_share=math.nan,
            short_share=math.nan,
            n_dates=0,
            direction=v_dir,
        )
    valid = bg[long_g].notna() & bg[short_g].notna()
    sub = bg.loc[valid]
    n_dates = int(len(sub))
    if n_dates == 0:
        return LongShortAttributionResult(
            long_mean=math.nan,
            short_mean=math.nan,
            midpoint_mean=math.nan,
            spread_mean=math.nan,
            long_excess=math.nan,
            short_excess=math.nan,
            long_share=math.nan,
            short_share=math.nan,
            n_dates=0,
            direction=v_dir,
        )
    long_s = sub[long_g].to_numpy(dtype=np.float64)
    short_s = sub[short_g].to_numpy(dtype=np.float64)
    all_groups_ok = sub.notna().all(axis=1).to_numpy()
    mid_all = sub.mean(axis=1).to_numpy(dtype=np.float64)
    mid_ends = 0.5 * (long_s + short_s)
    mid_s = np.where(all_groups_ok, mid_all, mid_ends)

    long_mean = float(np.mean(long_s))
    short_mean = float(np.mean(short_s))
    mid_mean = float(np.mean(mid_s))
    spread_mean = long_mean - short_mean
    long_exc = long_mean - mid_mean
    short_exc = mid_mean - short_mean
    if abs(spread_mean) > STD_TOL:
        long_share = float(long_exc / spread_mean)
        short_share = float(short_exc / spread_mean)
    else:
        long_share = math.nan
        short_share = math.nan

    return LongShortAttributionResult(
        long_mean=long_mean,
        short_mean=short_mean,
        midpoint_mean=mid_mean,
        spread_mean=spread_mean,
        long_excess=long_exc,
        short_excess=short_exc,
        long_share=long_share,
        short_share=short_share,
        n_dates=n_dates,
        direction=v_dir,
    )

