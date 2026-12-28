"""Performance summarization over generated ``PortfolioResult`` paths."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from quant_core.evaluation import (
    annualized_return,
    annualized_volatility,
    drawdown_series,
)

from factor_evaluation._validate import validate_float, validate_int
from factor_evaluation.results import PORTFOLIO_SUMMARY_COLUMNS, PortfolioResult

STD_TOL: float = 1e-15


def summarize_portfolios(
    path: PortfolioResult,
    *,
    periods_per_year: int,
    risk_free_annual: float,
    min_periods: int,
) -> pd.DataFrame:
    """Summarize each group's portfolio path with explicit annualization and thresholds."""
    if not isinstance(path, PortfolioResult):
        raise TypeError(
            f"Parameter 'path' must be a PortfolioResult, got {type(path).__name__}."
        )
    v_ppy = validate_int(periods_per_year, "periods_per_year", min_value=1)
    v_rf = validate_float(risk_free_annual, "risk_free_annual")
    v_min_periods = validate_int(min_periods, "min_periods", min_value=2)

    n_groups = path.parameters.groups
    group_index = pd.Index(range(1, n_groups + 1), dtype="int64", name="group")

    n_periods_col = np.zeros(n_groups, dtype=np.int64)
    cash_periods_col = np.zeros(n_groups, dtype=np.int64)
    gross_tot_col = np.full(n_groups, np.nan, dtype=np.float64)
    tot_ret_col = np.full(n_groups, np.nan, dtype=np.float64)
    cagr_col = np.full(n_groups, np.nan, dtype=np.float64)
    vol_col = np.full(n_groups, np.nan, dtype=np.float64)
    mdd_col = np.full(n_groups, np.nan, dtype=np.float64)
    sharpe_col = np.full(n_groups, np.nan, dtype=np.float64)
    bench_tot_col = np.full(n_groups, np.nan, dtype=np.float64)
    act_diff_col = np.full(n_groups, np.nan, dtype=np.float64)
    rel_tot_col = np.full(n_groups, np.nan, dtype=np.float64)
    te_col = np.full(n_groups, np.nan, dtype=np.float64)
    ir_col = np.full(n_groups, np.nan, dtype=np.float64)
    traded_sum_col = np.full(n_groups, np.nan, dtype=np.float64)
    fee_sum_col = np.full(n_groups, np.nan, dtype=np.float64)
    cost_drag_col = np.full(n_groups, np.nan, dtype=np.float64)

    path_reason_col: list[object] = [pd.NA] * n_groups
    annual_reason_col: list[object] = [pd.NA] * n_groups
    sharpe_reason_col: list[object] = [pd.NA] * n_groups
    relative_reason_col: list[object] = [pd.NA] * n_groups
    ir_reason_col: list[object] = [pd.NA] * n_groups

    if path.parameters.first_execution is None or path.groups.empty:
        for i in range(n_groups):
            path_reason_col[i] = "NO_EXECUTION"
            annual_reason_col[i] = "NO_EXECUTION"
            sharpe_reason_col[i] = "NO_EXECUTION"
            relative_reason_col[i] = "NO_EXECUTION"
            ir_reason_col[i] = "NO_EXECUTION"
    else:
        rel_df = path.relative
        bench_r = rel_df["benchmark_return"].iloc[1:].to_numpy(dtype=np.float64, copy=False)
        bench_end_nav = float(rel_df["benchmark_nav"].iloc[-1])
        bench_has_gap = bool(
            np.isnan(bench_r).any() or not math.isfinite(bench_end_nav) or bench_end_nav <= 0.0
        )

        sqrt_p = math.sqrt(v_ppy)
        rf_per_period = v_rf / v_ppy

        for g_idx in range(n_groups):
            g_num = g_idx + 1
            gdf = path.groups.xs(g_num, level="group")
            reasons = gdf["reason"]

            missing_mask = reasons.eq("MISSING_HELD_RETURN").fillna(False).to_numpy(dtype=bool)
            insolv_mask = reasons.eq("INSOLVENT").fillna(False).to_numpy(dtype=bool)

            if np.any(missing_mask):
                fail_pos = int(np.flatnonzero(missing_mask)[0])
                n_obs = max(0, fail_pos - 1)
                n_periods_col[g_idx] = n_obs
                if n_obs > 0:
                    start_held = gdf["n_held"].iloc[:n_obs]
                    cash_periods_col[g_idx] = int((start_held == 0).sum())
                path_reason_col[g_idx] = "MISSING_HELD_RETURN"
                annual_reason_col[g_idx] = "MISSING_HELD_RETURN"
                sharpe_reason_col[g_idx] = "MISSING_HELD_RETURN"
                relative_reason_col[g_idx] = "MISSING_HELD_RETURN"
                ir_reason_col[g_idx] = "MISSING_HELD_RETURN"
                continue

            if np.any(insolv_mask):
                insolv_pos = int(np.flatnonzero(insolv_mask)[0])
                n_obs = insolv_pos
                n_periods_col[g_idx] = n_obs
                if n_obs > 0:
                    start_held = gdf["n_held"].iloc[:n_obs]
                    cash_periods_col[g_idx] = int((start_held == 0).sum())
                gross_end = float(gdf["gross_nav"].iloc[insolv_pos])
                net_end = float(gdf["net_nav"].iloc[insolv_pos])
                gross_tot_col[g_idx] = gross_end - 1.0
                tot_ret_col[g_idx] = net_end - 1.0
                mdd_col[g_idx] = -1.0
                traded_sum_col[g_idx] = float(gdf["traded_ratio"].iloc[:insolv_pos].sum())
                fee_sum_col[g_idx] = float(gdf["fee"].iloc[: insolv_pos + 1].sum())
                cost_drag_col[g_idx] = gross_end - net_end
                path_reason_col[g_idx] = "INSOLVENT"
                annual_reason_col[g_idx] = "INSOLVENT"
                sharpe_reason_col[g_idx] = "INSOLVENT"
                relative_reason_col[g_idx] = "INSOLVENT"
                ir_reason_col[g_idx] = "INSOLVENT"
                continue

            term_mask = reasons.eq("TERMINATED").fillna(False).to_numpy(dtype=bool)
            if np.any(term_mask):
                term_pos = int(np.flatnonzero(term_mask)[0])
                n_obs = max(0, term_pos)
                n_periods_col[g_idx] = n_obs
                if n_obs > 0:
                    start_held = gdf["n_held"].iloc[:n_obs]
                    cash_periods_col[g_idx] = int((start_held == 0).sum())
                path_reason_col[g_idx] = "TERMINATED"
                annual_reason_col[g_idx] = "TERMINATED"
                sharpe_reason_col[g_idx] = "TERMINATED"
                relative_reason_col[g_idx] = "TERMINATED"
                ir_reason_col[g_idx] = "TERMINATED"
                continue

            # Complete path: n holding periods across n + 1 rows (e_0 .. D)
            n_obs = len(gdf) - 1
            n_periods_col[g_idx] = max(0, n_obs)
            if n_obs <= 0:
                path_reason_col[g_idx] = "TOO_FEW_PERIODS"
                annual_reason_col[g_idx] = "TOO_FEW_PERIODS"
                sharpe_reason_col[g_idx] = "TOO_FEW_PERIODS"
                relative_reason_col[g_idx] = "TOO_FEW_PERIODS"
                ir_reason_col[g_idx] = "TOO_FEW_PERIODS"
                continue
            cash_periods_col[g_idx] = int((gdf["n_held"].iloc[:-1] == 0).sum())

            net_nav_arr = gdf["net_nav"].to_numpy(dtype=np.float64, copy=False)
            gross_end = float(gdf["gross_nav"].iloc[-1])
            net_end = float(net_nav_arr[-1])

            gross_tot_col[g_idx] = gross_end - 1.0
            tot_ret_col[g_idx] = net_end - 1.0

            # Prepend initial unit NAV (1.0) so e_0 entry cost participates in drawdown
            nav_with_init = pd.Series(
                np.concatenate(([1.0], net_nav_arr)),
                dtype="float64",
            )
            mdd_col[g_idx] = float(drawdown_series(nav_with_init).max_drawdown)

            traded_sum_col[g_idx] = float(gdf["traded_ratio"].sum())
            fee_sum_col[g_idx] = float(gdf["fee"].sum())
            cost_drag_col[g_idx] = gross_end - net_end

            # Holding-period return series u (length n_obs): fold e_0 entry fee into period 1
            u = np.empty(n_obs, dtype=np.float64)
            u[0] = net_nav_arr[1] - 1.0
            if n_obs > 1:
                u[1:] = gdf["net_return"].iloc[2:].to_numpy(dtype=np.float64, copy=False)
            u_series = pd.Series(u, dtype="float64")

            # Annualized metrics and Sharpe
            if n_obs < v_min_periods:
                annual_reason_col[g_idx] = "TOO_FEW_PERIODS"
                sharpe_reason_col[g_idx] = "TOO_FEW_PERIODS"
            else:
                cagr_col[g_idx] = float(
                    annualized_return(u_series, periods_per_year=v_ppy, method="geometric")
                )
                vol_col[g_idx] = float(
                    annualized_volatility(u_series, periods_per_year=v_ppy, ddof=1)
                )
                std_u = float(np.std(u, ddof=1))
                if std_u < STD_TOL:
                    sharpe_reason_col[g_idx] = "ZERO_VOLATILITY"
                else:
                    sharpe_col[g_idx] = float(np.mean(u - rf_per_period) / std_u * sqrt_p)

            # Benchmark-relative metrics
            if bench_has_gap:
                relative_reason_col[g_idx] = "BENCHMARK_GAP"
                ir_reason_col[g_idx] = "BENCHMARK_GAP"
            else:
                bench_tot_col[g_idx] = bench_end_nav - 1.0
                act_diff_col[g_idx] = net_end - bench_end_nav
                rel_tot_col[g_idx] = net_end / bench_end_nav - 1.0

                if n_obs < v_min_periods:
                    ir_reason_col[g_idx] = "TOO_FEW_PERIODS"
                else:
                    diff = u - bench_r
                    std_diff = float(np.std(diff, ddof=1))
                    te_col[g_idx] = std_diff * sqrt_p
                    if std_diff < STD_TOL:
                        ir_reason_col[g_idx] = "ZERO_TRACKING_ERROR"
                    else:
                        ir_col[g_idx] = float(np.mean(diff) / std_diff * sqrt_p)

    return pd.DataFrame(
        {
            "n_periods": n_periods_col,
            "cash_periods": cash_periods_col,
            "gross_total_return": gross_tot_col,
            "total_return": tot_ret_col,
            "cagr": cagr_col,
            "volatility": vol_col,
            "max_drawdown": mdd_col,
            "sharpe": sharpe_col,
            "benchmark_total_return": bench_tot_col,
            "active_total_difference": act_diff_col,
            "relative_total_return": rel_tot_col,
            "tracking_error": te_col,
            "information_ratio": ir_col,
            "traded_ratio_sum": traded_sum_col,
            "fee_sum": fee_sum_col,
            "cost_drag": cost_drag_col,
            "path_reason": pd.Series(path_reason_col, index=group_index, dtype="string"),
            "annual_reason": pd.Series(annual_reason_col, index=group_index, dtype="string"),
            "sharpe_reason": pd.Series(sharpe_reason_col, index=group_index, dtype="string"),
            "relative_reason": pd.Series(relative_reason_col, index=group_index, dtype="string"),
            "ir_reason": pd.Series(ir_reason_col, index=group_index, dtype="string"),
        },
        index=group_index,
        columns=list(PORTFOLIO_SUMMARY_COLUMNS),
    )


def summarize_portfolios_extended(
    path: PortfolioResult,
    *,
    periods_per_year: int = 252,
    risk_free_annual: float = 0.0,
    min_periods: int = 2,
    lo_max_lags: int = 5,
) -> pd.DataFrame:
    """Extend ``summarize_portfolios`` with anti-ghost active Sharpe, Calmar, turnover, breakeven cost, and Lo (2002) SE."""
    from factor_evaluation._math import norm_cdf

    base = summarize_portfolios(
        path,
        periods_per_year=periods_per_year,
        risk_free_annual=risk_free_annual,
        min_periods=min_periods,
    )
    v_ppy = validate_int(periods_per_year, "periods_per_year", min_value=1)
    v_rf = validate_float(risk_free_annual, "risk_free_annual")
    v_lags = validate_int(lo_max_lags, "lo_max_lags", min_value=0)
    rf_pp = v_rf / v_ppy
    sqrt_p = math.sqrt(v_ppy)

    n_groups = path.parameters.groups
    active_periods_col = np.zeros(n_groups, dtype=np.int64)
    active_ratio_col = np.full(n_groups, np.nan, dtype=np.float64)
    active_sharpe_col = np.full(n_groups, np.nan, dtype=np.float64)
    active_sharpe_reason: list[object] = [pd.NA] * n_groups
    ann_turnover_col = np.full(n_groups, np.nan, dtype=np.float64)
    calmar_col = np.full(n_groups, np.nan, dtype=np.float64)
    breakeven_bps_col = np.full(n_groups, np.nan, dtype=np.float64)
    lo_se_col = np.full(n_groups, np.nan, dtype=np.float64)
    lo_t_col = np.full(n_groups, np.nan, dtype=np.float64)
    lo_p_col = np.full(n_groups, np.nan, dtype=np.float64)

    if not path.groups.empty and path.parameters.first_execution is not None:
        for g_idx in range(n_groups):
            g_num = g_idx + 1
            gdf = path.groups.xs(g_num, level="group")
            n_obs = int(base.loc[g_num, "n_periods"])
            if n_obs <= 0:
                active_sharpe_reason[g_idx] = "NO_PERIODS"
                continue
            held_mask = (gdf["n_held"].iloc[:n_obs].fillna(0.0).to_numpy(dtype=np.float64)) > 0.0
            n_act = int(held_mask.sum())
            active_periods_col[g_idx] = n_act
            active_ratio_col[g_idx] = float(n_act / n_obs)

            path_reason_val = base.loc[g_num, "path_reason"]
            if pd.notna(path_reason_val):
                active_sharpe_reason[g_idx] = str(path_reason_val)
                continue

            if len(gdf) >= n_obs + 1 and gdf["net_nav"].iloc[: n_obs + 1].notna().all():
                u = np.empty(n_obs, dtype=np.float64)
                net_nav = gdf["net_nav"].to_numpy(dtype=np.float64, copy=False)
                u[0] = net_nav[1] - 1.0
                if n_obs > 1:
                    u[1:] = gdf["net_return"].iloc[2 : n_obs + 1].to_numpy(dtype=np.float64, copy=False)

                if n_act < max(2, min_periods):
                    active_sharpe_reason[g_idx] = "TOO_FEW_ACTIVE_PERIODS"
                else:
                    ua = u[held_mask]
                    sd_a = float(np.std(ua, ddof=1))
                    if sd_a < STD_TOL:
                        active_sharpe_reason[g_idx] = "ZERO_VOLATILITY"
                    else:
                        active_sharpe_col[g_idx] = float(np.mean(ua - rf_pp) / sd_a * sqrt_p)

                # Annualized two-way turnover & breakeven cost (bps per unit traded ratio)
                traded_sum = float(base.loc[g_num, "traded_ratio_sum"])
                gross_tot = float(base.loc[g_num, "gross_total_return"])
                if math.isfinite(traded_sum) and n_obs > 0:
                    ann_turnover_col[g_idx] = traded_sum * (float(v_ppy) / float(n_obs))
                    if traded_sum > STD_TOL and math.isfinite(gross_tot):
                        breakeven_bps_col[g_idx] = (gross_tot / traded_sum) * 10000.0

                cagr_v = float(base.loc[g_num, "cagr"])
                mdd_v = float(base.loc[g_num, "max_drawdown"])
                if math.isfinite(cagr_v) and math.isfinite(mdd_v) and mdd_v < -STD_TOL:
                    calmar_col[g_idx] = cagr_v / abs(mdd_v)

                # Lo (2002) autocorrelation-adjusted Sharpe SE / t-stat / p-value
                if n_obs >= max(5, min_periods) and np.all(np.isfinite(u)):
                    ex = u - rf_pp
                    sd_u = float(np.std(ex, ddof=1))
                    if sd_u >= STD_TOL:
                        sr_pp = float(np.mean(ex) / sd_u)
                        eff_q = min(v_lags, n_obs - 2)
                        centered = ex - float(np.mean(ex))
                        denom_ac = float(np.dot(centered, centered))
                        eta = 1.0
                        if denom_ac > 0.0:
                            for k in range(1, eff_q + 1):
                                rho_k = float(np.dot(centered[k:], centered[:-k]) / denom_ac)
                                eta += 2.0 * (1.0 - float(k) / float(eff_q + 1)) * rho_k
                        eta = max(eta, 1e-6)
                        # Approximate standard error of annualized Sharpe
                        se_pp = math.sqrt(((1.0 + 0.5 * sr_pp * sr_pp) * eta) / float(n_obs))
                        se_ann = se_pp * sqrt_p
                        sr_ann = sr_pp * sqrt_p
                        t_lo = sr_ann / se_ann if se_ann > STD_TOL else math.nan
                        lo_se_col[g_idx] = se_ann
                        lo_t_col[g_idx] = t_lo
                        lo_p_col[g_idx] = (
                            float(2.0 * (1.0 - norm_cdf(abs(t_lo))))
                            if math.isfinite(t_lo)
                            else math.nan
                        )

    ext = base.copy()
    ext["active_periods"] = active_periods_col
    ext["active_ratio"] = active_ratio_col
    ext["active_sharpe"] = active_sharpe_col
    ext["active_sharpe_reason"] = pd.Series(
        active_sharpe_reason, index=ext.index, dtype="string"
    )
    ext["annualized_turnover"] = ann_turnover_col
    ext["calmar"] = calmar_col
    ext["breakeven_cost_bps"] = breakeven_bps_col
    ext["lo_sharpe_se"] = lo_se_col
    ext["lo_sharpe_tstat"] = lo_t_col
    ext["lo_sharpe_pvalue"] = lo_p_col
    return ext

