"""Chapter 3 research helpers: quality, multi-horizon decay, OLS neutralization, ablation, FDR, and capacity stress."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from quant_core.evaluation import block_bootstrap_mean, newey_west_tstat

from factor_evaluation._groups import STD_TOL, average_rank_times_two
from factor_evaluation._inference import _has_internal_gap, _newey_west_variance
from factor_evaluation._validate import (
    validate_aligned_axes,
    validate_eligible_frame,
    validate_float,
    validate_int,
    validate_method,
    validate_numeric_frame,
    validate_sign,
    validate_unique_axes,
    validate_wide_frame_axes,
)
from factor_evaluation.results import EvaluationResult
from factor_evaluation.statistics import evaluate


@dataclass(frozen=True, slots=True)
class HalfLifeResult:
    """Discrete half-life on a delayed single-period IC curve."""

    half_life: int | float | None
    direction: int
    initial_ic: float
    threshold: float
    reason: str | None


@dataclass(frozen=True, slots=True)
class AblationResult:
    """Paired comparison between a frozen baseline factor and a candidate factor."""

    raw_baseline: EvaluationResult
    common_baseline: EvaluationResult
    common_candidate: EvaluationResult
    n_common_dates: int
    signal_rank_corr_mean: float
    ic_series_corr: float
    paired_ic_diff_mean: float
    paired_ic_diff_nw_t: float
    paired_ic_diff_nw_p: float
    paired_ic_diff_ci_low: float
    paired_ic_diff_ci_high: float
    nw_reason: str | None


def _spearman_1d(a: np.ndarray, b: np.ndarray) -> float:
    """Exact Spearman correlation on 1D finite arrays using average ranks."""
    n = a.size
    if n < 2:
        return math.nan
    if float(np.std(a, ddof=0)) < STD_TOL or float(np.std(b, ddof=0)) < STD_TOL:
        return math.nan
    ra = average_rank_times_two(a).astype(np.float64) * 0.5
    rb = average_rank_times_two(b).astype(np.float64) * 0.5
    da = ra - np.mean(ra)
    db = rb - np.mean(rb)
    denom = math.sqrt(float(np.dot(da, da) * np.dot(db, db)))
    if denom <= 0.0:
        return math.nan
    corr = float(np.dot(da, db) / denom)
    return max(-1.0, min(1.0, corr))


def signal_quality(factor: pd.DataFrame, *, eligible: pd.DataFrame) -> pd.DataFrame:
    """Compute per-date signal coverage, uniqueness, and cross-sectional persistence."""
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
                autocorr[i] = _spearman_1d(prev_b, cur_b)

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


def discrete_half_life(
    delayed_ic_by_lag: dict[int, float],
    *,
    direction: Literal[1, -1] = 1,
    allow_interpolation: bool = False,
) -> HalfLifeResult:
    """Compute discrete half-life from a delayed single-period IC curve (Section 3.2).

    When ``allow_interpolation=False`` (default), lags must be consecutive integers
    starting at 1 (otherwise ``reason="SEQUENCE_GAP"``). When ``allow_interpolation=True``,
    sparse positive integer lags starting at 1 are permitted and the crossing lag is
    linearly interpolated between the bracketing lags with ``reason="INTERPOLATED"``
    whenever a gap spans the crossing.
    """
    direction = validate_sign(direction, "direction")
    if not delayed_ic_by_lag:
        return HalfLifeResult(None, direction, math.nan, math.nan, "SEQUENCE_GAP")

    for k in delayed_ic_by_lag:
        if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)):
            raise TypeError(f"Lag keys must be integers, got {type(k).__name__}.")
    lags = sorted(int(k) for k in delayed_ic_by_lag.keys())
    has_gap = lags != list(range(1, lags[-1] + 1))
    if lags[0] != 1 or (has_gap and not allow_interpolation):
        return HalfLifeResult(None, direction, math.nan, math.nan, "SEQUENCE_GAP")

    adj_vals: list[float] = []
    for lag in lags:
        val = float(delayed_ic_by_lag[lag])
        if not math.isfinite(val):
            return HalfLifeResult(None, direction, math.nan, math.nan, "SEQUENCE_GAP")
        adj_vals.append(direction * val)

    init_ic = adj_vals[0]
    if init_ic <= 0.0:
        return HalfLifeResult(None, direction, init_ic, math.nan, "NO_POSITIVE_START")

    threshold = 0.5 * init_ic
    prev_lag = lags[0]
    prev_adj = adj_vals[0]
    for lag, adj in zip(lags, adj_vals, strict=True):
        if adj <= threshold:
            if allow_interpolation and lag - prev_lag > 1 and prev_adj > adj:
                frac = (prev_adj - threshold) / (prev_adj - adj)
                interp_lag = float(prev_lag + frac * (lag - prev_lag))
                return HalfLifeResult(interp_lag, direction, init_ic, threshold, "INTERPOLATED")
            return HalfLifeResult(lag, direction, init_ic, threshold, None)
        prev_lag = lag
        prev_adj = adj

    return HalfLifeResult(None, direction, init_ic, threshold, "NOT_REACHED")


def evaluate_horizons(
    factor: pd.DataFrame,
    *,
    forward_returns_by_horizon: dict[int, pd.DataFrame],
    eligible: pd.DataFrame,
    entry_shift: int,
    method: Literal["rank", "pearson"],
    min_observations: int,
    min_dates: int,
    groups: int,
    nw_lags_by_horizon: dict[int, int] | None = None,
    include_common_sample: bool = True,
) -> pd.DataFrame:
    """Evaluate a factor across multiple horizons on full and common-sample intersections."""
    if not forward_returns_by_horizon:
        raise ValueError("Parameter 'forward_returns_by_horizon' must not be empty.")
    validate_wide_frame_axes(factor, "factor")
    validate_wide_frame_axes(eligible, "eligible")
    validate_aligned_axes(factor, eligible, "factor", "eligible")
    v_method = validate_method(method)

    horizons = sorted(forward_returns_by_horizon.keys())
    for h in horizons:
        validate_int(h, "horizon", min_value=1)
        validate_wide_frame_axes(forward_returns_by_horizon[h], f"forward_returns[{h}]")
        validate_aligned_axes(factor, forward_returns_by_horizon[h], "factor", f"forward_returns[{h}]")

    rows: list[dict[str, object]] = []

    def _run_one(h: int, target: pd.DataFrame, scope: str) -> None:
        nw = nw_lags_by_horizon[h] if nw_lags_by_horizon and h in nw_lags_by_horizon else h - 1
        res = evaluate(
            factor,
            forward_returns=target,
            eligible=eligible,
            entry_shift=entry_shift,
            horizon=h,
            method=v_method,
            min_observations=min_observations,
            min_dates=min_dates,
            groups=groups,
            nw_lags=nw,
        )
        valid_mono = res.daily["monotonicity"].dropna()
        rows.append(
            {
                "horizon": h,
                "sample_scope": scope,
                "n_dates": res.summary.n_dates,
                "n_ic": res.summary.n_ic,
                "n_spread": res.summary.n_spread,
                "ic_mean": res.summary.ic_mean,
                "ic_std": res.summary.ic_std,
                "ic_ir": res.summary.ic_ir,
                "ic_positive_ratio": res.summary.ic_positive_ratio,
                "nw_t": res.summary.nw_t,
                "nw_p": res.summary.nw_p,
                "spread_mean": res.summary.spread_mean,
                "monotonicity_mean": float(valid_mono.mean()) if len(valid_mono) > 0 else math.nan,
                "ic_reason": res.summary.ic_reason,
                "nw_reason": res.summary.nw_reason,
                "spread_reason": res.summary.spread_reason,
            }
        )

    for h in horizons:
        _run_one(h, forward_returns_by_horizon[h], "full")

    if include_common_sample and len(horizons) > 1:
        common_mask = pd.DataFrame(True, index=factor.index, columns=factor.columns)
        for h in horizons:
            common_mask &= forward_returns_by_horizon[h].notna()
        for h in horizons:
            _run_one(h, forward_returns_by_horizon[h].where(common_mask), "common")

    return pd.DataFrame(rows)


def neutralize_cross_section(
    factor: pd.DataFrame,
    *,
    eligible: pd.DataFrame,
    industry: pd.DataFrame,
    market_cap: pd.DataFrame,
    extra_exposures: dict[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Point-in-time daily cross-sectional OLS neutralization (Section 3.4).

    Regresses ``factor`` on intercept + industry dummies (dropping the first
    sorted category) + standardized ``log(market_cap)`` + standardized extra
    exposures. Returns ``(residuals_df, diagnostics_df)``. Never falls back to
    the raw factor when rank-deficient or degenerate.
    """
    dates, symbols = validate_wide_frame_axes(factor, "factor")
    validate_aligned_axes(factor, eligible, "factor", "eligible")
    validate_aligned_axes(factor, industry, "factor", "industry")
    validate_aligned_axes(factor, market_cap, "factor", "market_cap")

    f_arr = validate_numeric_frame(factor, "factor")
    e_arr = validate_eligible_frame(eligible, "eligible")
    cap_arr = validate_numeric_frame(market_cap, "market_cap")

    extra_names = sorted(extra_exposures.keys()) if extra_exposures else []
    extra_arrs: list[np.ndarray] = []
    for name in extra_names:
        assert extra_exposures is not None
        df_ex = extra_exposures[name]
        validate_aligned_axes(factor, df_ex, "factor", f"extra_exposures[{name!r}]")
        extra_arrs.append(validate_numeric_frame(df_ex, f"extra_exposures[{name!r}]"))

    n_dates, n_cols = f_arr.shape
    resid_arr = np.full((n_dates, n_cols), np.nan, dtype=np.float64)
    diag_rows: list[dict[str, object]] = []

    for i in range(n_dates):
        u_mask = e_arr[i]
        ind_row = industry.iloc[i]
        ind_valid = ind_row.notna().to_numpy(dtype=bool)
        cap_valid = (~np.isnan(cap_arr[i])) & (cap_arr[i] > 0.0)
        base_valid = u_mask & (~np.isnan(f_arr[i])) & ind_valid & cap_valid
        for ex_arr in extra_arrs:
            base_valid &= ~np.isnan(ex_arr[i])

        n_obs = int(base_valid.sum())
        n_elig = int(u_mask.sum())
        miss_rate = 1.0 - (n_obs / n_elig) if n_elig > 0 else math.nan

        if n_obs == 0:
            diag_rows.append(
                {
                    "date": dates[i],
                    "n_obs": 0,
                    "n_cols": 0,
                    "matrix_rank": 0,
                    "missing_rate": miss_rate,
                    "reason": "NO_OBSERVATIONS",
                }
            )
            continue

        cats = sorted({str(v) for v in ind_row.iloc[base_valid]})
        # Design matrix: intercept + (K-1) industry dummies + log_cap + extra_exposures
        cols_list: list[np.ndarray] = [np.ones(n_obs, dtype=np.float64)]
        ind_vals = np.array([str(v) for v in ind_row.iloc[base_valid]], dtype=object)
        for cat in cats[1:]:
            cols_list.append((ind_vals == cat).astype(np.float64))

        log_cap = np.log(cap_arr[i, base_valid])
        cap_std = float(np.std(log_cap, ddof=0))
        degenerate = cap_std < STD_TOL
        if not degenerate:
            cols_list.append((log_cap - float(np.mean(log_cap))) / cap_std)

        for ex_arr in extra_arrs:
            ex_vals = ex_arr[i, base_valid]
            ex_std = float(np.std(ex_vals, ddof=0))
            if ex_std < STD_TOL:
                degenerate = True
                break
            cols_list.append((ex_vals - float(np.mean(ex_vals))) / ex_std)

        n_design_cols = len(cols_list) + (1 if degenerate else 0)
        if degenerate:
            diag_rows.append(
                {
                    "date": dates[i],
                    "n_obs": n_obs,
                    "n_cols": n_design_cols,
                    "matrix_rank": 0,
                    "missing_rate": miss_rate,
                    "reason": "DEGENERATE_EXPOSURE",
                }
            )
            continue

        x_mat = np.column_stack(cols_list)
        if n_obs <= n_design_cols:
            diag_rows.append(
                {
                    "date": dates[i],
                    "n_obs": n_obs,
                    "n_cols": n_design_cols,
                    "matrix_rank": int(np.linalg.matrix_rank(x_mat)),
                    "missing_rate": miss_rate,
                    "reason": "INSUFFICIENT_OBSERVATIONS",
                }
            )
            continue

        rank = int(np.linalg.matrix_rank(x_mat))
        if rank < n_design_cols:
            diag_rows.append(
                {
                    "date": dates[i],
                    "n_obs": n_obs,
                    "n_cols": n_design_cols,
                    "matrix_rank": rank,
                    "missing_rate": miss_rate,
                    "reason": "RANK_DEFICIENT",
                }
            )
            continue

        y_vec = f_arr[i, base_valid]
        beta, _, _, _ = np.linalg.lstsq(x_mat, y_vec, rcond=None)
        resid_arr[i, base_valid] = y_vec - x_mat @ beta
        diag_rows.append(
            {
                "date": dates[i],
                "n_obs": n_obs,
                "n_cols": n_design_cols,
                "matrix_rank": rank,
                "missing_rate": miss_rate,
                "reason": pd.NA,
            }
        )

    resid_df = pd.DataFrame(resid_arr, index=dates, columns=symbols)
    diag_df = pd.DataFrame(diag_rows).set_index("date")
    diag_df["reason"] = diag_df["reason"].astype("string")
    return resid_df, diag_df


def ablation_compare(
    baseline: pd.DataFrame,
    candidate: pd.DataFrame,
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
    baseline_direction: Literal[1, -1] = 1,
    candidate_direction: Literal[1, -1] = 1,
    block_size: int = 5,
    n_bootstrap: int = 500,
    seed: int = 0,
    confidence: float = 0.95,
) -> AblationResult:
    """Paired ablation comparison on common visible universe (Section 3.4 & 3.5)."""
    baseline_direction = validate_sign(baseline_direction, "baseline_direction")
    candidate_direction = validate_sign(candidate_direction, "candidate_direction")
    v_block = validate_int(block_size, "block_size", min_value=1)
    v_boot = validate_int(n_bootstrap, "n_bootstrap", min_value=1)
    v_conf = validate_float(confidence, "confidence", min_value=0.0, max_exclusive=1.0)
    if v_conf <= 0.0:
        raise ValueError("Parameter 'confidence' must be in (0, 1).")

    validate_aligned_axes(baseline, candidate, "baseline", "candidate")
    validate_aligned_axes(baseline, forward_returns, "baseline", "forward_returns")
    validate_aligned_axes(baseline, eligible, "baseline", "eligible")

    raw_base = evaluate(
        baseline,
        forward_returns=forward_returns,
        eligible=eligible,
        entry_shift=entry_shift,
        horizon=horizon,
        method=method,
        min_observations=min_observations,
        min_dates=min_dates,
        groups=groups,
        nw_lags=nw_lags,
    )

    common_elig = eligible & baseline.notna() & candidate.notna()
    common_base = evaluate(
        baseline,
        forward_returns=forward_returns,
        eligible=common_elig,
        entry_shift=entry_shift,
        horizon=horizon,
        method=method,
        min_observations=min_observations,
        min_dates=min_dates,
        groups=groups,
        nw_lags=nw_lags,
    )
    common_cand = evaluate(
        candidate,
        forward_returns=forward_returns,
        eligible=common_elig,
        entry_shift=entry_shift,
        horizon=horizon,
        method=method,
        min_observations=min_observations,
        min_dates=min_dates,
        groups=groups,
        nw_lags=nw_lags,
    )

    # Daily cross-sectional rank correlation between baseline and candidate
    b_arr = validate_numeric_frame(baseline, "baseline")
    c_arr = validate_numeric_frame(candidate, "candidate")
    e_arr = validate_eligible_frame(common_elig, "common_eligible")
    sig_corrs: list[float] = []
    for i in range(b_arr.shape[0]):
        m = e_arr[i]
        if int(m.sum()) >= 2:
            sc = _spearman_1d(b_arr[i, m], c_arr[i, m])
            if math.isfinite(sc):
                sig_corrs.append(sc)
    sig_corr_mean = float(np.mean(sig_corrs)) if sig_corrs else math.nan

    ic_b = common_base.daily["ic"] * baseline_direction
    ic_c = common_cand.daily["ic"] * candidate_direction
    ic_pair = pd.concat([ic_b.rename("b"), ic_c.rename("c")], axis=1).dropna()
    ic_corr = (
        float(ic_pair["b"].corr(ic_pair["c"]))
        if len(ic_pair) >= 2
        and float(ic_pair["b"].std(ddof=0)) >= STD_TOL
        and float(ic_pair["c"].std(ddof=0)) >= STD_TOL
        else math.nan
    )

    diff_series = ic_c - ic_b
    diff_arr = diff_series.to_numpy(dtype=np.float64, copy=False)
    valid_mask = ~np.isnan(diff_arr)
    valid_diff = diff_arr[valid_mask]
    n_common = int(valid_diff.size)

    diff_mean = float(np.mean(valid_diff)) if n_common > 0 else math.nan
    nw_t = math.nan
    nw_p = math.nan
    ci_low = math.nan
    ci_high = math.nan
    nw_reason: str | None = None

    if n_common < min_dates:
        nw_reason = "TOO_FEW_DATES"
    elif float(np.std(valid_diff, ddof=1)) < STD_TOL:
        nw_reason = "ZERO_DIFF_STD"
    elif _has_internal_gap(valid_mask):
        nw_reason = "IC_GAP"
    elif n_common <= nw_lags + 1:
        nw_reason = "LAGS_TOO_LONG"
    else:
        var_hat = _newey_west_variance(valid_diff, nw_lags)
        if not math.isfinite(var_hat) or var_hat <= 0.0:
            nw_reason = "INVALID_VARIANCE"
        else:
            t_val, p_val = newey_west_tstat(
                pd.Series(valid_diff, dtype="float64"), maxlags=nw_lags
            )
            nw_t = float(t_val)
            nw_p = float(p_val)

    if nw_reason is None and v_block < n_common:
        rng = np.random.default_rng(seed)
        boot_means = block_bootstrap_mean(
            pd.Series(valid_diff, dtype="float64"),
            block_size=v_block,
            n_bootstrap=v_boot,
            rng=rng,
        )
        alpha = 1.0 - v_conf
        ci_low = float(np.quantile(boot_means, alpha / 2.0))
        ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))

    return AblationResult(
        raw_baseline=raw_base,
        common_baseline=common_base,
        common_candidate=common_cand,
        n_common_dates=n_common,
        signal_rank_corr_mean=sig_corr_mean,
        ic_series_corr=ic_corr,
        paired_ic_diff_mean=diff_mean,
        paired_ic_diff_nw_t=nw_t,
        paired_ic_diff_nw_p=nw_p,
        paired_ic_diff_ci_low=ci_low,
        paired_ic_diff_ci_high=ci_high,
        nw_reason=nw_reason,
    )


def adjust_pvalues(
    p_values: dict[str, float | None],
    *,
    method: Literal["BH", "BY"] = "BY",
) -> pd.DataFrame:
    """Adjust a full hypothesis family with BH or BY (Section 3.5)."""
    if method not in ("BH", "BY"):
        raise ValueError(f"Parameter 'method' must be 'BH' or 'BY', got {method!r}.")
    if not p_values:
        return pd.DataFrame(
            columns=["hypothesis_id", "raw_p", "adjusted_p", "method", "n_tests", "is_placeholder"]
        )

    ids = list(p_values.keys())
    m = len(ids)
    raw_list: list[float] = []
    placeholders: list[bool] = []
    for k in ids:
        v = p_values[k]
        if v is None or (isinstance(v, (float, np.floating)) and math.isnan(float(v))):
            raw_list.append(1.0)
            placeholders.append(True)
        else:
            if isinstance(v, (bool, np.bool_)) or not isinstance(
                v, (int, float, np.integer, np.floating)
            ):
                raise TypeError(f"p-value for {k!r} must be a real number or None, got {type(v).__name__}.")
            fv = float(v)
            if not (0.0 <= fv <= 1.0):
                raise ValueError(f"p-value for {k!r} must be in [0, 1], got {fv}.")
            raw_list.append(fv)
            placeholders.append(False)

    raw_arr = np.asarray(raw_list, dtype=np.float64)
    order = np.argsort(raw_arr, kind="mergesort")
    sorted_p = raw_arr[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    scale = float(np.sum(1.0 / ranks)) if method == "BY" else 1.0
    adj_sorted = np.minimum.accumulate((m * scale * sorted_p / ranks)[::-1])[::-1]
    adj_sorted = np.clip(adj_sorted, 0.0, 1.0)

    adj_arr = np.empty(m, dtype=np.float64)
    adj_arr[order] = adj_sorted

    return pd.DataFrame(
        {
            "hypothesis_id": ids,
            "raw_p": [
                math.nan if ph else r for r, ph in zip(raw_list, placeholders, strict=True)
            ],
            "adjusted_p": adj_arr,
            "method": method,
            "n_tests": m,
            "is_placeholder": placeholders,
        }
    )


def capacity_stress(
    rebalances: pd.DataFrame,
    *,
    adv: pd.DataFrame,
    capital: float,
    participation_limit: float,
) -> dict[str, float]:
    """Estimate ADV participation stress and single-trade capital capacity (Section 3.6)."""
    v_cap = validate_float(capital, "capital", min_value=0.0)
    v_lim = validate_float(participation_limit, "participation_limit", min_value=0.0)
    validate_unique_axes(adv, "adv")
    if v_cap <= 0.0 or v_lim <= 0.0:
        raise ValueError("Parameters 'capital' and 'participation_limit' must be > 0.")

    if rebalances.empty:
        return {
            "n_trades": 0.0,
            "adv_coverage": math.nan,
            "median_participation": math.nan,
            "p95_participation": math.nan,
            "max_participation": math.nan,
            "implied_capital_cap": math.nan,
        }

    nonzero = rebalances[rebalances["trade_value"].abs() > 0.0]
    n_trades = int(len(nonzero))
    if n_trades == 0:
        return {
            "n_trades": 0.0,
            "adv_coverage": math.nan,
            "median_participation": math.nan,
            "p95_participation": math.nan,
            "max_participation": math.nan,
            "implied_capital_cap": math.nan,
        }

    # Align ADV lookup by (date, symbol) via indexers without modifying inputs
    dates_idx = nonzero.index.get_level_values("date")
    syms_idx = nonzero.index.get_level_values("symbol")
    r_pos = adv.index.get_indexer(dates_idx)
    c_pos = adv.columns.get_indexer(syms_idx)
    adv_mat = adv.to_numpy(dtype=np.float64, copy=False)
    in_bounds = (r_pos >= 0) & (c_pos >= 0)
    adv_vals = np.full(len(nonzero), np.nan, dtype=np.float64)
    adv_vals[in_bounds] = adv_mat[r_pos[in_bounds], c_pos[in_bounds]]
    trade_abs = nonzero["trade_value"].abs().to_numpy(dtype=np.float64, copy=False)

    valid_adv = (~np.isnan(adv_vals)) & (adv_vals > 0.0)
    cov = float(valid_adv.mean())
    if not np.any(valid_adv):
        return {
            "n_trades": float(n_trades),
            "adv_coverage": cov,
            "median_participation": math.nan,
            "p95_participation": math.nan,
            "max_participation": math.nan,
            "implied_capital_cap": math.nan,
        }

    part = (v_cap * trade_abs[valid_adv]) / adv_vals[valid_adv]
    caps = (v_lim * adv_vals[valid_adv]) / trade_abs[valid_adv]
    return {
        "n_trades": float(n_trades),
        "adv_coverage": cov,
        "median_participation": float(np.median(part)),
        "p95_participation": float(np.quantile(part, 0.95)),
        "max_participation": float(np.max(part)),
        "implied_capital_cap": float(np.min(caps)),
    }
