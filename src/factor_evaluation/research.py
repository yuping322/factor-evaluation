"""Chapter 3 research helpers: multi-horizon decay, OLS neutralization, ablation, and capacity stress."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from quant_core.evaluation import block_bootstrap_mean, newey_west_tstat

from factor_evaluation._groups import STD_TOL, is_constant_1d, spearman_1d
from factor_evaluation._inference import _has_internal_gap, _newey_west_variance
from factor_evaluation._validate import (
    validate_aligned_axes,
    validate_and_reindex_eligible,
    validate_and_sort_time_series,
    validate_eligible_frame,
    validate_float,
    validate_int,
    validate_method,
    validate_numeric_frame,
    validate_sign,
    validate_wide_frame_axes,
)
from factor_evaluation.hygiene import signal_quality  # noqa: F401 (re-export)
from factor_evaluation.overfit import adjust_pvalues  # noqa: F401 (re-export)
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
    ci_reason: str | None = None


@dataclass(frozen=True, slots=True)
class NeutralizationAuditResult:
    """Diagnostic comparing raw vs neutralized factor correlation with style exposures."""

    exposure_corrs_before: dict[str, float]
    exposure_corrs_after: dict[str, float]
    max_abs_corr_before: float
    max_abs_corr_after: float
    signal_retention_corr: float
    residual_valid_ratio: float
    n_dates: int
    passes: bool
    max_residual_corr: float


@dataclass(frozen=True, slots=True)
class PurgedSplitResult:
    """Chronological train/test indices with embargo gap eliminating horizon leakage."""

    train_dates: pd.DatetimeIndex
    test_dates: pd.DatetimeIndex
    embargo_dates: pd.DatetimeIndex
    split_date: pd.Timestamp
    horizon: int
    entry_shift: int
    embargo_bars: int


def _spearman_1d(a: np.ndarray, b: np.ndarray) -> float:
    """Backward-compatible alias delegating to ``_groups.spearman_1d``."""
    return spearman_1d(a, b)


def discrete_half_life(
    delayed_ic_by_lag: dict[int, float],
    *,
    direction: Literal[1, -1] = 1,
    allow_interpolation: bool = False,
    allow_delayed_onset: bool = False,
) -> HalfLifeResult:
    """Compute discrete half-life from a delayed single-period IC curve (Section 3.2).

    Fixes:
    - Returns ``reason="NON_FINITE_IC"`` (preserving ``initial_ic`` when lag=1 is finite)
      for non-finite IC entries instead of ``SEQUENCE_GAP``.
    - Supports ``allow_delayed_onset=True`` to measure decay from the peak positive lag
      when ``lag=1`` is noisy/negative for slow factors.
    """
    direction = validate_sign(direction, "direction")
    if not delayed_ic_by_lag:
        return HalfLifeResult(None, direction, math.nan, math.nan, "SEQUENCE_GAP")

    for k, v in delayed_ic_by_lag.items():
        if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)):
            raise TypeError(f"Lag keys must be integers, got {type(k).__name__}.")
        if isinstance(v, (bool, np.bool_)) or not isinstance(
            v, (int, float, np.integer, np.floating)
        ):
            raise TypeError(
                f"IC value for lag {k} must be a real number, got {type(v).__name__}."
            )
    lags = sorted(int(k) for k in delayed_ic_by_lag.keys())
    has_gap = lags != list(range(1, lags[-1] + 1))
    if lags[0] != 1 or (has_gap and not allow_interpolation):
        return HalfLifeResult(None, direction, math.nan, math.nan, "SEQUENCE_GAP")

    raw_first = float(delayed_ic_by_lag[lags[0]])
    init_ic_known = direction * raw_first if math.isfinite(raw_first) else math.nan

    adj_vals: list[float] = []
    for lag in lags:
        val = float(delayed_ic_by_lag[lag])
        if not math.isfinite(val):
            return HalfLifeResult(None, direction, init_ic_known, math.nan, "NON_FINITE_IC")
        adj_vals.append(direction * val)

    init_ic = adj_vals[0]
    if init_ic <= 0.0:
        if not allow_delayed_onset:
            return HalfLifeResult(None, direction, init_ic, math.nan, "NO_POSITIVE_START")
        peak_idx = int(np.argmax(adj_vals))
        peak_lag = lags[peak_idx]
        peak_val = adj_vals[peak_idx]
        if peak_val <= 0.0:
            return HalfLifeResult(None, direction, init_ic, math.nan, "NO_POSITIVE_START")
        threshold = 0.5 * peak_val
        prev_lag = peak_lag
        prev_adj = peak_val
        for lag, adj in zip(lags[peak_idx + 1 :], adj_vals[peak_idx + 1 :], strict=True):
            if adj <= threshold:
                if allow_interpolation and lag - prev_lag > 1 and prev_adj > adj:
                    frac = (prev_adj - threshold) / (prev_adj - adj)
                    interp_lag = float(prev_lag + frac * (lag - prev_lag))
                    return HalfLifeResult(interp_lag, direction, peak_val, threshold, "INTERPOLATED")
                return HalfLifeResult(lag, direction, peak_val, threshold, "DELAYED_ONSET")
            prev_lag = lag
            prev_adj = adj
        return HalfLifeResult(None, direction, peak_val, threshold, "NOT_REACHED")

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
        validate_aligned_axes(
            factor, forward_returns_by_horizon[h], "factor", f"forward_returns[{h}]"
        )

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

    Uses scale-invariant ``is_constant_1d`` so constant large market caps
    (e.g. ``1e10`` with ``log`` floating-point noise ``~3.5e-15``) are cleanly
    flagged as ``DEGENERATE_EXPOSURE`` instead of ``RANK_DEFICIENT``.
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
        cols_list: list[np.ndarray] = [np.ones(n_obs, dtype=np.float64)]
        ind_vals = np.array([str(v) for v in ind_row.iloc[base_valid]], dtype=object)
        for cat in cats[1:]:
            cols_list.append((ind_vals == cat).astype(np.float64))

        raw_cap = cap_arr[i, base_valid]
        log_cap = np.log(raw_cap)
        cap_std = float(np.std(log_cap, ddof=0))
        degenerate = is_constant_1d(raw_cap) or is_constant_1d(log_cap) or cap_std < STD_TOL
        if not degenerate:
            cols_list.append((log_cap - float(np.mean(log_cap))) / cap_std)

        for ex_arr in extra_arrs:
            ex_vals = ex_arr[i, base_valid]
            ex_std = float(np.std(ex_vals, ddof=0))
            if is_constant_1d(ex_vals) or ex_std < STD_TOL:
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
        y_sd = float(np.std(y_vec, ddof=0))
        beta, _, _, _ = np.linalg.lstsq(x_mat, y_vec, rcond=None)
        resid_vec = y_vec - x_mat @ beta
        resid_sd = float(np.std(resid_vec, ddof=0))
        if not math.isfinite(resid_sd) or resid_sd <= 1e-10 * max(1.0, y_sd):
            diag_rows.append(
                {
                    "date": dates[i],
                    "n_obs": n_obs,
                    "n_cols": n_design_cols,
                    "matrix_rank": rank,
                    "missing_rate": miss_rate,
                    "reason": "COLLINEAR_RESIDUAL",
                }
            )
            continue
        resid_arr[i, base_valid] = resid_vec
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


def neutralization_audit(
    raw_factor: pd.DataFrame,
    neutralized_factor: pd.DataFrame,
    exposures: dict[str, pd.DataFrame],
    *,
    eligible: pd.DataFrame | None = None,
    max_residual_corr: float = 0.05,
    min_cross_section: int = 10,
) -> NeutralizationAuditResult:
    """Audit whether a neutralized factor truly removed residual exposure correlation."""
    v_max = validate_float(max_residual_corr, "max_residual_corr", min_value=0.0, max_inclusive=1.0)
    v_min_cs = validate_int(min_cross_section, "min_cross_section", min_value=2)
    raw_factor = validate_and_sort_time_series(raw_factor, "raw_factor")
    neutralized_factor = validate_and_sort_time_series(neutralized_factor, "neutralized_factor")
    if not exposures:
        raise ValueError("Parameter 'exposures' must be a non-empty mapping.")
    exposures = {
        k: validate_and_sort_time_series(df, f"exposures[{k!r}]")
        for k, df in exposures.items()
    }

    common_dates = raw_factor.index.intersection(neutralized_factor.index)
    common_assets = raw_factor.columns.intersection(neutralized_factor.columns)
    for df in exposures.values():
        common_dates = common_dates.intersection(df.index)
        common_assets = common_assets.intersection(df.columns)
    if eligible is not None:
        common_dates = common_dates.intersection(eligible.index)
        common_assets = common_assets.intersection(eligible.columns)
    common_dates = common_dates.sort_values()

    if len(common_dates) == 0 or len(common_assets) == 0:
        return NeutralizationAuditResult({}, {}, math.nan, math.nan, math.nan, math.nan, 0, False, v_max)

    r_arr = raw_factor.reindex(index=common_dates, columns=common_assets).to_numpy(dtype=np.float64)
    n_arr = neutralized_factor.reindex(index=common_dates, columns=common_assets).to_numpy(
        dtype=np.float64
    )
    e_arr = (
        validate_and_reindex_eligible(eligible, common_dates, common_assets, "eligible")
        if eligible is not None
        else np.ones((len(common_dates), len(common_assets)), dtype=bool)
    )

    valid_raw_cnt = int((e_arr & np.isfinite(r_arr)).sum())
    valid_neu_cnt = int((e_arr & np.isfinite(n_arr)).sum())
    valid_ratio = float(valid_neu_cnt / valid_raw_cnt) if valid_raw_cnt > 0 else math.nan

    before: dict[str, float] = {}
    after: dict[str, float] = {}
    for name, exp_df in exposures.items():
        x_arr = exp_df.reindex(index=common_dates, columns=common_assets).to_numpy(dtype=np.float64)
        cb: list[float] = []
        ca: list[float] = []
        for t in range(len(common_dates)):
            m_b = e_arr[t] & np.isfinite(r_arr[t]) & np.isfinite(x_arr[t])
            if int(m_b.sum()) >= v_min_cs:
                c = spearman_1d(r_arr[t, m_b], x_arr[t, m_b])
                if math.isfinite(c):
                    cb.append(c)
            m_a = e_arr[t] & np.isfinite(n_arr[t]) & np.isfinite(x_arr[t])
            if int(m_a.sum()) >= v_min_cs:
                c = spearman_1d(n_arr[t, m_a], x_arr[t, m_a])
                if math.isfinite(c):
                    ca.append(c)
        before[name] = float(np.mean(cb)) if cb else math.nan
        after[name] = float(np.mean(ca)) if ca else math.nan

    ret_corrs: list[float] = []
    for t in range(len(common_dates)):
        m = e_arr[t] & np.isfinite(r_arr[t]) & np.isfinite(n_arr[t])
        if int(m.sum()) >= v_min_cs:
            c = spearman_1d(r_arr[t, m], n_arr[t, m])
            if math.isfinite(c):
                ret_corrs.append(c)
    ret_corr = float(np.mean(ret_corrs)) if ret_corrs else math.nan

    abs_b = [abs(v) for v in before.values() if math.isfinite(v)]
    abs_a = [abs(v) for v in after.values() if math.isfinite(v)]
    max_b = max(abs_b) if abs_b else math.nan
    max_a = max(abs_a) if abs_a else math.nan
    passes = bool(math.isfinite(max_a) and max_a <= v_max)
    return NeutralizationAuditResult(
        exposure_corrs_before=before,
        exposure_corrs_after=after,
        max_abs_corr_before=max_b,
        max_abs_corr_after=max_a,
        signal_retention_corr=ret_corr,
        residual_valid_ratio=valid_ratio,
        n_dates=len(common_dates),
        passes=passes,
        max_residual_corr=v_max,
    )


def purged_oos_split(
    dates: pd.DatetimeIndex,
    split_date: str | pd.Timestamp,
    *,
    horizon: int,
    entry_shift: int = 0,
    extra_embargo: int = 0,
) -> PurgedSplitResult:
    """Split a sorted trading calendar into purged train, embargo gap, and OOS test windows.

    Purges at least ``entry_shift + horizon + extra_embargo`` bars immediately prior
    to ``split_date`` so no training observation's forward-return label overlaps the
    OOS test window.
    """
    if not isinstance(dates, pd.DatetimeIndex) or len(dates) == 0:
        raise ValueError("dates must be a non-empty DatetimeIndex.")
    if not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError("dates must be unique and strictly increasing.")
    v_h = validate_int(horizon, "horizon", min_value=1)
    v_e = validate_int(entry_shift, "entry_shift", min_value=0)
    v_ex = validate_int(extra_embargo, "extra_embargo", min_value=0)
    split_ts = pd.Timestamp(split_date)
    embargo_bars = v_e + v_h + v_ex

    test_pos = int(dates.searchsorted(split_ts, side="left"))
    train_end = max(0, test_pos - embargo_bars)
    return PurgedSplitResult(
        train_dates=dates[:train_end],
        test_dates=dates[test_pos:],
        embargo_dates=dates[train_end:test_pos],
        split_date=split_ts,
        horizon=v_h,
        entry_shift=v_e,
        embargo_bars=embargo_bars,
    )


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
    """Paired ablation comparison on common visible universe (Section 3.4 & 3.5).

    Fixes:
    - Decouples Block Bootstrap CI from Newey-West failure (e.g. ``LAGS_TOO_LONG``).
    - Records explicit ``ci_reason`` when Bootstrap CI cannot be computed (including
      ``BLOCK_SIZE_TOO_LARGE`` when ``block_size >= n_common`` or
      ``BLOCK_SIZE_BELOW_HORIZON`` warning/reason if ``block_size < horizon``).
    """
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

    b_arr = validate_numeric_frame(baseline, "baseline")
    c_arr = validate_numeric_frame(candidate, "candidate")
    e_arr = validate_eligible_frame(common_elig, "common_eligible")
    sig_corrs: list[float] = []
    for i in range(b_arr.shape[0]):
        m = e_arr[i]
        if int(m.sum()) >= 2:
            sc = spearman_1d(b_arr[i, m], c_arr[i, m])
            if math.isfinite(sc):
                sig_corrs.append(sc)
    sig_corr_mean = float(np.mean(sig_corrs)) if sig_corrs else math.nan

    ic_b = common_base.daily["ic"] * baseline_direction
    ic_c = common_cand.daily["ic"] * candidate_direction
    ic_pair = pd.concat([ic_b.rename("b"), ic_c.rename("c")], axis=1).dropna()
    ic_corr = (
        float(ic_pair["b"].corr(ic_pair["c"]))
        if len(ic_pair) >= 2
        and not is_constant_1d(ic_pair["b"].to_numpy(dtype=np.float64))
        and not is_constant_1d(ic_pair["c"].to_numpy(dtype=np.float64))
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
    ci_reason: str | None = None

    has_gap = _has_internal_gap(valid_mask)
    zero_diff_std = n_common >= 2 and float(np.std(valid_diff, ddof=1)) < STD_TOL

    if n_common < min_dates:
        nw_reason = "TOO_FEW_DATES"
    elif zero_diff_std:
        nw_reason = "ZERO_DIFF_STD"
    elif has_gap:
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

    # Decouple Block Bootstrap CI from NW lag failure; still reject gaps/zero-std/short blocks.
    if n_common < min_dates:
        ci_reason = "TOO_FEW_DATES"
    elif zero_diff_std:
        ci_reason = "ZERO_DIFF_STD"
    elif has_gap:
        ci_reason = "IC_GAP"
    elif v_block < horizon:
        ci_reason = "BLOCK_SIZE_BELOW_HORIZON"
    elif v_block >= n_common:
        ci_reason = "BLOCK_SIZE_TOO_LARGE"
    else:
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
        ci_reason=ci_reason,
    )


def capacity_stress(
    rebalances: pd.DataFrame,
    *,
    adv: pd.DataFrame,
    capital: float,
    participation_limit: float,
) -> dict[str, float]:
    """Estimate ADV participation stress and single-trade capital capacity (Section 3.6).

    Fixes:
    - Uses ``decision_date`` ADV when present (falls back to index ``date`` only if
      ``decision_date`` is absent), preventing execution-date ADV lookahead.
    - Rejects non-finite (``+inf`` / ``-inf``) ADV values.
    - Reports ``n_nan_trade_values`` instead of silently dropping NaN ``trade_value`` rows.
    """
    v_cap = validate_float(capital, "capital", min_exclusive=0.0)
    v_lim = validate_float(
        participation_limit, "participation_limit", min_exclusive=0.0, max_inclusive=1.0
    )
    adv = validate_and_sort_time_series(adv, "adv", allow_inf=True)
    if not isinstance(rebalances, pd.DataFrame):
        raise TypeError(
            f"Parameter 'rebalances' must be a pandas DataFrame, got {type(rebalances).__name__}."
        )
    if rebalances.empty:
        return {
            "n_trades": 0.0,
            "n_nan_trade_values": 0.0,
            "adv_coverage": math.nan,
            "median_participation": math.nan,
            "p95_participation": math.nan,
            "max_participation": math.nan,
            "implied_capital_cap": math.nan,
        }

    if "trade_value" not in rebalances.columns:
        raise ValueError("Parameter 'rebalances' must contain a 'trade_value' column.")
    tv_series = rebalances["trade_value"].astype(np.float64)
    if np.isinf(tv_series.to_numpy(dtype=np.float64, copy=False)).any():
        raise ValueError("Parameter 'rebalances[trade_value]' must not contain +/-inf values.")
    n_nan_tv = int(tv_series.isna().sum())
    nonzero = rebalances[tv_series.abs() > 0.0]
    n_trades = int(len(nonzero))
    if n_trades == 0:
        return {
            "n_trades": 0.0,
            "n_nan_trade_values": float(n_nan_tv),
            "adv_coverage": math.nan,
            "median_participation": math.nan,
            "p95_participation": math.nan,
            "max_participation": math.nan,
            "implied_capital_cap": math.nan,
        }

    # Prefer decision_date ADV to avoid lookahead into execution-date volume.
    if "decision_date" in nonzero.columns:
        dates_idx = pd.DatetimeIndex(nonzero["decision_date"])
    elif "decision_date" in nonzero.index.names:
        dates_idx = nonzero.index.get_level_values("decision_date")
    else:
        dates_idx = nonzero.index.get_level_values("date")
    syms_idx = nonzero.index.get_level_values("symbol")

    r_pos = adv.index.get_indexer(dates_idx)
    c_pos = adv.columns.get_indexer(syms_idx)
    adv_mat = adv.to_numpy(dtype=np.float64, copy=False)
    in_bounds = (r_pos >= 0) & (c_pos >= 0)
    adv_vals = np.full(len(nonzero), np.nan, dtype=np.float64)
    adv_vals[in_bounds] = adv_mat[r_pos[in_bounds], c_pos[in_bounds]]
    trade_abs = nonzero["trade_value"].abs().to_numpy(dtype=np.float64, copy=False)

    valid_adv = np.isfinite(adv_vals) & (adv_vals > 0.0) & np.isfinite(trade_abs)
    cov = float(valid_adv.mean())
    if not np.any(valid_adv):
        return {
            "n_trades": float(n_trades),
            "n_nan_trade_values": float(n_nan_tv),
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
        "n_nan_trade_values": float(n_nan_tv),
        "adv_coverage": cov,
        "median_participation": float(np.median(part)),
        "p95_participation": float(np.quantile(part, 0.95)),
        "max_participation": float(np.max(part)),
        "implied_capital_cap": float(np.min(caps)),
    }
