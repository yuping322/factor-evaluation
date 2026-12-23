"""Lightweight anti-overfitting factor screening funnel (9Y true-PIT admission prep)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import pandas as pd
from quant_core.evaluation import newey_west_tstat

from factor_evaluation._groups import is_constant_1d
from factor_evaluation._inference import _has_internal_gap
from factor_evaluation._validate import (
    validate_and_sort_time_series,
    validate_float,
    validate_int,
    validate_non_empty_str,
)
from factor_evaluation.orthogonality import cluster_deduplicate
from factor_evaluation.overfit import adjust_pvalues


@dataclass(frozen=True, slots=True)
class ScreeningConfig:
    """Thresholds for the lightweight anti-overfitting factor screening funnel."""

    split_date: str = "2023-01-01"
    recent_start_date: str = "2025-01-01"
    nw_lags: int = 5
    fdr_method: Literal["BH", "BY"] = "BH"
    fdr_alpha: float = 0.05
    min_obs: int = 500
    min_years: int = 7
    min_obs_per_year: int = 60
    min_oos_obs: int = 20
    min_coverage: float = 0.50
    min_abs_nw_t: float = 2.0
    min_split_ic: float = 0.005
    min_loyo_mean_ic: float = 0.008
    min_positive_year_ratio: float = 0.65
    min_loyo_pos_year_ratio: float = 0.60
    max_decay_drop_ratio: float = 0.25
    cluster_corr_threshold: float = 0.70

    def __post_init__(self) -> None:
        for _d_name, _d_val in (
            ("split_date", self.split_date),
            ("recent_start_date", self.recent_start_date),
        ):
            if not isinstance(_d_val, str) or not _d_val.strip():
                raise ValueError(f"Parameter '{_d_name}' must be a valid date string, got {_d_val!r}.")
            ts = pd.Timestamp(_d_val)
            if pd.isna(ts):
                raise ValueError(f"Parameter '{_d_name}' must be a valid date string, got {_d_val!r}.")
        validate_int(self.nw_lags, "nw_lags", min_value=0)
        if self.fdr_method not in ("BH", "BY"):
            raise ValueError(f"fdr_method must be 'BH' or 'BY', got {self.fdr_method!r}")
        validate_float(self.fdr_alpha, "fdr_alpha", min_exclusive=0.0, max_inclusive=1.0)
        validate_int(self.min_obs, "min_obs", min_value=1)
        validate_int(self.min_years, "min_years", min_value=1)
        validate_int(self.min_obs_per_year, "min_obs_per_year", min_value=1)
        validate_int(self.min_oos_obs, "min_oos_obs", min_value=1)
        validate_float(self.min_coverage, "min_coverage", min_value=0.0, max_inclusive=1.0)
        validate_float(self.min_abs_nw_t, "min_abs_nw_t", min_value=0.0)
        validate_float(self.min_split_ic, "min_split_ic")
        validate_float(self.min_loyo_mean_ic, "min_loyo_mean_ic")
        validate_float(
            self.min_positive_year_ratio,
            "min_positive_year_ratio",
            min_value=0.0,
            max_inclusive=1.0,
        )
        validate_float(
            self.min_loyo_pos_year_ratio,
            "min_loyo_pos_year_ratio",
            min_value=0.0,
            max_inclusive=1.0,
        )
        validate_float(
            self.max_decay_drop_ratio,
            "max_decay_drop_ratio",
            min_value=0.0,
            max_inclusive=1.0,
        )
        validate_float(
            self.cluster_corr_threshold,
            "cluster_corr_threshold",
            min_exclusive=0.0,
            max_inclusive=1.0,
        )


@dataclass(frozen=True, slots=True)
class FactorScreenRecord:
    """Anti-overfitting diagnostic metrics for a single factor IC series."""

    factor: str
    direction: int
    n_obs: int
    n_years: int
    coverage: float
    autocorr_1d: float
    implied_half_life: float
    full_mean_ic: float
    full_icir: float
    full_nw_t: float
    full_nw_p: float
    disc_mean_ic: float
    disc_nw_t: float
    oos_mean_ic: float
    oos_nw_t: float
    split_sign_consistent: bool
    pos_years: int
    pos_year_ratio: float
    best_year: int
    best_year_ic: float
    worst_year: int
    worst_year_ic: float
    loyo_mean_ic: float
    loyo_pos_year_ratio: float
    prior_mean_ic: float
    recent_mean_ic: float
    decay_ratio: float
    robust_score: float
    disc_nw_p: float = math.nan
    nw_reason: str | None = None
    direction_reason: str | None = None
    oos_n_obs: int = 0
    oos_nw_reason: str | None = None


def _safe_nw_contiguous(series_vals: np.ndarray, lags: int) -> tuple[float, float, str | None]:
    """Compute Newey-West t-stat & p-value on a raw series WITHOUT silently dropping internal NaNs."""
    finite_mask = np.isfinite(series_vals)
    arr = series_vals[finite_mask]
    if arr.size < max(10, lags + 2):
        return math.nan, math.nan, "TOO_FEW_DATES"
    if _has_internal_gap(finite_mask):
        return math.nan, math.nan, "IC_GAP"
    if is_constant_1d(arr):
        return math.nan, math.nan, "ZERO_STD"
    t_val, p_val = newey_west_tstat(pd.Series(arr), maxlags=lags)
    t_val = float(t_val)
    p_val = float(p_val)
    if not math.isfinite(t_val) or not math.isfinite(p_val):
        return math.nan, math.nan, "INVALID_VARIANCE"
    return t_val, p_val, None


def evaluate_factor_robustness(
    ic_series: pd.Series,
    *,
    factor_name: str,
    coverage: float = 1.0,
    autocorr_1d: float = math.nan,
    config: ScreeningConfig | None = None,
) -> FactorScreenRecord:
    """Evaluate a factor's daily/periodic IC series for chronological & LOYO robustness.

    Fixes:
    - No B008 default argument instance (uses ``config: ScreeningConfig | None = None``).
    - Checks for internal NaN gaps (``IC_GAP``) BEFORE dropping NaNs for Newey-West.
    - Counts only calendar years with at least ``config.min_obs_per_year`` valid obs.
    - Validates ``autocorr_1d`` lies in ``[-1, 1]`` when finite.
    - Refuses to peek at full-sample direction when discovery has ``< 20`` valid dates.
    - Exposes ``disc_nw_p`` so ``apply_screening_gates`` gates t-stat and FDR strictly
      on the discovery window.
    """
    cfg = ScreeningConfig() if config is None else config
    factor_name = validate_non_empty_str(factor_name, "factor_name")
    coverage = validate_float(coverage, "coverage", min_value=0.0, max_inclusive=1.0)
    if not isinstance(autocorr_1d, (bool, np.bool_)) and isinstance(
        autocorr_1d, (int, float, np.integer, np.floating)
    ):
        ac = float(autocorr_1d)
        if math.isinf(ac):
            raise ValueError(f"autocorr_1d must be finite or NaN, got {ac}.")
        if math.isfinite(ac) and not (-1.0 <= ac <= 1.0):
            raise ValueError(f"autocorr_1d must lie in [-1, 1], got {ac}.")
    else:
        raise TypeError(f"autocorr_1d must be a real number, got {type(autocorr_1d).__name__}.")

    s_in = pd.Series(ic_series)
    if not isinstance(s_in.index, pd.DatetimeIndex):
        s_in.index = pd.to_datetime(s_in.index)
    s_raw = validate_and_sort_time_series(s_in, "ic_series", allow_inf=True).astype(np.float64)
    s_raw = s_raw.replace([np.inf, -np.inf], np.nan)
    s = s_raw.dropna()

    n_obs = int(len(s))
    if n_obs == 0:
        return FactorScreenRecord(
            factor=factor_name,
            direction=0,
            n_obs=0,
            n_years=0,
            coverage=float(coverage),
            autocorr_1d=ac,
            implied_half_life=math.nan,
            full_mean_ic=math.nan,
            full_icir=math.nan,
            full_nw_t=math.nan,
            full_nw_p=math.nan,
            disc_mean_ic=math.nan,
            disc_nw_t=math.nan,
            oos_mean_ic=math.nan,
            oos_nw_t=math.nan,
            split_sign_consistent=False,
            pos_years=0,
            pos_year_ratio=math.nan,
            best_year=-1,
            best_year_ic=math.nan,
            worst_year=-1,
            worst_year_ic=math.nan,
            loyo_mean_ic=math.nan,
            loyo_pos_year_ratio=math.nan,
            prior_mean_ic=math.nan,
            recent_mean_ic=math.nan,
            decay_ratio=math.nan,
            robust_score=math.nan,
            disc_nw_p=math.nan,
            nw_reason="TOO_FEW_DATES",
            direction_reason="INSUFFICIENT_DISCOVERY",
        )

    split_ts = pd.Timestamp(cfg.split_date)
    recent_ts = pd.Timestamp(cfg.recent_start_date)

    disc_raw_full = s_raw[s_raw.index < split_ts]
    oos_raw_full = s_raw[s_raw.index >= split_ts]
    disc_raw = disc_raw_full.dropna()
    oos_raw = oos_raw_full.dropna()

    # Lock sign strictly on discovery window (no full-sample fallback).
    if len(disc_raw) >= 20:
        direction = 1 if float(disc_raw.mean()) >= 0.0 else -1
        dir_reason: str | None = None
    else:
        direction = 0
        dir_reason = "INSUFFICIENT_DISCOVERY"

    sign_mul = float(direction) if direction != 0 else 1.0
    aligned = s * sign_mul
    aligned_raw = s_raw * sign_mul
    vals = aligned.to_numpy(dtype=np.float64)

    full_mean = float(np.mean(vals)) if direction != 0 else math.nan
    full_std = float(np.std(vals, ddof=1)) if n_obs > 1 else math.nan
    full_icir = (
        full_mean / full_std
        if (direction != 0 and math.isfinite(full_std) and full_std > 1e-12)
        else math.nan
    )
    full_nw_t, full_nw_p, full_nw_reason = _safe_nw_contiguous(
        aligned_raw.to_numpy(dtype=np.float64), cfg.nw_lags
    )

    disc_vals = (disc_raw * sign_mul).to_numpy(dtype=np.float64)
    oos_vals = (oos_raw * sign_mul).to_numpy(dtype=np.float64)
    disc_mean = float(np.mean(disc_vals)) if (direction != 0 and disc_vals.size > 0) else math.nan
    oos_mean = float(np.mean(oos_vals)) if (direction != 0 and oos_vals.size > 0) else math.nan
    disc_nw_t, disc_nw_p, disc_nw_reason = _safe_nw_contiguous(
        (disc_raw_full * sign_mul).to_numpy(dtype=np.float64), cfg.nw_lags
    )
    oos_nw_t, _, oos_nw_reason = _safe_nw_contiguous(
        (oos_raw_full * sign_mul).to_numpy(dtype=np.float64), cfg.nw_lags
    )
    if direction == 0:
        full_nw_t = full_nw_p = disc_nw_t = disc_nw_p = oos_nw_t = math.nan

    nw_reason = disc_nw_reason or full_nw_reason

    split_consistent = bool(
        direction != 0
        and math.isfinite(disc_mean)
        and math.isfinite(oos_mean)
        and disc_mean > 0.0
        and oos_mean > 0.0
    )

    # Filter calendar years with insufficient observations so a 1-day stub cannot count as a year.
    yr_grp = aligned.groupby(aligned.index.year)
    yr_counts = yr_grp.count()
    valid_years = yr_counts[yr_counts >= cfg.min_obs_per_year].index
    yearly = yr_grp.mean().loc[valid_years]
    n_years = int(len(yearly))
    if direction != 0 and n_years > 0:
        pos_years = int((yearly > 0.0).sum())
        pos_year_ratio = pos_years / n_years
        best_year = int(yearly.idxmax())
        best_year_ic = float(yearly.loc[best_year])
        worst_year = int(yearly.idxmin())
        worst_year_ic = float(yearly.loc[worst_year])
        if n_years >= 2:
            loyo_series = yearly.drop(index=best_year)
            loyo_mean = float(loyo_series.mean())
            loyo_pos_ratio = float((loyo_series > 0.0).mean())
        else:
            loyo_mean = math.nan
            loyo_pos_ratio = math.nan
    else:
        pos_years = 0
        pos_year_ratio = math.nan
        best_year = -1
        best_year_ic = math.nan
        worst_year = -1
        worst_year_ic = math.nan
        loyo_mean = math.nan
        loyo_pos_ratio = math.nan

    prior_vals = aligned[aligned.index < recent_ts].to_numpy(dtype=np.float64)
    recent_vals = aligned[aligned.index >= recent_ts].to_numpy(dtype=np.float64)
    prior_mean = float(np.mean(prior_vals)) if (direction != 0 and prior_vals.size > 0) else math.nan
    recent_mean = (
        float(np.mean(recent_vals)) if (direction != 0 and recent_vals.size > 0) else math.nan
    )
    if math.isfinite(prior_mean) and prior_mean > 1e-6 and math.isfinite(recent_mean):
        decay_ratio = recent_mean / prior_mean
    else:
        decay_ratio = math.nan

    if math.isfinite(ac) and 0.0 < ac < 0.9999:
        implied_hl = -math.log(2.0) / math.log(ac)
    elif math.isfinite(ac) and ac >= 0.9999:
        implied_hl = 999.0
    else:
        implied_hl = math.nan

    if (
        direction != 0
        and math.isfinite(loyo_mean)
        and math.isfinite(disc_mean)
        and math.isfinite(oos_mean)
        and math.isfinite(pos_year_ratio)
        and math.isfinite(disc_nw_t)
    ):
        split_floor = min(disc_mean, oos_mean)
        robust_score = (
            loyo_mean
            * max(0.0, pos_year_ratio)
            * (1.0 + max(0.0, min(split_floor / max(abs(full_mean), 1e-6), 1.0)))
            * math.log1p(max(0.0, disc_nw_t))
        )
    else:
        robust_score = math.nan

    return FactorScreenRecord(
        factor=factor_name,
        direction=direction,
        n_obs=n_obs,
        n_years=n_years,
        coverage=float(coverage),
        autocorr_1d=ac,
        implied_half_life=implied_hl,
        full_mean_ic=full_mean,
        full_icir=full_icir,
        full_nw_t=full_nw_t,
        full_nw_p=full_nw_p,
        disc_mean_ic=disc_mean,
        disc_nw_t=disc_nw_t,
        oos_mean_ic=oos_mean,
        oos_nw_t=oos_nw_t,
        split_sign_consistent=split_consistent,
        pos_years=pos_years,
        pos_year_ratio=pos_year_ratio,
        best_year=best_year,
        best_year_ic=best_year_ic,
        worst_year=worst_year,
        worst_year_ic=worst_year_ic,
        loyo_mean_ic=loyo_mean,
        loyo_pos_year_ratio=loyo_pos_ratio,
        prior_mean_ic=prior_mean,
        recent_mean_ic=recent_mean,
        decay_ratio=decay_ratio,
        robust_score=robust_score,
        disc_nw_p=disc_nw_p,
        nw_reason=nw_reason,
        direction_reason=dir_reason,
        oos_n_obs=int(len(oos_raw)),
        oos_nw_reason=oos_nw_reason,
    )


def apply_screening_gates(
    records: list[FactorScreenRecord] | pd.DataFrame,
    *,
    config: ScreeningConfig | None = None,
) -> pd.DataFrame:
    """Apply discovery-window BH/BY multiple-testing correction and hard anti-overfitting gates."""
    cfg = ScreeningConfig() if config is None else config
    if isinstance(records, pd.DataFrame):
        df = records.copy()
    else:
        df = pd.DataFrame([asdict(r) for r in records])

    if df.empty:
        return df
    required_cols = (
        "factor",
        "n_obs",
        "n_years",
        "full_mean_ic",
        "coverage",
        "split_sign_consistent",
        "disc_mean_ic",
        "oos_mean_ic",
        "loyo_mean_ic",
        "pos_year_ratio",
        "loyo_pos_year_ratio",
        "decay_ratio",
    )
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"apply_screening_gates missing required columns: {missing_cols}."
        )
    if not df["factor"].astype(str).is_unique:
        raise ValueError(
            "Duplicate factor names detected in apply_screening_gates; factor names must be unique."
        )

    # Gate FDR and min_abs_nw_t strictly on discovery-window p-value/t-stat (no OOS leakage).
    p_col = "disc_nw_p" if "disc_nw_p" in df.columns else "full_nw_p"
    p_map: dict[str, float | None] = {}
    for row in df.itertuples(index=False):
        p = getattr(row, p_col, math.nan)
        p_map[str(row.factor)] = None if (p is None or not math.isfinite(float(p))) else float(p)

    adj = adjust_pvalues(p_map, method=cfg.fdr_method)
    adj_map = dict(zip(adj["hypothesis_id"], adj["adjusted_p"], strict=True))
    df["fdr_q"] = df["factor"].astype(str).map(adj_map).astype(float)

    statuses: list[str] = []
    reasons_list: list[str] = []
    warnings_list: list[str] = []

    for row in df.itertuples(index=False):
        reasons: list[str] = []
        warns: list[str] = []

        dir_reason = getattr(row, "direction_reason", None)
        if dir_reason == "INSUFFICIENT_DISCOVERY" or int(getattr(row, "direction", 1)) == 0:
            reasons.append("INSUFFICIENT_DISCOVERY")

        n_obs_val = float(row.n_obs)
        n_years_val = float(row.n_years)
        if (
            not math.isfinite(n_obs_val)
            or not math.isfinite(n_years_val)
            or n_obs_val < cfg.min_obs
            or n_years_val < cfg.min_years
        ):
            reasons.append("SHORT_HISTORY")
        if not math.isfinite(float(row.full_mean_ic)):
            reasons.append("NON_FINITE_IC")
        if not math.isfinite(float(row.coverage)) or float(row.coverage) < cfg.min_coverage:
            reasons.append("LOW_COVERAGE")

        t_for_gate = float(getattr(row, "disc_nw_t", math.nan))
        if not math.isfinite(t_for_gate) or t_for_gate < cfg.min_abs_nw_t:
            reasons.append("LOW_NW_T")
        if not math.isfinite(float(row.fdr_q)) or float(row.fdr_q) > cfg.fdr_alpha:
            reasons.append("FDR_FAIL")
        oos_n_val = getattr(row, "oos_n_obs", None)
        if oos_n_val is not None and (
            not math.isfinite(float(oos_n_val))
            or int(oos_n_val) < cfg.min_oos_obs
        ):
            reasons.append("INSUFFICIENT_OOS")
        if getattr(row, "oos_nw_reason", None) == "IC_GAP":
            reasons.append("OOS_IC_GAP")
        if not bool(row.split_sign_consistent):
            reasons.append("SPLIT_SIGN_FLIP")
        else:
            if (
                not math.isfinite(float(row.disc_mean_ic))
                or float(row.disc_mean_ic) < cfg.min_split_ic
                or not math.isfinite(float(row.oos_mean_ic))
                or float(row.oos_mean_ic) < cfg.min_split_ic
            ):
                reasons.append("WEAK_SPLIT_IC")
        if (
            not math.isfinite(float(row.loyo_mean_ic))
            or float(row.loyo_mean_ic) < cfg.min_loyo_mean_ic
        ):
            reasons.append("LOYO_FAIL")
        if (
            not math.isfinite(float(row.pos_year_ratio))
            or float(row.pos_year_ratio) < cfg.min_positive_year_ratio
            or not math.isfinite(float(row.loyo_pos_year_ratio))
            or float(row.loyo_pos_year_ratio) < cfg.min_loyo_pos_year_ratio
        ):
            reasons.append("LOW_YEAR_WINRATE")

        if (
            math.isfinite(float(row.decay_ratio))
            and float(row.decay_ratio) < cfg.max_decay_drop_ratio
        ):
            warns.append("RECENT_DECAY_WARN")

        if not reasons:
            status = "PASS"
        elif (
            len(reasons) == 1
            and reasons[0] in ("WEAK_SPLIT_IC", "LOW_YEAR_WINRATE", "FDR_FAIL")
            and bool(row.split_sign_consistent)
            and math.isfinite(float(row.loyo_mean_ic))
            and float(row.loyo_mean_ic) > 0.005
        ):
            status = "WATCH"
        else:
            status = "REJECT"

        statuses.append(status)
        reasons_list.append(";".join(reasons))
        warnings_list.append(";".join(warns))

    df["status"] = statuses
    df["reject_reasons"] = reasons_list
    df["warnings"] = warnings_list
    return df.sort_values(
        by=["status", "robust_score", "factor"],
        ascending=[True, False, True],
        key=lambda col: (
            col.map({"PASS": 0, "WATCH": 1, "REJECT": 2}) if col.name == "status" else col
        ),
    ).reset_index(drop=True)


def cluster_and_deduplicate(
    ic_matrix: pd.DataFrame,
    screened_df: pd.DataFrame,
    *,
    corr_threshold: float = 0.70,
    min_periods: int = 200,
) -> pd.DataFrame:
    """Greedy IC-series clustering delegating to ``orthogonality.cluster_deduplicate(mode='ic_series')``."""
    ic_matrix = validate_and_sort_time_series(ic_matrix, "ic_matrix", allow_inf=True)
    corr_threshold = validate_float(
        corr_threshold, "corr_threshold", min_exclusive=0.0, max_inclusive=1.0
    )
    min_periods = validate_int(min_periods, "min_periods", min_value=2)
    df = screened_df.copy()
    if df.empty:
        return df
    missing_cols = [c for c in ("factor", "status", "robust_score") if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"cluster_and_deduplicate missing required columns: {missing_cols}."
        )
    if not df["factor"].astype(str).is_unique:
        raise ValueError(
            "Duplicate factor names detected in cluster_and_deduplicate; factor names must be unique."
        )

    valid_cols = [f for f in df["factor"] if f in ic_matrix.columns]
    if not valid_cols:
        df["cluster_id"] = -1
        df["is_cluster_rep"] = False
        df["cluster_rep"] = ""
        df["corr_to_rep"] = math.nan
        df["cluster_size"] = 0
        return df

    status_rank = {"PASS": 0, "WATCH": 1, "REJECT": 2}
    order_df = df[df["factor"].isin(valid_cols)].copy()
    order_df["_sr"] = order_df["status"].map(status_rank).fillna(9)
    order_df = order_df.sort_values(
        by=["_sr", "robust_score", "factor"], ascending=[True, False, True]
    )
    ordered_factors = list(order_df["factor"])

    sub_ic = ic_matrix[ordered_factors].replace([np.inf, -np.inf], np.nan)
    dedup = cluster_deduplicate(
        sub_ic,
        scores=None,
        corr_threshold=corr_threshold,
        method="pearson",
        mode="ic_series",
        min_periods=min_periods,
    )

    cluster_id_map: dict[str, int] = {}
    is_rep_map: dict[str, bool] = {}
    rep_name_map: dict[str, str] = {}
    corr_to_rep_map: dict[str, float] = {}

    for cid, rep in enumerate(dedup.kept_factors, start=1):
        cluster_id_map[rep] = cid
        is_rep_map[rep] = True
        rep_name_map[rep] = rep
        corr_to_rep_map[rep] = 1.0

    for dropped in dedup.dropped_factors:
        parent, corr_val = dedup.redundant_mapping[dropped]
        cluster_id_map[dropped] = cluster_id_map[parent]
        is_rep_map[dropped] = False
        rep_name_map[dropped] = parent
        corr_to_rep_map[dropped] = abs(float(corr_val))

    size_counts = pd.Series(cluster_id_map).value_counts().to_dict()
    df["cluster_id"] = df["factor"].map(cluster_id_map).fillna(-1).astype(int)
    df["is_cluster_rep"] = df["factor"].map(lambda f: bool(is_rep_map.get(f, False))).astype(bool)
    df["cluster_rep"] = df["factor"].map(rep_name_map).fillna("")
    df["corr_to_rep"] = df["factor"].map(corr_to_rep_map).astype(float)
    df["cluster_size"] = df["cluster_id"].map(size_counts).fillna(0).astype(int)
    return df
