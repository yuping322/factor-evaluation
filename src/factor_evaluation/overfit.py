"""Anti-overfitting audits, FDR adjustment, and deterministic placebos (zero SciPy)."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from factor_evaluation._math import norm_cdf, norm_ppf
from factor_evaluation._validate import (
    validate_and_reindex_eligible,
    validate_and_sort_time_series,
    validate_float,
    validate_int,
    validate_naive_timestamp,
    validate_unique_axes,
)


@dataclass(frozen=True, slots=True)
class PlaceboTestResult:
    """Result of a deterministic random-selection placebo test."""

    observed_cagr: float
    observed_sharpe: float
    null_cagr_mean: float
    null_cagr_std: float
    null_sharpe_mean: float
    null_sharpe_std: float
    p_value_cagr: float
    p_value_sharpe: float
    n_trials: int


@dataclass(frozen=True, slots=True)
class ShiftPlaceboResult:
    """Result of a zero-RNG deterministic circular-shift placebo test."""

    mode: Literal["circular_time", "cross_section_shift"]
    observed_score: float
    null_mean: float
    null_std: float
    null_max: float
    p_value: float
    z_score: float
    n_shifts: int
    n_valid_shifts: int


@dataclass(frozen=True, slots=True)
class BootstrapStressResult:
    """Result of a deterministic moving-block bootstrap stress test."""

    block_length: int
    n_paths: int
    p50_cagr: float
    p10_cagr: float
    p50_sharpe: float
    prob_positive_sharpe: float
    p50_mdd: float
    p90_mdd: float
    p95_mdd: float


@dataclass(frozen=True, slots=True)
class ParameterPlateauResult:
    """Summary of parameter-perturbation stability across a wide plateau."""

    n_variants: int
    sharpe_min: float
    sharpe_median: float
    sharpe_max: float
    sharpe_cv: float
    cagr_min: float
    cagr_median: float
    cagr_max: float
    is_stable: bool


@dataclass(frozen=True, slots=True)
class DeflatedSharpeResult:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio result."""

    observed_sharpe: float
    expected_max_sharpe: float
    dsr_probability: float
    skewness: float
    kurtosis: float
    n_obs: int
    num_trials: int
    passes_red_line: bool


@dataclass(frozen=True, slots=True)
class PBOResult:
    """Bailey et al. (2015) CSCV Probability of Backtest Overfitting result."""

    pbo: float
    median_logit: float
    n_combinations: int
    n_strategies: int
    n_partitions: int
    passes_red_line: bool


def _safe_std_1d(arr: np.ndarray, *, ddof: int = 1) -> float:
    n = int(arr.size)
    if n <= ddof:
        return 0.0
    xc = arr - float(np.mean(arr))
    scale = float(np.max(np.abs(xc)))
    if not math.isfinite(scale) or scale <= 0.0:
        return 0.0
    xs = xc / scale
    return float(math.sqrt(float(np.dot(xs, xs)) / float(n - ddof)) * scale)


def _annualized_cagr_sharpe(r: np.ndarray, periods_per_year: int) -> tuple[float, float]:
    fin = r[np.isfinite(r)]
    n = int(fin.size)
    if n < 2:
        return float("nan"), float("nan")
    mu = float(fin.mean())
    sd = _safe_std_1d(fin, ddof=1)
    if sd <= 1e-12 * max(1.0, abs(mu)):
        if mu > 1e-12:
            sharpe = math.inf
        elif mu < -1e-12:
            sharpe = -math.inf
        else:
            sharpe = 0.0
    else:
        sharpe = (mu / sd) * math.sqrt(float(periods_per_year))
    log_total = float(np.sum(np.log1p(np.clip(fin, -0.999999, None))))
    log_cagr = log_total * (float(periods_per_year) / float(n))
    if log_cagr > 709.0:
        cagr = math.inf
    elif log_cagr < -709.0:
        cagr = -1.0
    else:
        cagr = math.expm1(log_cagr)
    return cagr, sharpe


def placebo_test(
    observed_returns: pd.Series,
    asset_returns: pd.DataFrame,
    eligible_mask: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    *,
    n_holdings: int = 30,
    n_trials: int = 500,
    cost_per_rebalance: float = 0.0,
    observed_is_net: bool = False,
    periods_per_year: int = 252,
    seed: int = 42,
) -> PlaceboTestResult:
    """Deterministic random-selection placebo test against the exact same universe.

    Fixes:
    - Uses only decision-date ``eligible_mask`` (no lookahead into future return availability).
    - Leaves unheld dates and all-NaN holding days as ``NaN`` (never zero-filled).
    - Applies ``cost_per_rebalance`` symmetrically to observed and null paths when
      ``observed_is_net=False``.
    - Rejects ``NaN`` inside ``eligible_mask`` instead of coercing to ``True``.
    """
    n_trials = validate_int(n_trials, "n_trials", min_value=10)
    n_holdings = validate_int(n_holdings, "n_holdings", min_value=1)
    periods_per_year = validate_int(periods_per_year, "periods_per_year", min_value=1)
    seed = validate_int(seed, "seed", min_value=0)
    cost_per_rebalance = validate_float(cost_per_rebalance, "cost_per_rebalance", min_value=0.0)
    asset_returns = validate_and_sort_time_series(asset_returns, "asset_returns", expected_type="dataframe")
    validate_unique_axes(eligible_mask, "eligible_mask")

    obs_sorted = validate_and_sort_time_series(observed_returns, "observed_returns", expected_type="series")
    obs_clean = obs_sorted.replace([np.inf, -np.inf], np.nan).dropna()
    if len(obs_clean) < 2:
        raise ValueError("observed_returns must contain at least 2 finite observations")
    dates = obs_clean.index
    obs_arr = obs_clean.to_numpy(dtype=np.float64, copy=True)

    ar = (
        asset_returns.reindex(index=dates)
        .replace([np.inf, -np.inf], np.nan)
        .to_numpy(dtype=np.float64, copy=False)
    )
    rebal_valid = [validate_naive_timestamp(d, "rebalance_dates") for d in rebalance_dates]
    rebal = pd.DatetimeIndex(sorted({d for d in rebal_valid if d <= dates[-1]}))
    elig_rebal = validate_and_reindex_eligible(
        eligible_mask,
        index=rebal,
        columns=asset_returns.columns,
        name="eligible_mask",
    )

    slices: list[tuple[np.ndarray, np.ndarray]] = []
    for i, dt in enumerate(rebal):
        next_dt = rebal[i + 1] if i + 1 < len(rebal) else dates[-1]
        hm = np.where((dates > dt) & (dates <= next_dt))[0]
        if hm.size == 0:
            continue
        # Strict PIT eligibility at decision date only (no peeking at future finite returns).
        avail = np.where(elig_rebal[i])[0]
        if avail.size > 0:
            slices.append((hm, avail))

    if not slices:
        raise ValueError("No valid placebo rebalance slices with eligible assets.")

    if cost_per_rebalance > 0.0 and not observed_is_net:
        for hm, _ in slices:
            obs_arr[hm[0]] -= cost_per_rebalance

    obs_cagr, obs_sharpe = _annualized_cagr_sharpe(obs_arr, periods_per_year)

    rng = np.random.default_rng(seed)
    null_cagrs = np.empty(n_trials, dtype=np.float64)
    null_sharpes = np.empty(n_trials, dtype=np.float64)
    n_days = dates.size

    for b in range(n_trials):
        sim = np.full(n_days, np.nan, dtype=np.float64)
        for hm, avail in slices:
            k = min(n_holdings, avail.size)
            picks = rng.choice(avail, size=k, replace=False)
            sub = ar[np.ix_(hm, picks)]
            sub_fin = np.isfinite(sub)
            cnt = sub_fin.sum(axis=1)
            tot = np.where(sub_fin, sub, 0.0).sum(axis=1)
            held = np.where(cnt > 0, tot / np.where(cnt > 0, cnt, 1), np.nan)
            if cost_per_rebalance > 0.0 and np.isfinite(held[0]):
                held[0] -= cost_per_rebalance
            sim[hm] = held
        cagr_b, sh_b = _annualized_cagr_sharpe(sim, periods_per_year)
        null_cagrs[b] = cagr_b
        null_sharpes[b] = sh_b

    fin_cagr = null_cagrs[np.isfinite(null_cagrs)]
    fin_sh = null_sharpes[np.isfinite(null_sharpes)]
    if fin_cagr.size == 0 and fin_sh.size == 0 and not np.any(np.isinf(null_sharpes)):
        raise ValueError(
            "No valid placebo simulation returns across all trials (all-NaN asset_returns)."
        )
    valid_cagr = null_cagrs[~np.isnan(null_cagrs)]
    valid_sh = null_sharpes[~np.isnan(null_sharpes)]
    p_cagr = (
        float((1 + int(np.sum(valid_cagr >= obs_cagr))) / (1 + int(valid_cagr.size)))
        if not math.isnan(obs_cagr) and valid_cagr.size > 0
        else math.nan
    )
    p_sharpe = (
        float((1 + int(np.sum(valid_sh >= obs_sharpe))) / (1 + int(valid_sh.size)))
        if not math.isnan(obs_sharpe) and valid_sh.size > 0
        else math.nan
    )

    return PlaceboTestResult(
        observed_cagr=obs_cagr,
        observed_sharpe=obs_sharpe,
        null_cagr_mean=float(fin_cagr.mean()) if fin_cagr.size > 0 else math.nan,
        null_cagr_std=float(fin_cagr.std(ddof=1)) if fin_cagr.size > 1 else math.nan,
        null_sharpe_mean=float(fin_sh.mean()) if fin_sh.size > 0 else math.nan,
        null_sharpe_std=float(fin_sh.std(ddof=1)) if fin_sh.size > 1 else math.nan,
        p_value_cagr=p_cagr,
        p_value_sharpe=p_sharpe,
        n_trials=n_trials,
    )


def _fast_panel_ic_mean(
    f_arr: np.ndarray,
    r_arr: np.ndarray,
    mask: np.ndarray,
    *,
    min_cross_section: int,
    method: Literal["pearson", "rank"] = "pearson",
) -> float:
    """Fast vectorized scale-invariant mean cross-sectional IC on pre-aligned 2D arrays."""
    from factor_evaluation._groups import masked_corr_2d

    cnt = mask.sum(axis=1)
    good = cnt >= min_cross_section
    if not np.any(good):
        return math.nan
    ic = masked_corr_2d(f_arr[good], r_arr[good], mask[good], method=method)
    fin = ic[np.isfinite(ic)]
    return float(fin.mean()) if fin.size > 0 else math.nan

def _shift_placebo_summary(
    mode: Literal["circular_time", "cross_section_shift"],
    obs: float,
    null_vals: list[float],
    n_shifts: int,
) -> ShiftPlaceboResult:
    arr = np.asarray([v for v in null_vals if math.isfinite(v)], dtype=np.float64)
    n_valid = int(arr.size)
    if not math.isfinite(obs) or n_valid == 0:
        return ShiftPlaceboResult(
            mode=mode,
            observed_score=obs,
            null_mean=math.nan,
            null_std=math.nan,
            null_max=math.nan,
            p_value=math.nan,
            z_score=math.nan,
            n_shifts=n_shifts,
            n_valid_shifts=n_valid,
        )
    null_mean = float(arr.mean())
    null_std = float(arr.std(ddof=1)) if n_valid > 1 else 0.0
    null_max = float(np.max(np.abs(arr)))
    ge_count = int(np.sum(np.abs(arr) >= abs(obs) - 1e-15))
    # Phipson-Smyth exact finite-sample permutation p-value
    p_val = float((1 + ge_count) / (1 + n_valid))
    z_val = float((obs - null_mean) / null_std) if null_std > 1e-12 else math.nan
    return ShiftPlaceboResult(
        mode=mode,
        observed_score=obs,
        null_mean=null_mean,
        null_std=null_std,
        null_max=null_max,
        p_value=p_val,
        z_score=z_val,
        n_shifts=n_shifts,
        n_valid_shifts=n_valid,
    )


def circular_shift_placebo(
    factor: pd.DataFrame,
    forward_returns: pd.DataFrame,
    *,
    eligible: pd.DataFrame | None = None,
    n_shifts: int = 19,
    min_shift: int = 5,
    min_cross_section: int = 10,
    method: Literal["pearson", "rank"] = "pearson",
    observed_override: float | None = None,
) -> ShiftPlaceboResult:
    """Zero-RNG circular time-shift placebo preserving factor & return autocorrelation."""
    v_shifts = validate_int(n_shifts, "n_shifts", min_value=1)
    v_min_shift = validate_int(min_shift, "min_shift", min_value=1)
    v_min_cs = validate_int(min_cross_section, "min_cross_section", min_value=2)
    if method not in ("pearson", "rank"):
        raise ValueError(f"method must be 'pearson' or 'rank', got {method!r}.")
    v_obs_override = (
        validate_float(observed_override, "observed_override")
        if observed_override is not None
        else None
    )
    factor = validate_and_sort_time_series(factor, "factor", expected_type="dataframe")
    forward_returns = validate_and_sort_time_series(forward_returns, "forward_returns", expected_type="dataframe")
    if eligible is not None:
        validate_unique_axes(eligible, "eligible")

    common_dates = factor.index.intersection(forward_returns.index)
    common_assets = factor.columns.intersection(forward_returns.columns)
    if eligible is not None:
        common_dates = common_dates.intersection(eligible.index)
        common_assets = common_assets.intersection(eligible.columns)
    common_dates = common_dates.sort_values()
    t_len = len(common_dates)
    if t_len <= 2 * v_min_shift or len(common_assets) < v_min_cs:
        return _shift_placebo_summary("circular_time", math.nan, [], v_shifts)

    f_arr = factor.reindex(index=common_dates, columns=common_assets).to_numpy(dtype=np.float64)
    r_arr = forward_returns.reindex(index=common_dates, columns=common_assets).to_numpy(
        dtype=np.float64
    )
    if eligible is not None:
        e_arr = validate_and_reindex_eligible(eligible, common_dates, common_assets, "eligible")
    else:
        e_arr = np.ones((t_len, len(common_assets)), dtype=bool)

    f_fin = np.isfinite(f_arr)
    r_fin = np.isfinite(r_arr)
    obs = (
        v_obs_override
        if v_obs_override is not None
        else _fast_panel_ic_mean(
            f_arr, r_arr, e_arr & f_fin & r_fin, min_cross_section=v_min_cs, method=method
        )
    )

    lo, hi = v_min_shift, t_len - v_min_shift
    max_possible = hi - lo + 1
    actual_n = min(v_shifts, max_possible)
    shifts = sorted(
        {int(round(x)) for x in np.linspace(lo, hi, num=actual_n)}
    )
    null_vals: list[float] = []
    for s in shifts:
        f_s = np.roll(f_arr, s, axis=0)
        f_s_fin = np.roll(f_fin, s, axis=0)
        val = _fast_panel_ic_mean(
            f_s, r_arr, e_arr & f_s_fin & r_fin, min_cross_section=v_min_cs, method=method
        )
        null_vals.append(val)
    return _shift_placebo_summary("circular_time", obs, null_vals, len(shifts))


def cross_section_shift_placebo(
    factor: pd.DataFrame,
    forward_returns: pd.DataFrame,
    *,
    eligible: pd.DataFrame | None = None,
    n_shifts: int = 19,
    min_cross_section: int = 10,
    method: Literal["pearson", "rank"] = "pearson",
    observed_override: float | None = None,
) -> ShiftPlaceboResult:
    """Zero-RNG circular cross-sectional asset-shift placebo preserving factor time structure."""
    v_shifts = validate_int(n_shifts, "n_shifts", min_value=1)
    v_min_cs = validate_int(min_cross_section, "min_cross_section", min_value=2)
    if method not in ("pearson", "rank"):
        raise ValueError(f"method must be 'pearson' or 'rank', got {method!r}.")
    v_obs_override = (
        validate_float(observed_override, "observed_override")
        if observed_override is not None
        else None
    )
    factor = validate_and_sort_time_series(factor, "factor", expected_type="dataframe")
    forward_returns = validate_and_sort_time_series(forward_returns, "forward_returns", expected_type="dataframe")
    if eligible is not None:
        validate_unique_axes(eligible, "eligible")

    common_dates = factor.index.intersection(forward_returns.index)
    common_assets = factor.columns.intersection(forward_returns.columns)
    if eligible is not None:
        common_dates = common_dates.intersection(eligible.index)
        common_assets = common_assets.intersection(eligible.columns)
    common_dates = common_dates.sort_values()
    n_assets = len(common_assets)
    if len(common_dates) == 0 or n_assets < max(3, v_min_cs):
        return _shift_placebo_summary("cross_section_shift", math.nan, [], v_shifts)

    f_arr = factor.reindex(index=common_dates, columns=common_assets).to_numpy(dtype=np.float64)
    r_arr = forward_returns.reindex(index=common_dates, columns=common_assets).to_numpy(
        dtype=np.float64
    )
    if eligible is not None:
        e_arr = validate_and_reindex_eligible(eligible, common_dates, common_assets, "eligible")
    else:
        e_arr = np.ones((len(common_dates), n_assets), dtype=bool)

    f_fin = np.isfinite(f_arr)
    r_fin = np.isfinite(r_arr)
    obs = (
        v_obs_override
        if v_obs_override is not None
        else _fast_panel_ic_mean(
            f_arr, r_arr, e_arr & f_fin & r_fin, min_cross_section=v_min_cs, method=method
        )
    )

    actual_n = min(v_shifts, n_assets - 1)
    shifts = sorted({int(round(x)) for x in np.linspace(1, n_assets - 1, num=actual_n)})
    null_vals: list[float] = []
    for s in shifts:
        f_s = np.roll(f_arr, s, axis=1)
        f_s_fin = np.roll(f_fin, s, axis=1)
        val = _fast_panel_ic_mean(
            f_s, r_arr, e_arr & f_s_fin & r_fin, min_cross_section=v_min_cs, method=method
        )
        null_vals.append(val)
    return _shift_placebo_summary("cross_section_shift", obs, null_vals, len(shifts))


def block_bootstrap_stress(
    returns: pd.Series,
    *,
    block_length: int = 20,
    n_paths: int = 1000,
    periods_per_year: int = 252,
    seed: int = 42,
) -> BootstrapStressResult:
    """Deterministic moving-block bootstrap stress test preserving serial correlation."""
    block_length = validate_int(block_length, "block_length", min_value=1)
    n_paths = validate_int(n_paths, "n_paths", min_value=50)
    periods_per_year = validate_int(periods_per_year, "periods_per_year", min_value=1)
    seed = validate_int(seed, "seed", min_value=0)

    ret_sorted = validate_and_sort_time_series(returns, "returns", expected_type="series")
    raw = ret_sorted.to_numpy(dtype=np.float64, copy=False)
    if np.isinf(raw).any():
        raise ValueError("Parameter 'returns' must not contain infinite values.")
    arr = raw[~np.isnan(raw)]
    n = arr.size
    if n < block_length + 1:
        raise ValueError(f"returns length ({n}) must exceed block_length ({block_length})")

    n_blocks = int(math.ceil(float(n) / float(block_length)))
    max_start = n - block_length
    rng = np.random.default_rng(seed)

    cagrs = np.empty(n_paths, dtype=np.float64)
    sharpes = np.empty(n_paths, dtype=np.float64)
    mdds = np.empty(n_paths, dtype=np.float64)

    for b in range(n_paths):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        path = np.concatenate([arr[s : s + block_length] for s in starts])[:n]
        # Prepend initial log-NAV = 0.0 (NAV = 1.0) so day-1 losses are reflected in MDD
        # without float64 cumprod overflow on extreme positive returns.
        log_eq = np.concatenate(([0.0], np.cumsum(np.log1p(np.clip(path, -0.999999, None)))))
        log_peak = np.maximum.accumulate(log_eq)
        mdds[b] = float(np.expm1(np.min(log_eq - log_peak)))
        cagr_b, sh_b = _annualized_cagr_sharpe(path, periods_per_year)
        cagrs[b] = cagr_b
        sharpes[b] = sh_b

    def _safe_percentile(vals: np.ndarray, q: float) -> float:
        fin = vals[np.isfinite(vals)]
        if fin.size == vals.size:
            return float(np.percentile(vals, q))
        sorted_v = np.sort(vals)
        idx = (q / 100.0) * (sorted_v.size - 1)
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        if lo == hi or sorted_v[lo] == sorted_v[hi]:
            return float(sorted_v[lo])
        if math.isfinite(sorted_v[lo]) and math.isfinite(sorted_v[hi]):
            return float(sorted_v[lo] + (idx - lo) * (sorted_v[hi] - sorted_v[lo]))
        return float(sorted_v[lo] if (idx - lo) < 0.5 else sorted_v[hi])

    return BootstrapStressResult(
        block_length=block_length,
        n_paths=n_paths,
        p50_cagr=_safe_percentile(cagrs, 50),
        p10_cagr=_safe_percentile(cagrs, 10),
        p50_sharpe=_safe_percentile(sharpes, 50),
        prob_positive_sharpe=float((sharpes > 0.0).mean()),
        p50_mdd=_safe_percentile(mdds, 50),
        p90_mdd=_safe_percentile(mdds, 10),
        p95_mdd=_safe_percentile(mdds, 5),
    )


def parameter_plateau_check(
    variant_sharpes: list[float] | np.ndarray,
    variant_cagrs: list[float] | np.ndarray,
    *,
    max_sharpe_cv: float = 0.25,
    min_sharpe_floor: float = 0.30,
) -> ParameterPlateauResult:
    """Verify performance stability across +/-30% parameter perturbations."""
    max_sharpe_cv = validate_float(max_sharpe_cv, "max_sharpe_cv", min_value=0.0)
    min_sharpe_floor = validate_float(min_sharpe_floor, "min_sharpe_floor")
    sh_raw = np.asarray(variant_sharpes)
    cg_raw = np.asarray(variant_cagrs)
    if sh_raw.dtype == np.bool_ or cg_raw.dtype == np.bool_:
        raise TypeError("variant_sharpes and variant_cagrs must not have boolean dtype")
    sh = sh_raw.astype(np.float64)
    cg = cg_raw.astype(np.float64)
    if sh.ndim != 1 or cg.ndim != 1:
        raise ValueError("variant_sharpes and variant_cagrs must be 1D sequences")
    if sh.size == 0 or sh.size != cg.size:
        raise ValueError("variant_sharpes and variant_cagrs must be non-empty and same length")
    if not (np.all(np.isfinite(sh)) and np.all(np.isfinite(cg))):
        raise ValueError("variant_sharpes and variant_cagrs must contain only finite values")

    sh_med = float(np.median(sh))
    sh_mean = float(np.mean(sh))
    sh_std = float(np.std(sh, ddof=1)) if sh.size > 1 else 0.0
    cv = sh_std / abs(sh_mean) if abs(sh_mean) > 1e-12 else float("inf")
    sh_min = float(np.min(sh))
    stable = bool(sh_min >= min_sharpe_floor and cv <= max_sharpe_cv)

    return ParameterPlateauResult(
        n_variants=int(sh.size),
        sharpe_min=sh_min,
        sharpe_median=sh_med,
        sharpe_max=float(np.max(sh)),
        sharpe_cv=cv,
        cagr_min=float(np.min(cg)),
        cagr_median=float(np.median(cg)),
        cagr_max=float(np.max(cg)),
        is_stable=stable,
    )


def deflated_sharpe_ratio(
    returns: pd.Series | np.ndarray,
    *,
    num_trials: int,
    periods_per_year: int = 252,
    trial_sharpe_std: float | None = None,
    min_dsr: float = 0.95,
) -> DeflatedSharpeResult:
    """Compute the Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).

    Uses consistent ``ddof=0`` standardization for skewness and kurtosis so that
    kurtosis always satisfies ``kurtosis >= 1.0``, and assigns ``+inf``/``1.0``
    (or ``-inf``/``0.0``) for constant positive (or negative) returns.
    """
    num_trials = validate_int(num_trials, "num_trials", min_value=1)
    periods_per_year = validate_int(periods_per_year, "periods_per_year", min_value=1)
    min_dsr = validate_float(min_dsr, "min_dsr", min_value=0.0, max_inclusive=1.0)
    if trial_sharpe_std is not None:
        trial_sharpe_std = validate_float(trial_sharpe_std, "trial_sharpe_std", min_exclusive=0.0)
    if isinstance(returns, pd.Series):
        returns = validate_and_sort_time_series(returns, "returns", expected_type="series")
    raw_arr = np.asarray(returns)
    if raw_arr.dtype == np.bool_ or np.iscomplexobj(raw_arr):
        raise TypeError(f"Parameter 'returns' must have a real numeric dtype, got {raw_arr.dtype}.")
    arr = raw_arr.astype(np.float64)
    if arr.ndim != 1:
        raise ValueError("returns must be a 1D Series or array")
    if np.isinf(arr).any():
        raise ValueError("Parameter 'returns' must not contain infinite values.")
    arr = arr[~np.isnan(arr)]
    n = int(arr.size)
    if n < 10:
        raise ValueError("returns must contain at least 10 finite observations")

    mu = float(np.mean(arr))
    sd = _safe_std_1d(arr, ddof=1)
    if sd <= 1e-12 * max(1.0, abs(mu)):
        if mu > 1e-12:
            obs_sh, dsr_prob, passes = math.inf, 1.0, True
        elif mu < -1e-12:
            obs_sh, dsr_prob, passes = -math.inf, 0.0, False
        else:
            obs_sh, dsr_prob, passes = 0.0, 0.0, False
        return DeflatedSharpeResult(
            observed_sharpe=obs_sh,
            expected_max_sharpe=0.0,
            dsr_probability=dsr_prob,
            skewness=0.0,
            kurtosis=3.0,
            n_obs=n,
            num_trials=num_trials,
            passes_red_line=passes,
        )

    sr_per_period = mu / sd
    sr_ann = sr_per_period * math.sqrt(periods_per_year)
    # Consistent population moments (ddof=0) guarantee Pearson kurtosis >= 1.0.
    sd_pop = _safe_std_1d(arr, ddof=0)
    z = (arr - mu) / sd_pop
    skew = float(np.mean(z**3))
    kurt = max(float(np.mean(z**4)), 1.0)

    euler_gamma = 0.5772156649015329
    if num_trials == 1:
        sr_star_pp = 0.0
    else:
        std_sr = (
            trial_sharpe_std / math.sqrt(periods_per_year)
            if trial_sharpe_std is not None
            else 1.0 / math.sqrt(max(n - 1, 1))
        )
        z1 = norm_ppf(1.0 - 1.0 / float(num_trials))
        z2 = norm_ppf(1.0 - 1.0 / (float(num_trials) * math.e))
        sr_star_pp = std_sr * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)

    denom_inner = 1.0 - skew * sr_per_period + ((kurt - 1.0) / 4.0) * (sr_per_period**2)
    denom = math.sqrt(max(denom_inner, 1e-12))
    z_stat = (sr_per_period - sr_star_pp) * math.sqrt(max(n - 1, 1)) / denom
    dsr_prob = norm_cdf(z_stat)

    return DeflatedSharpeResult(
        observed_sharpe=float(sr_ann),
        expected_max_sharpe=float(sr_star_pp * math.sqrt(periods_per_year)),
        dsr_probability=float(dsr_prob),
        skewness=skew,
        kurtosis=kurt,
        n_obs=n,
        num_trials=num_trials,
        passes_red_line=bool(dsr_prob >= min_dsr),
    )


def _zero_vol_sharpe(mean: np.ndarray, sd: np.ndarray, ann: float) -> np.ndarray:
    """Compute Sharpe array distinguishing constant positive (+inf), negative (-inf), and zero (0)."""
    out = np.empty_like(mean, dtype=np.float64)
    normal = sd > 1e-12 * np.maximum(1.0, np.abs(mean))
    out[normal] = mean[normal] / sd[normal] * ann
    flat = ~normal
    if np.any(flat):
        m_flat = mean[flat]
        out[flat] = np.where(m_flat > 1e-12, np.inf, np.where(m_flat < -1e-12, -np.inf, 0.0))
    return out


def probability_of_backtest_overfitting(
    strategy_returns: pd.DataFrame,
    *,
    n_partitions: int = 10,
    periods_per_year: int = 252,
    max_pbo: float = 0.50,
) -> PBOResult:
    """Compute CSCV Probability of Backtest Overfitting (Bailey et al., 2015)."""
    n_partitions = validate_int(n_partitions, "n_partitions", min_value=4)
    if n_partitions % 2 != 0:
        raise ValueError("n_partitions must be an even integer >= 4")
    periods_per_year = validate_int(periods_per_year, "periods_per_year", min_value=1)
    max_pbo = validate_float(max_pbo, "max_pbo", min_value=0.0, max_inclusive=1.0)
    sr_sorted = validate_and_sort_time_series(strategy_returns, "strategy_returns", expected_type="dataframe")
    clean = sr_sorted.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    t_len, m = clean.shape
    if m < 2:
        raise ValueError("strategy_returns must have at least 2 strategy columns")
    if t_len < n_partitions * 5:
        raise ValueError("Not enough rows for requested n_partitions")

    block_len = t_len // n_partitions
    usable = block_len * n_partitions
    mat = clean.iloc[:usable].to_numpy(dtype=np.float64)
    # Center by global column means and scale by max(|mat_c|) before accumulating block
    # sufficient statistics to prevent both catastrophic cancellation on constant streams
    # and float64 squaring overflow/underflow on extreme-magnitude return streams.
    col_mean = mat.mean(axis=0)
    mat_c = mat - col_mean[None, :]
    col_scale = np.max(np.abs(mat_c), axis=0)
    safe_scale = np.where(col_scale > 0.0, col_scale, 1.0)
    mat_s = mat_c / safe_scale[None, :]
    blocks_3d = mat_s.reshape(n_partitions, block_len, m)
    b_sum_s = blocks_3d.sum(axis=1)
    b_sum_sq_s = np.einsum("sbm,sbm->sm", blocks_3d, blocks_3d)
    total_sum_s = b_sum_s.sum(axis=0)
    total_sum_sq_s = b_sum_sq_s.sum(axis=0)

    half = n_partitions // 2
    n_half = float(half * block_len)
    dof_half = float(half * block_len - 1)
    ann = math.sqrt(periods_per_year)

    logits: list[float] = []
    underperform = 0

    for is_idx in itertools.combinations(range(n_partitions), half):
        idx_arr = list(is_idx)
        is_s1_s = b_sum_s[idx_arr].sum(axis=0)
        is_s2_s = b_sum_sq_s[idx_arr].sum(axis=0)
        oos_s1_s = total_sum_s - is_s1_s
        oos_s2_s = total_sum_sq_s - is_s2_s

        is_dmean_s = is_s1_s / n_half
        oos_dmean_s = oos_s1_s / n_half
        is_mean = col_mean + is_dmean_s * safe_scale
        oos_mean = col_mean + oos_dmean_s * safe_scale
        is_var_s = np.maximum(is_s2_s - n_half * is_dmean_s * is_dmean_s, 0.0) / dof_half
        oos_var_s = np.maximum(oos_s2_s - n_half * oos_dmean_s * oos_dmean_s, 0.0) / dof_half
        is_sd = np.sqrt(is_var_s) * safe_scale
        oos_sd = np.sqrt(oos_var_s) * safe_scale

        is_sr = _zero_vol_sharpe(is_mean, is_sd, ann)
        oos_sr = _zero_vol_sharpe(oos_mean, oos_sd, ann)

        best_is = int(np.argmax(is_sr))
        winner_oos = float(oos_sr[best_is])
        if math.isfinite(winner_oos):
            strictly_less = float(np.sum(oos_sr < winner_oos - 1e-12))
            tied = float(np.sum(np.abs(oos_sr - winner_oos) <= 1e-12))
        elif winner_oos > 0.0:
            strictly_less = float(np.sum(oos_sr < math.inf))
            tied = float(np.sum(oos_sr == math.inf))
        else:
            strictly_less = 0.0
            tied = float(np.sum(oos_sr == -math.inf))

        w_bar = (strictly_less + 0.5 * (tied + 1.0)) / float(m + 1)
        w_bar = min(max(w_bar, 1e-6), 1.0 - 1e-6)
        logit = math.log(w_bar / (1.0 - w_bar))
        logits.append(logit)
        if logit <= 0.0:
            underperform += 1

    n_comb = len(logits)
    pbo = float(underperform / n_comb) if n_comb > 0 else 1.0
    med_logit = float(np.median(logits)) if n_comb > 0 else 0.0

    return PBOResult(
        pbo=pbo,
        median_logit=med_logit,
        n_combinations=n_comb,
        n_strategies=m,
        n_partitions=n_partitions,
        passes_red_line=bool(pbo <= max_pbo),
    )


def adjust_pvalues(
    p_values: dict[str, float | None],
    *,
    method: Literal["BH", "BY"] = "BY",
    total_trials: int | None = None,
) -> pd.DataFrame:
    """Adjust a full hypothesis family with BH or BY (Section 3.5).

    Parameters
    ----------
    total_trials : int | None, default None
        Optional global number of hypotheses tested across batches/sweeps
        (must be ``>= len(p_values)`` when provided). Prevents cross-batch FDR
        p-hacking by using ``M = total_trials`` as the multiple-testing
        denominator (and harmonic sum ``c(M)`` for BY).
    """
    if method not in ("BH", "BY"):
        raise ValueError(f"Parameter 'method' must be 'BH' or 'BY', got {method!r}.")
    if not p_values:
        if total_trials is not None:
            validate_int(total_trials, "total_trials", min_value=1)
        return pd.DataFrame(
            columns=["hypothesis_id", "raw_p", "adjusted_p", "method", "n_tests", "is_placeholder"]
        )

    ids = list(p_values.keys())
    m = len(ids)
    if total_trials is not None:
        m_eff = validate_int(total_trials, "total_trials", min_value=m)
    else:
        m_eff = m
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
                raise TypeError(
                    f"p-value for {k!r} must be a real number or None, got {type(v).__name__}."
                )
            fv = float(v)
            if not (0.0 <= fv <= 1.0):
                raise ValueError(f"p-value for {k!r} must be in [0, 1], got {fv}.")
            raw_list.append(fv)
            placeholders.append(False)

    raw_arr = np.asarray(raw_list, dtype=np.float64)
    order = np.argsort(raw_arr, kind="mergesort")
    sorted_p = raw_arr[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    if method == "BY":
        scale = float(np.sum(1.0 / np.arange(1, m_eff + 1, dtype=np.float64)))
    else:
        scale = 1.0
    adj_sorted = np.minimum.accumulate((float(m_eff) * scale * sorted_p / ranks)[::-1])[::-1]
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
            "n_tests": m_eff,
            "is_placeholder": placeholders,
        }
    )


__all__ = [
    "BootstrapStressResult",
    "DeflatedSharpeResult",
    "PBOResult",
    "ParameterPlateauResult",
    "PlaceboTestResult",
    "ShiftPlaceboResult",
    "adjust_pvalues",
    "block_bootstrap_stress",
    "circular_shift_placebo",
    "cross_section_shift_placebo",
    "deflated_sharpe_ratio",
    "parameter_plateau_check",
    "placebo_test",
    "probability_of_backtest_overfitting",
]
