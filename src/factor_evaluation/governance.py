"""Slow shrunk-IR governance and anti-overfitting red-line audit utilities.

All routines are 100% deterministic (explicit seed or seedless), pure NumPy/Pandas
with zero SciPy dependency, and enforce strict causality (``lag >= 1``) so
governance weights never peek at unfinished holding periods.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from factor_evaluation._validate import (
    validate_and_sort_time_series,
    validate_float,
    validate_int,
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


def shrunk_ir_weights(
    ic_frame: pd.DataFrame,
    *,
    expanding_weight: float = 0.75,
    rolling_window: int = 12,
    min_periods: int = 6,
    ema_alpha: float = 0.25,
    max_weight: float = 0.35,
    min_weight: float = 0.05,
    lag: int = 1,
) -> pd.DataFrame:
    """Compute strictly causal slow Empirical-Bayes shrunk-IR sleeve weights.

    At each date ``t``, only realized IC observations at index ``<= t - lag`` are
    used (guaranteeing zero lookahead when ``lag >= 1`` full holding period).
    Raw shrunk IR blends ``expanding_weight`` of expanding-window IR with
    ``1 - expanding_weight`` of trailing ``rolling_window`` IR, clips negative
    values to zero, enforces ``[min_weight, max_weight]`` bounds, and applies
    slow EMA smoothing (``ema_alpha``).
    """
    if not isinstance(ic_frame, pd.DataFrame) or ic_frame.empty:
        raise ValueError("ic_frame must be a non-empty DataFrame")
    validate_unique_axes(ic_frame, "ic_frame")
    lag = validate_int(lag, "lag", min_value=0)
    if lag < 1:
        raise ValueError(f"lag must be >= 1 to guarantee causality, got {lag}")
    expanding_weight = validate_float(expanding_weight, "expanding_weight", min_value=0.0, max_inclusive=1.0)
    ema_alpha = validate_float(ema_alpha, "ema_alpha", min_exclusive=0.0, max_inclusive=1.0)
    rolling_window = validate_int(rolling_window, "rolling_window", min_value=2)
    min_periods = validate_int(min_periods, "min_periods", min_value=2)

    n_cols = ic_frame.shape[1]
    min_weight = validate_float(min_weight, "min_weight", min_value=0.0, max_inclusive=1.0)
    max_weight = validate_float(max_weight, "max_weight", min_exclusive=0.0, max_inclusive=1.0)
    if min_weight > max_weight:
        raise ValueError("Invalid min_weight / max_weight bounds: min_weight > max_weight")
    if min_weight * n_cols > 1.0 + 1e-9:
        raise ValueError(f"min_weight ({min_weight}) * n_cols ({n_cols}) exceeds 1.0")
    if max_weight * n_cols < 1.0 - 1e-9:
        raise ValueError(f"max_weight ({max_weight}) * n_cols ({n_cols}) is below 1.0")

    ic_sorted = validate_and_sort_time_series(ic_frame, "ic_frame")
    vals = ic_sorted.to_numpy(dtype=np.float64, copy=False)
    n_rows = vals.shape[0]
    w_out = np.empty((n_rows, n_cols), dtype=np.float64)
    prev_w = np.full(n_cols, 1.0 / float(n_cols), dtype=np.float64)

    for t in range(n_rows):
        end = t - lag + 1
        if end < min_periods:
            w_out[t] = prev_w
            continue

        hist = vals[:end]
        raw_ir = np.zeros(n_cols, dtype=np.float64)
        for j in range(n_cols):
            col_h = hist[:, j]
            col_h = col_h[np.isfinite(col_h)]
            if col_h.size < min_periods:
                raw_ir[j] = 0.0
                continue
            sd_exp = float(col_h.std(ddof=1))
            ir_exp = float(col_h.mean()) / (sd_exp + 1e-8)
            sub_r = col_h[-rolling_window:] if col_h.size >= rolling_window else col_h
            if sub_r.size >= min(4, min_periods):
                sd_r = float(sub_r.std(ddof=1))
                ir_rol = float(sub_r.mean()) / (sd_r + 1e-8)
            else:
                ir_rol = ir_exp
            shrunk = expanding_weight * ir_exp + (1.0 - expanding_weight) * ir_rol
            raw_ir[j] = max(shrunk, 0.0)

        ir_sum = float(raw_ir.sum())
        if ir_sum <= 1e-12:
            target = np.full(n_cols, 1.0 / float(n_cols), dtype=np.float64)
        else:
            target = raw_ir / ir_sum

        # Exact Euclidean projection onto bounded simplex {w in [min_w, max_w]: sum(w) = 1}
        lo_tau = float(np.min(target)) - max_weight
        hi_tau = float(np.max(target)) - min_weight
        for _ in range(64):
            mid_tau = 0.5 * (lo_tau + hi_tau)
            if float(np.clip(target - mid_tau, min_weight, max_weight).sum()) > 1.0:
                lo_tau = mid_tau
            else:
                hi_tau = mid_tau
        target = np.clip(target - 0.5 * (lo_tau + hi_tau), min_weight, max_weight)

        cur_w = (1.0 - ema_alpha) * prev_w + ema_alpha * target
        cur_w = cur_w / float(cur_w.sum())
        w_out[t] = cur_w
        prev_w = cur_w

    return pd.DataFrame(w_out, index=ic_sorted.index, columns=ic_sorted.columns)


def _annualized_cagr_sharpe(r: np.ndarray, periods_per_year: int) -> tuple[float, float]:
    n = r.size
    if n < 2:
        return float("nan"), float("nan")
    mu = float(r.mean())
    sd = float(r.std(ddof=1))
    sharpe = (mu / sd) * math.sqrt(float(periods_per_year)) if sd > 1e-12 else 0.0
    total = float(np.prod(1.0 + np.clip(r, -0.999999, None)))
    cagr = total ** (float(periods_per_year) / float(n)) - 1.0 if total > 0.0 else -1.0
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
    periods_per_year: int = 252,
    seed: int = 42,
) -> PlaceboTestResult:
    """Deterministic random-selection placebo test against the exact same universe."""
    n_trials = validate_int(n_trials, "n_trials", min_value=10)
    n_holdings = validate_int(n_holdings, "n_holdings", min_value=1)
    periods_per_year = validate_int(periods_per_year, "periods_per_year", min_value=1)
    cost_per_rebalance = validate_float(cost_per_rebalance, "cost_per_rebalance", min_value=0.0)
    validate_unique_axes(asset_returns, "asset_returns")
    validate_unique_axes(eligible_mask, "eligible_mask")

    obs_sorted = validate_and_sort_time_series(observed_returns, "observed_returns")
    obs_clean = obs_sorted.replace([np.inf, -np.inf], np.nan).dropna()
    if len(obs_clean) < 2:
        raise ValueError("observed_returns must contain at least 2 finite observations")
    dates = obs_clean.index
    obs_arr = obs_clean.to_numpy(dtype=np.float64, copy=False)
    obs_cagr, obs_sharpe = _annualized_cagr_sharpe(obs_arr, periods_per_year)

    ar = (
        asset_returns.reindex(index=dates)
        .replace([np.inf, -np.inf], np.nan)
        .to_numpy(dtype=np.float64, copy=False)
    )
    finite_ar = np.isfinite(ar)
    rebal = pd.DatetimeIndex(sorted({d for d in rebalance_dates if d <= dates[-1]}))
    elig_rebal = (
        eligible_mask.reindex(index=rebal, columns=asset_returns.columns, fill_value=False)
        .astype(bool)
        .to_numpy(dtype=bool)
    )

    slices: list[tuple[np.ndarray, np.ndarray]] = []
    for i, dt in enumerate(rebal):
        next_dt = rebal[i + 1] if i + 1 < len(rebal) else dates[-1]
        hm = np.where((dates > dt) & (dates <= next_dt))[0]
        if hm.size == 0:
            continue
        has_ret = finite_ar[hm].any(axis=0)
        avail = np.where(elig_rebal[i] & has_ret)[0]
        if avail.size > 0:
            slices.append((hm, avail))

    if not slices:
        raise ValueError(
            "No valid placebo rebalance slices with eligible assets and finite asset_returns."
        )

    rng = np.random.default_rng(seed)
    null_cagrs = np.empty(n_trials, dtype=np.float64)
    null_sharpes = np.empty(n_trials, dtype=np.float64)
    n_days = dates.size

    for b in range(n_trials):
        sim = np.zeros(n_days, dtype=np.float64)
        for hm, avail in slices:
            k = min(n_holdings, avail.size)
            picks = rng.choice(avail, size=k, replace=False)
            sub = ar[np.ix_(hm, picks)]
            sub_fin = np.isfinite(sub)
            cnt = sub_fin.sum(axis=1)
            tot = np.where(sub_fin, sub, 0.0).sum(axis=1)
            sim[hm] = np.where(cnt > 0, tot / np.where(cnt > 0, cnt, 1), 0.0)
            if cost_per_rebalance > 0.0:
                sim[hm[0]] -= cost_per_rebalance
        cagr_b, sh_b = _annualized_cagr_sharpe(sim, periods_per_year)
        null_cagrs[b] = cagr_b
        null_sharpes[b] = sh_b

    p_cagr = float((1 + int(np.sum(null_cagrs >= obs_cagr))) / (1 + n_trials))
    p_sharpe = float((1 + int(np.sum(null_sharpes >= obs_sharpe))) / (1 + n_trials))

    return PlaceboTestResult(
        observed_cagr=obs_cagr,
        observed_sharpe=obs_sharpe,
        null_cagr_mean=float(null_cagrs.mean()),
        null_cagr_std=float(null_cagrs.std(ddof=1)),
        null_sharpe_mean=float(null_sharpes.mean()),
        null_sharpe_std=float(null_sharpes.std(ddof=1)),
        p_value_cagr=p_cagr,
        p_value_sharpe=p_sharpe,
        n_trials=n_trials,
    )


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

    ret_sorted = validate_and_sort_time_series(returns, "returns")
    raw = ret_sorted.to_numpy(dtype=np.float64, copy=False)
    arr = raw[np.isfinite(raw)]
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
        eq = np.cumprod(1.0 + np.clip(path, -0.999999, None))
        peak = np.maximum.accumulate(eq)
        safe_peak = np.where(peak > 1e-12, peak, 1.0)
        mdds[b] = float(np.where(peak > 1e-12, eq / safe_peak - 1.0, -1.0).min())
        cagr_b, sh_b = _annualized_cagr_sharpe(path, periods_per_year)
        cagrs[b] = cagr_b
        sharpes[b] = sh_b

    return BootstrapStressResult(
        block_length=block_length,
        n_paths=n_paths,
        p50_cagr=float(np.percentile(cagrs, 50)),
        p10_cagr=float(np.percentile(cagrs, 10)),
        p50_sharpe=float(np.percentile(sharpes, 50)),
        prob_positive_sharpe=float((sharpes > 0.0).mean()),
        p50_mdd=float(np.percentile(mdds, 50)),
        p90_mdd=float(np.percentile(mdds, 10)),
        p95_mdd=float(np.percentile(mdds, 5)),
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


def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _norm_ppf(p: float) -> float:
    """Acklam rational approximation for standard normal inverse CDF (zero SciPy)."""
    if not (0.0 < p < 1.0):
        raise ValueError("p must lie strictly in (0, 1)")
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        ) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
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

    Adjusts the observed Sharpe ratio for non-normality (skewness and kurtosis) and
    selection bias from trying ``num_trials`` independent strategy/factor variants.
    """
    num_trials = validate_int(num_trials, "num_trials", min_value=1)
    periods_per_year = validate_int(periods_per_year, "periods_per_year", min_value=1)
    min_dsr = validate_float(min_dsr, "min_dsr", min_value=0.0, max_inclusive=1.0)
    if trial_sharpe_std is not None:
        trial_sharpe_std = validate_float(trial_sharpe_std, "trial_sharpe_std", min_exclusive=0.0)
    if isinstance(returns, pd.Series):
        returns = validate_and_sort_time_series(returns, "returns")
    raw_arr = np.asarray(returns)
    if raw_arr.dtype == np.bool_ or np.iscomplexobj(raw_arr):
        raise TypeError(f"Parameter 'returns' must have a real numeric dtype, got {raw_arr.dtype}.")
    arr = raw_arr.astype(np.float64)
    if arr.ndim != 1:
        raise ValueError("returns must be a 1D Series or array")
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n < 10:
        raise ValueError("returns must contain at least 10 finite observations")

    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    if sd <= 1e-12:
        return DeflatedSharpeResult(
            observed_sharpe=0.0,
            expected_max_sharpe=0.0,
            dsr_probability=0.0,
            skewness=0.0,
            kurtosis=3.0,
            n_obs=n,
            num_trials=num_trials,
            passes_red_line=False,
        )

    sr_per_period = mu / sd
    sr_ann = sr_per_period * math.sqrt(periods_per_year)
    z = (arr - mu) / sd
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4))

    # Expected maximum Sharpe ratio across num_trials under the null (per-period scale)
    euler_gamma = 0.5772156649015329
    if num_trials == 1:
        sr_star_pp = 0.0
    else:
        std_sr = (
            trial_sharpe_std / math.sqrt(periods_per_year)
            if trial_sharpe_std is not None
            else 1.0 / math.sqrt(max(n - 1, 1))
        )
        z1 = _norm_ppf(1.0 - 1.0 / float(num_trials))
        z2 = _norm_ppf(1.0 - 1.0 / (float(num_trials) * math.e))
        sr_star_pp = std_sr * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)

    denom_inner = 1.0 - skew * sr_per_period + ((kurt - 1.0) / 4.0) * (sr_per_period**2)
    denom = math.sqrt(max(denom_inner, 1e-12))
    z_stat = (sr_per_period - sr_star_pp) * math.sqrt(max(n - 1, 1)) / denom
    dsr_prob = _norm_cdf(z_stat)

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


def probability_of_backtest_overfitting(
    strategy_returns: pd.DataFrame,
    *,
    n_partitions: int = 10,
    periods_per_year: int = 252,
    max_pbo: float = 0.50,
) -> PBOResult:
    """Compute CSCV Probability of Backtest Overfitting (Bailey et al., 2015).

    Splits the ``T x M`` matrix of candidate strategy/factor returns into
    ``n_partitions`` equal contiguous blocks (must be even). Evaluates all
    ``C(S, S/2)`` deterministic IS/OOS splits; PBO is the fraction of splits where
    the in-sample optimal strategy ranks below the OOS median.
    """
    n_partitions = validate_int(n_partitions, "n_partitions", min_value=4)
    if n_partitions % 2 != 0:
        raise ValueError("n_partitions must be an even integer >= 4")
    periods_per_year = validate_int(periods_per_year, "periods_per_year", min_value=1)
    max_pbo = validate_float(max_pbo, "max_pbo", min_value=0.0, max_inclusive=1.0)
    sr_sorted = validate_and_sort_time_series(strategy_returns, "strategy_returns")
    clean = sr_sorted.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    t_len, m = clean.shape
    if m < 2:
        raise ValueError("strategy_returns must have at least 2 strategy columns")
    if t_len < n_partitions * 5:
        raise ValueError("Not enough rows for requested n_partitions")

    block_len = t_len // n_partitions
    usable = block_len * n_partitions
    mat = clean.iloc[:usable].to_numpy(dtype=np.float64)
    blocks_3d = mat.reshape(n_partitions, block_len, m)
    b_sum = blocks_3d.sum(axis=1)
    b_sum_sq = np.einsum("sbm,sbm->sm", blocks_3d, blocks_3d)
    total_sum = b_sum.sum(axis=0)
    total_sum_sq = b_sum_sq.sum(axis=0)

    half = n_partitions // 2
    n_half = float(half * block_len)
    dof_half = float(half * block_len - 1)
    ann = math.sqrt(periods_per_year)

    logits: list[float] = []
    underperform = 0

    for is_idx in itertools.combinations(range(n_partitions), half):
        idx_arr = list(is_idx)
        is_s1 = b_sum[idx_arr].sum(axis=0)
        is_s2 = b_sum_sq[idx_arr].sum(axis=0)
        oos_s1 = total_sum - is_s1
        oos_s2 = total_sum_sq - is_s2

        is_mean = is_s1 / n_half
        oos_mean = oos_s1 / n_half
        is_var = np.maximum(is_s2 - n_half * is_mean * is_mean, 0.0) / dof_half
        oos_var = np.maximum(oos_s2 - n_half * oos_mean * oos_mean, 0.0) / dof_half
        is_sd = np.sqrt(is_var)
        oos_sd = np.sqrt(oos_var)

        safe_is_sd = np.where(is_sd > 1e-12, is_sd, 1.0)
        safe_oos_sd = np.where(oos_sd > 1e-12, oos_sd, 1.0)
        is_sr = np.where(is_sd > 1e-12, is_mean / safe_is_sd * ann, -1e9)
        oos_sr = np.where(oos_sd > 1e-12, oos_mean / safe_oos_sd * ann, -1e9)

        best_is = int(np.argmax(is_sr))
        winner_oos = oos_sr[best_is]
        strictly_less = float(np.sum(oos_sr < winner_oos - 1e-12))
        tied = float(np.sum(np.abs(oos_sr - winner_oos) <= 1e-12))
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


__all__ = [
    "BootstrapStressResult",
    "DeflatedSharpeResult",
    "PBOResult",
    "ParameterPlateauResult",
    "PlaceboTestResult",
    "block_bootstrap_stress",
    "deflated_sharpe_ratio",
    "parameter_plateau_check",
    "placebo_test",
    "probability_of_backtest_overfitting",
    "shrunk_ir_weights",
]
