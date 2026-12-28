"""Cross-sectional factor correlation, orthogonalization, and cluster-capped weighting.

Pure NumPy/Pandas implementation with zero SciPy dependencies and 100% determinism.
All cross-sectional operations operate strictly date-by-date (zero lookahead).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from factor_evaluation._groups import (
    STD_TOL,
    average_rank_times_two,
    is_constant_1d,
)
from factor_evaluation._validate import (
    validate_and_reindex_eligible,
    validate_and_sort_time_series,
    validate_float,
    validate_int,
    validate_unique_axes,
)


@dataclass(frozen=True, slots=True)
class CrossSectionalCorrelationResult:
    """Time-averaged cross-sectional correlation summary across candidate factors."""

    correlation_matrix: pd.DataFrame
    max_abs_correlation: pd.Series
    redundant_pairs: tuple[tuple[str, str, float], ...]
    n_dates: int
    method: str








def _align_factor_dict(
    factors: dict[str, pd.DataFrame],
    eligible: pd.DataFrame | None = None,
) -> tuple[list[str], pd.Index, pd.Index, dict[str, np.ndarray], np.ndarray]:
    """Align factor DataFrames and optional eligibility mask onto common (dates, assets)."""
    if not factors:
        raise ValueError("factors dictionary must be non-empty")

    validated_factors: dict[str, pd.DataFrame] = {}
    for name, df in factors.items():
        vdf = validate_and_sort_time_series(df, f"factors[{name!r}]", allow_inf=True, expected_type="dataframe")
        assert isinstance(vdf, pd.DataFrame)
        validated_factors[name] = vdf
    factors = validated_factors
    if eligible is not None:
        validate_unique_axes(eligible, "eligible")

    names = list(factors.keys())
    common_dates = factors[names[0]].index
    common_assets = factors[names[0]].columns
    for name in names[1:]:
        common_dates = common_dates.intersection(factors[name].index)
        common_assets = common_assets.intersection(factors[name].columns)
    if eligible is not None:
        common_dates = common_dates.intersection(eligible.index)
        common_assets = common_assets.intersection(eligible.columns)

    common_dates = common_dates.sort_values()
    if len(common_dates) == 0 or len(common_assets) == 0:
        raise ValueError("No overlapping dates or assets across factors")

    arrays: dict[str, np.ndarray] = {}
    for name in names:
        arr = (
            factors[name]
            .reindex(index=common_dates, columns=common_assets)
            .to_numpy(dtype=np.float64, copy=True)
        )
        arrays[name] = arr

    if eligible is not None:
        elig_arr = validate_and_reindex_eligible(eligible, common_dates, common_assets, "eligible")
    else:
        elig_arr = np.ones((len(common_dates), len(common_assets)), dtype=bool)

    return names, common_dates, common_assets, arrays, elig_arr


def _rank_row(x: np.ndarray) -> np.ndarray:
    """Compute average-tie ranks for a 1-D finite float array using shared _groups helper."""
    return average_rank_times_two(x).astype(np.float64) * 0.5




def _standardize_row(x: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-std standardization with safe constant-vector handling."""
    mean = float(np.mean(x))
    xc = x - mean
    std = float(np.std(xc, ddof=0))
    if is_constant_1d(x) or std <= STD_TOL:
        return np.zeros_like(xc)
    return xc / std


def factor_correlation_matrix(
    factors: dict[str, pd.DataFrame],
    *,
    eligible: pd.DataFrame | None = None,
    method: str = "spearman",
    corr_threshold: float = 0.70,
    min_cross_section: int = 10,
    abs_daily: bool = False,
) -> CrossSectionalCorrelationResult:
    """Compute time-averaged cross-sectional factor correlation matrix.

    Parameters
    ----------
    factors:
        Mapping of factor name -> DataFrame(index=dates, columns=assets).
    eligible:
        Optional boolean mask DataFrame(index=dates, columns=assets).
    method:
        ``"spearman"`` (rank correlation) or ``"pearson"``.
    corr_threshold:
        Absolute correlation threshold above which pairs are flagged as redundant.
    min_cross_section:
        Minimum number of jointly valid assets required on a date.
    """
    if method not in ("spearman", "pearson"):
        raise ValueError(f"method must be 'spearman' or 'pearson', got {method!r}")
    corr_threshold = validate_float(corr_threshold, "corr_threshold", min_exclusive=0.0, max_inclusive=1.0)
    min_cross_section = validate_int(min_cross_section, "min_cross_section", min_value=2)

    names, common_dates, _, arrays, elig_arr = _align_factor_dict(factors, eligible)
    k = len(names)
    t_len = len(common_dates)

    # Stack to (T, K, N)
    cube = np.stack([arrays[name] for name in names], axis=1)
    corr_sum = np.zeros((k, k), dtype=np.float64)
    corr_cnt = np.zeros((k, k), dtype=np.int64)
    valid_dates = 0

    for t in range(t_len):
        base_mask = elig_arr[t]
        if int(np.sum(base_mask)) < min_cross_section:
            continue
        fin_mat = np.isfinite(cube[t]) & base_mask[None, :]  # (K, N)
        first_mask = fin_mat[0]
        if k > 1 and bool(np.all(fin_mat == first_mask[None, :])):
            m = int(np.sum(first_mask))
            if m < min_cross_section:
                continue
            z_mat = np.empty((k, m), dtype=np.float64)
            valid_row = np.zeros(k, dtype=bool)
            for i in range(k):
                xi = cube[t, i, first_mask]
                if is_constant_1d(xi):
                    z_mat[i] = 0.0
                    continue
                if method == "spearman":
                    xi = _rank_row(xi)
                zi = _standardize_row(xi)
                norm = float(np.linalg.norm(zi))
                if norm > 1e-12:
                    z_mat[i] = zi / norm
                    valid_row[i] = True
                else:
                    z_mat[i] = 0.0
            c_mat = np.clip(z_mat @ z_mat.T, -1.0, 1.0)
            if abs_daily:
                c_mat = np.abs(c_mat)
            pair_ok = np.outer(valid_row, valid_row)
            np.fill_diagonal(pair_ok, True)
            np.fill_diagonal(c_mat, 1.0)
            corr_sum += np.where(pair_ok, c_mat, 0.0)
            corr_cnt += pair_ok.astype(np.int64)
            if int(np.sum(valid_row)) >= 2:
                valid_dates += 1
            continue

        date_used = False
        if k == 1:
            if int(np.sum(fin_mat[0])) >= min_cross_section:
                xi = cube[t, 0, fin_mat[0]]
                if not is_constant_1d(xi):
                    if method == "spearman":
                        xi = _rank_row(xi)
                    if float(np.linalg.norm(_standardize_row(xi))) > 1e-12:
                        corr_sum[0, 0] += 1.0
                        corr_cnt[0, 0] += 1
                        date_used = True
        for i in range(k):
            if k > 1:
                corr_sum[i, i] += 1.0
                corr_cnt[i, i] += 1
            xi_all = cube[t, i]
            fi = fin_mat[i]
            for j in range(i + 1, k):
                mask = fi & fin_mat[j]
                if int(np.sum(mask)) < min_cross_section:
                    continue
                xi = xi_all[mask]
                xj = cube[t, j, mask]
                if is_constant_1d(xi) or is_constant_1d(xj):
                    continue
                if method == "spearman":
                    xi = _rank_row(xi)
                    xj = _rank_row(xj)
                zi = _standardize_row(xi)
                zj = _standardize_row(xj)
                denom = float(np.linalg.norm(zi) * np.linalg.norm(zj))
                if denom <= 1e-12:
                    continue
                r = float(np.clip(np.dot(zi, zj) / denom, -1.0, 1.0))
                if abs_daily:
                    r = abs(r)
                corr_sum[i, j] += r
                corr_sum[j, i] += r
                corr_cnt[i, j] += 1
                corr_cnt[j, i] += 1
                date_used = True
        if date_used:
            valid_dates += 1

    mat = np.full((k, k), np.nan, dtype=np.float64)
    nonzero = corr_cnt > 0
    mat[nonzero] = corr_sum[nonzero] / corr_cnt[nonzero]
    np.fill_diagonal(mat, 1.0)

    corr_df = pd.DataFrame(mat, index=names, columns=names)

    # Max abs correlation against any other factor
    abs_off = np.abs(mat.copy())
    np.fill_diagonal(abs_off, np.nan)
    max_abs_vals: list[float] = []
    for i in range(k):
        row = abs_off[i]
        finite = row[np.isfinite(row)]
        max_abs_vals.append(float(np.max(finite)) if finite.size > 0 else (0.0 if k <= 1 else math.nan))
    max_abs_series = pd.Series(max_abs_vals, index=names, name="max_abs_corr")

    redundant: list[tuple[str, str, float]] = []
    for i in range(k):
        for j in range(i + 1, k):
            val = float(mat[i, j])
            if np.isfinite(val) and abs(val) >= corr_threshold:
                redundant.append((names[i], names[j], val))
    redundant.sort(key=lambda item: abs(item[2]), reverse=True)

    return CrossSectionalCorrelationResult(
        correlation_matrix=corr_df,
        max_abs_correlation=max_abs_series,
        redundant_pairs=tuple(redundant),
        n_dates=valid_dates,
        method=method,
    )



def tail_crash_correlation(
    returns_a: pd.Series,
    returns_b: pd.Series | None = None,
    *,
    market_returns: pd.Series | None = None,
    tail_quantile: float = 0.05,
    min_tail_obs: int = 5,
) -> dict[str, float]:
    """Compare factor/strategy correlation during market tail crashes vs normal days.

    If ``returns_b`` is ``None``, measures downside tail beta/correlation against
    ``market_returns`` (required in that case). Otherwise computes correlation
    between ``returns_a`` and ``returns_b`` on left-tail days defined by
    ``market_returns`` (or ``returns_a`` when ``market_returns`` is omitted).
    """
    q = validate_float(tail_quantile, "tail_quantile", min_exclusive=0.0, max_inclusive=0.5)
    min_obs = validate_int(min_tail_obs, "min_tail_obs", min_value=2)
    if returns_b is None and market_returns is None:
        raise ValueError("Provide either returns_b or market_returns.")
    returns_a = validate_and_sort_time_series(returns_a, "returns_a", expected_type="series")
    if returns_b is not None:
        returns_b = validate_and_sort_time_series(returns_b, "returns_b", expected_type="series")
    if market_returns is not None:
        market_returns = validate_and_sort_time_series(market_returns, "market_returns", expected_type="series")
    b_series = market_returns if returns_b is None else returns_b
    ref_series = market_returns if market_returns is not None else returns_a
    assert b_series is not None and ref_series is not None

    df = pd.concat(
        [returns_a.rename("a"), b_series.rename("b"), ref_series.rename("ref")],
        axis=1,
    ).dropna()
    if len(df) < max(min_obs * 2, 10):
        return {
            "n_obs": float(len(df)),
            "n_tail": 0.0,
            "full_corr": math.nan,
            "normal_corr": math.nan,
            "tail_corr": math.nan,
            "tail_corr_delta": math.nan,
            "tail_threshold": math.nan,
        }

    thresh = float(np.quantile(df["ref"].to_numpy(dtype=np.float64), q))
    tail_mask = (df["ref"] <= thresh).to_numpy()
    norm_mask = ~tail_mask
    a_arr = df["a"].to_numpy(dtype=np.float64)
    b_arr = df["b"].to_numpy(dtype=np.float64)

    def _pearson_safe(x: np.ndarray, y: np.ndarray) -> float:
        if x.size < 2:
            return math.nan
        mx = float(np.mean(x))
        my = float(np.mean(y))
        dx = x - mx
        dy = y - my
        sx = float(np.max(np.abs(dx)))
        sy = float(np.max(np.abs(dy)))
        if sx <= 0.0 or sy <= 0.0 or not (math.isfinite(sx) and math.isfinite(sy)):
            return math.nan
        dx_s = dx / sx
        dy_s = dy / sy
        sd_x = math.sqrt(float(np.dot(dx_s, dx_s)) / float(x.size)) * sx
        sd_y = math.sqrt(float(np.dot(dy_s, dy_s)) / float(y.size)) * sy
        if sd_x <= STD_TOL * max(1.0, abs(mx)) or sd_y <= STD_TOL * max(1.0, abs(my)):
            return math.nan
        den = math.sqrt(float(np.dot(dx_s, dx_s))) * math.sqrt(float(np.dot(dy_s, dy_s)))
        return float(np.clip(np.dot(dx_s, dy_s) / den, -1.0, 1.0)) if den > 0.0 else math.nan

    full_c = _pearson_safe(a_arr, b_arr)
    tail_c = (
        _pearson_safe(a_arr[tail_mask], b_arr[tail_mask])
        if int(tail_mask.sum()) >= min_obs
        else math.nan
    )
    norm_c = (
        _pearson_safe(a_arr[norm_mask], b_arr[norm_mask])
        if int(norm_mask.sum()) >= min_obs
        else math.nan
    )
    delta = (
        tail_c - norm_c if math.isfinite(tail_c) and math.isfinite(norm_c) else math.nan
    )
    return {
        "n_obs": float(len(df)),
        "n_tail": float(int(tail_mask.sum())),
        "full_corr": full_c,
        "normal_corr": norm_c,
        "tail_corr": tail_c,
        "tail_corr_delta": delta,
        "tail_threshold": thresh,
    }





__all__ = [
    "CrossSectionalCorrelationResult",
    "factor_correlation_matrix",
    "tail_crash_correlation",
]
