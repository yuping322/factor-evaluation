"""Cross-sectional factor correlation, orthogonalization, and cluster-capped weighting.

Pure NumPy/Pandas implementation with zero SciPy dependencies and 100% determinism.
All cross-sectional operations operate strictly date-by-date (zero lookahead).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from factor_evaluation._groups import (
    STD_TOL,
    average_rank_times_two,
    is_constant_1d,
    spearman_1d,
)
from factor_evaluation._validate import (
    descending_score_key,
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


@dataclass(frozen=True, slots=True)
class OrthogonalizationResult:
    """Result of cross-sectional factor orthogonalization."""

    factors: dict[str, pd.DataFrame]
    method: str
    order: tuple[str, ...]
    mean_abs_corr_before: float
    mean_abs_corr_after: float


@dataclass(frozen=True, slots=True)
class ClusterDeduplicationResult:
    """Result of correlation-threshold factor deduplication within or across clusters."""

    kept_factors: tuple[str, ...]
    dropped_factors: tuple[str, ...]
    redundant_mapping: dict[str, tuple[str, float]]
    correlation_matrix: pd.DataFrame
    corr_threshold: float


@dataclass(frozen=True, slots=True)
class ClusterWeightResult:
    """Result of enforcing hard cluster weight ceilings."""

    factor_weights: dict[str, float]
    cluster_weights: dict[str, float]
    capped_clusters: tuple[str, ...]
    max_cluster_weight: float


def _align_factor_dict(
    factors: dict[str, pd.DataFrame],
    eligible: pd.DataFrame | None = None,
) -> tuple[list[str], pd.Index, pd.Index, dict[str, np.ndarray], np.ndarray]:
    """Align factor DataFrames and optional eligibility mask onto common (dates, assets)."""
    if not factors:
        raise ValueError("factors dictionary must be non-empty")

    validated_factors: dict[str, pd.DataFrame] = {}
    for name, df in factors.items():
        vdf = validate_and_sort_time_series(df, f"factors[{name!r}]", allow_inf=True)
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
        max_abs_vals.append(float(np.max(finite)) if finite.size > 0 else 0.0)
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


def _mean_off_diag_abs_corr(corr_df: pd.DataFrame) -> float:
    arr = corr_df.to_numpy(dtype=np.float64, copy=True)
    if arr.shape[0] <= 1:
        return 0.0
    np.fill_diagonal(arr, np.nan)
    finite = np.abs(arr[np.isfinite(arr)])
    return float(np.mean(finite)) if finite.size > 0 else math.nan


def orthogonalize_factors(
    factors: dict[str, pd.DataFrame],
    *,
    eligible: pd.DataFrame | None = None,
    method: str = "symmetric",
    order: list[str] | tuple[str, ...] | None = None,
    rank_transform: bool = True,
    min_cross_section: int = 10,
) -> OrthogonalizationResult:
    """Orthogonalize multiple factors strictly cross-sectionally on each date.

    Fixes:
    - Uses ``k + 1`` minimum degrees of freedom (allows valid ``3 factors x 4 stocks``).
    - Reports ``NaN`` (not ``0.0``) for ``mean_abs_corr_after`` when no valid off-diag pairs exist.
    - Detects rank-deficient / collinear factor matrices in Löwdin symmetric
      orthogonalization and leaves unidentifiable cross-sections as ``NaN`` instead
      of returning collinear columns.
    """
    min_cross_section = validate_int(min_cross_section, "min_cross_section", min_value=2)
    if method not in ("symmetric", "sequential"):
        raise ValueError(f"method must be 'symmetric' or 'sequential', got {method!r}")

    names, common_dates, common_assets, arrays, elig_arr = _align_factor_dict(factors, eligible)
    if order is not None:
        if set(order) != set(names) or len(order) != len(names):
            raise ValueError("order must be a permutation of factors keys")
        ordered_names = tuple(order)
    else:
        ordered_names = tuple(names)

    k = len(ordered_names)
    t_len = len(common_dates)
    n_len = len(common_assets)

    before_corr = factor_correlation_matrix(
        {name: factors[name] for name in ordered_names},
        eligible=eligible,
        method="spearman" if rank_transform else "pearson",
        min_cross_section=min_cross_section,
    )

    out_cube = np.full((k, t_len, n_len), np.nan, dtype=np.float64)
    in_cube = np.stack([arrays[name] for name in ordered_names], axis=0)  # (K, T, N)

    for t in range(t_len):
        joint_mask = elig_arr[t].copy()
        for i in range(k):
            joint_mask &= np.isfinite(in_cube[i, t])
        m = int(np.sum(joint_mask))
        # Need at least k + 1 points for k zero-mean factors to span k-dim subspace.
        if m < max(min_cross_section, k + 1):
            continue

        z = np.empty((m, k), dtype=np.float64)
        for i in range(k):
            col = in_cube[i, t, joint_mask]
            if rank_transform:
                col = _rank_row(col)
            z[:, i] = _standardize_row(col)

        if method == "symmetric":
            # Löwdin symmetric orthogonalization: Z_orth = Z @ (Z^T Z / m)^(-1/2)
            gram = (z.T @ z) / float(m)
            eigvals, eigvecs = np.linalg.eigh(gram)
            if float(np.min(eigvals)) <= 1e-8:
                # Collinear / rank-deficient cross-section cannot be symmetrically orthogonalized.
                continue
            inv_sqrt = 1.0 / np.sqrt(eigvals)
            transform = eigvecs @ np.diag(inv_sqrt) @ eigvecs.T
            z_orth = z @ transform
        else:
            # Sequential Gram-Schmidt with intercept already removed (columns zero-mean)
            z_orth = np.zeros_like(z)
            col_valid = np.ones(k, dtype=bool)
            for i in range(k):
                v = z[:, i].copy()
                v_orig_norm = float(np.linalg.norm(v))
                if v_orig_norm <= 1e-12:
                    col_valid[i] = False
                    continue
                for prev in range(i):
                    if not col_valid[prev]:
                        continue
                    u = z_orth[:, prev]
                    denom = float(np.dot(u, u))
                    if denom > 1e-12:
                        v = v - (float(np.dot(v, u)) / denom) * u
                if float(np.linalg.norm(v)) <= 1e-10 * max(1.0, v_orig_norm):
                    # Collinear / rank-deficient residual: prevent float64 roundoff amplification.
                    col_valid[i] = False
                    continue
                z_orth[:, i] = _standardize_row(v)

        for i in range(k):
            if method == "sequential" and not col_valid[i]:
                continue
            out_cube[i, t, joint_mask] = _standardize_row(z_orth[:, i])

    out_factors = {
        name: pd.DataFrame(out_cube[i], index=common_dates, columns=common_assets)
        for i, name in enumerate(ordered_names)
    }

    after_corr = factor_correlation_matrix(
        out_factors,
        eligible=eligible,
        method="spearman" if rank_transform else "pearson",
        min_cross_section=min_cross_section,
    )

    return OrthogonalizationResult(
        factors=out_factors,
        method=method,
        order=ordered_names,
        mean_abs_corr_before=_mean_off_diag_abs_corr(before_corr.correlation_matrix),
        mean_abs_corr_after=_mean_off_diag_abs_corr(after_corr.correlation_matrix),
    )


def _greedy_cluster_dedup(
    names: list[str],
    corr_df: pd.DataFrame,
    scores: dict[str, float] | None,
    corr_threshold: float,
) -> ClusterDeduplicationResult:
    """Shared greedy correlation-threshold deduplication used by both cross-section and IC modes."""
    if scores is not None:
        for k_sc, v_sc in scores.items():
            if isinstance(v_sc, (bool, np.bool_)) or not isinstance(
                v_sc, (int, float, np.integer, np.floating)
            ):
                raise TypeError(
                    f"scores[{k_sc!r}] must be a real number, got {type(v_sc).__name__}."
                )
        priority = sorted(
            names,
            key=lambda n: descending_score_key(float(scores.get(n, 0.0)), n),
        )
    else:
        priority = list(names)

    kept: list[str] = []
    dropped: list[str] = []
    mapping: dict[str, tuple[str, float]] = {}

    for cand in priority:
        conflict_parent: str | None = None
        conflict_corr = 0.0
        for parent in kept:
            val = float(corr_df.loc[cand, parent])
            if np.isfinite(val) and abs(val) >= corr_threshold:
                if conflict_parent is None or abs(val) > abs(conflict_corr):
                    conflict_parent = parent
                    conflict_corr = val
        if conflict_parent is not None:
            dropped.append(cand)
            mapping[cand] = (conflict_parent, conflict_corr)
        else:
            kept.append(cand)

    return ClusterDeduplicationResult(
        kept_factors=tuple(kept),
        dropped_factors=tuple(dropped),
        redundant_mapping=mapping,
        correlation_matrix=corr_df,
        corr_threshold=corr_threshold,
    )


def cluster_deduplicate(
    factors: dict[str, pd.DataFrame] | pd.DataFrame,
    *,
    scores: dict[str, float] | None = None,
    corr_threshold: float = 0.70,
    eligible: pd.DataFrame | None = None,
    method: str = "spearman",
    min_cross_section: int = 10,
    mode: Literal["cross_section", "ic_series"] = "cross_section",
    min_periods: int = 5,
) -> ClusterDeduplicationResult:
    """Deterministically deduplicate highly correlated factors by priority score.

    Parameters
    ----------
    mode:
        - ``"cross_section"``: ``factors`` is a dict of wide ``(date x asset)`` panels.
        - ``"ic_series"``: ``factors`` is a ``(date x factor_name)`` DataFrame of IC series.
    """
    corr_threshold = validate_float(
        corr_threshold, "corr_threshold", min_exclusive=0.0, max_inclusive=1.0
    )
    if mode == "cross_section":
        if not isinstance(factors, dict):
            raise TypeError("mode='cross_section' expects factors as dict[str, pd.DataFrame].")
        corr_res = factor_correlation_matrix(
            factors,
            eligible=eligible,
            method=method,
            corr_threshold=corr_threshold,
            min_cross_section=min_cross_section,
        )
        return _greedy_cluster_dedup(
            list(factors.keys()), corr_res.correlation_matrix, scores, corr_threshold
        )
    if mode == "ic_series":
        if not isinstance(factors, pd.DataFrame):
            raise TypeError("mode='ic_series' expects factors as a DataFrame of IC series.")
        if method not in ("spearman", "pearson"):
            raise ValueError(f"method must be 'spearman' or 'pearson', got {method!r}")
        v_min = validate_int(min_periods, "min_periods", min_value=2)
        factors = validate_and_sort_time_series(factors, "factors")
        names = list(factors.columns)
        if not names:
            return ClusterDeduplicationResult((), (), {}, pd.DataFrame(), corr_threshold)
        ic_vals = factors.to_numpy(dtype=np.float64, copy=False)
        k_ic = len(names)
        mat_ic = np.full((k_ic, k_ic), np.nan, dtype=np.float64)
        np.fill_diagonal(mat_ic, 1.0)
        for i in range(k_ic):
            xi_all = ic_vals[:, i]
            fi = np.isfinite(xi_all)
            for j in range(i + 1, k_ic):
                xj_all = ic_vals[:, j]
                m = fi & np.isfinite(xj_all)
                if int(m.sum()) < v_min:
                    continue
                xi = xi_all[m]
                xj = xj_all[m]
                if method == "spearman":
                    r = spearman_1d(xi, xj)
                else:
                    if is_constant_1d(xi) or is_constant_1d(xj):
                        r = math.nan
                    else:
                        dx = xi - float(xi.mean())
                        dy = xj - float(xj.mean())
                        den = math.sqrt(float(np.dot(dx, dx) * np.dot(dy, dy)))
                        r = float(np.clip(np.dot(dx, dy) / den, -1.0, 1.0)) if den > 0.0 else math.nan
                if math.isfinite(r):
                    mat_ic[i, j] = r
                    mat_ic[j, i] = r
        corr_df = pd.DataFrame(mat_ic, index=names, columns=names)
        return _greedy_cluster_dedup(names, corr_df, scores, corr_threshold)
    raise ValueError(f"mode must be 'cross_section' or 'ic_series', got {mode!r}.")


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
    returns_a = validate_and_sort_time_series(returns_a, "returns_a")
    if returns_b is not None:
        returns_b = validate_and_sort_time_series(returns_b, "returns_b")
    if market_returns is not None:
        market_returns = validate_and_sort_time_series(market_returns, "market_returns")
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
        if x.size < 2 or is_constant_1d(x) or is_constant_1d(y):
            return math.nan
        dx = x - float(np.mean(x))
        dy = y - float(np.mean(y))
        den = math.sqrt(float(np.dot(dx, dx) * np.dot(dy, dy)))
        return float(np.clip(np.dot(dx, dy) / den, -1.0, 1.0)) if den > 0.0 else math.nan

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


def cluster_capped_weights(
    factor_weights: dict[str, float],
    cluster_map: dict[str, str],
    *,
    max_cluster_weight: float = 0.35,
) -> ClusterWeightResult:
    """Project non-negative factor weights onto the simplex with hard cluster caps.

    .. deprecated:: 1.1.0
        Moved to ``alpha_governor.allocator.weights.cluster_capped_weights``.
    """
    warnings.warn(
        "factor_evaluation.orthogonality.cluster_capped_weights is deprecated and will be "
        "removed in a future release; use alpha_governor.allocator.weights.cluster_capped_weights.",
        DeprecationWarning,
        stacklevel=2,
    )
    if not factor_weights:
        raise ValueError("factor_weights must be non-empty")
    max_cluster_weight = validate_float(
        max_cluster_weight, "max_cluster_weight", min_exclusive=0.0, max_inclusive=1.0
    )

    missing = [f for f in factor_weights if f not in cluster_map]
    if missing:
        raise ValueError(f"Factors missing from cluster_map: {missing}")

    raw: dict[str, float] = {}
    for k, v in factor_weights.items():
        if isinstance(v, (bool, np.bool_)) or not isinstance(
            v, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"factor_weights[{k!r}] must be a real number, got {type(v).__name__}.")
        fv = float(v)
        if not np.isfinite(fv) or fv < 0.0:
            raise ValueError(f"factor_weights[{k!r}] must be finite and non-negative, got {v!r}")
        raw[k] = fv
    total = sum(raw.values())
    if total <= 1e-12:
        n = len(raw)
        raw = dict.fromkeys(raw, 1.0 / n)
    else:
        raw = {k: v / total for k, v in raw.items()}

    clusters: dict[str, list[str]] = {}
    for f, c in cluster_map.items():
        if f in raw:
            clusters.setdefault(c, []).append(f)

    n_clusters = len(clusters)
    if n_clusters * max_cluster_weight < 1.0 - 1e-9:
        raise ValueError(
            f"Infeasible cap: {n_clusters} clusters * max_cluster_weight="
            f"{max_cluster_weight:.4f} < 1.0"
        )

    c_weights = {c: sum(raw[f] for f in members) for c, members in clusters.items()}
    capped: set[str] = set()

    for _ in range(n_clusters + 2):
        over = [
            c for c, w in c_weights.items() if c not in capped and w > max_cluster_weight + 1e-12
        ]
        if not over:
            break
        for c in over:
            capped.add(c)
            c_weights[c] = max_cluster_weight
        remaining_budget = 1.0 - sum(c_weights[c] for c in capped)
        uncapped = [c for c in c_weights if c not in capped]
        uncapped_sum = sum(c_weights[c] for c in uncapped)
        if uncapped_sum > 1e-12:
            for c in uncapped:
                c_weights[c] = c_weights[c] / uncapped_sum * remaining_budget
        elif uncapped:
            for c in uncapped:
                c_weights[c] = remaining_budget / len(uncapped)

    out_weights: dict[str, float] = {}
    for c, members in clusters.items():
        member_sum = sum(raw[f] for f in members)
        if member_sum > 1e-12:
            for f in members:
                out_weights[f] = c_weights[c] * (raw[f] / member_sum)
        else:
            for f in members:
                out_weights[f] = c_weights[c] / len(members)

    return ClusterWeightResult(
        factor_weights=out_weights,
        cluster_weights=c_weights,
        capped_clusters=tuple(sorted(capped)),
        max_cluster_weight=max_cluster_weight,
    )


__all__ = [
    "ClusterDeduplicationResult",
    "ClusterWeightResult",
    "CrossSectionalCorrelationResult",
    "OrthogonalizationResult",
    "cluster_capped_weights",
    "cluster_deduplicate",
    "factor_correlation_matrix",
    "orthogonalize_factors",
    "tail_crash_correlation",
]
