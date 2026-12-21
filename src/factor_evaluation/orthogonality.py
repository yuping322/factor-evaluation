"""Cross-sectional factor correlation, orthogonalization, and cluster-capped weighting.

Pure NumPy/Pandas implementation with zero SciPy dependencies and 100% determinism.
All cross-sectional operations operate strictly date-by-date (zero lookahead).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from factor_evaluation._validate import validate_float, validate_int, validate_unique_axes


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

    for name, df in factors.items():
        validate_unique_axes(df, f"factors[{name!r}]")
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
        elig_arr = (
            eligible.reindex(index=common_dates, columns=common_assets, fill_value=False)
            .astype(bool)
            .to_numpy(dtype=bool, copy=False)
        )
    else:
        elig_arr = np.ones((len(common_dates), len(common_assets)), dtype=bool)

    return names, common_dates, common_assets, arrays, elig_arr


def _rank_row(x: np.ndarray) -> np.ndarray:
    """Compute average-tie ranks for a 1-D finite float array."""
    n = x.size
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _standardize_row(x: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-std standardization with safe constant-vector handling."""
    mean = float(np.mean(x))
    xc = x - mean
    std = float(np.std(xc, ddof=0))
    if std <= 1e-12:
        return np.zeros_like(xc)
    return xc / std


def factor_correlation_matrix(
    factors: dict[str, pd.DataFrame],
    *,
    eligible: pd.DataFrame | None = None,
    method: str = "spearman",
    corr_threshold: float = 0.70,
    min_cross_section: int = 10,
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
            pair_ok = np.outer(valid_row, valid_row)
            np.fill_diagonal(pair_ok, True)
            np.fill_diagonal(c_mat, 1.0)
            corr_sum += np.where(pair_ok, c_mat, 0.0)
            corr_cnt += pair_ok.astype(np.int64)
            if int(np.sum(valid_row)) >= 2:
                valid_dates += 1
            continue

        date_used = False
        for i in range(k):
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
    return float(np.mean(finite)) if finite.size > 0 else 0.0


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

    Parameters
    ----------
    factors:
        Mapping of factor name -> DataFrame(index=dates, columns=assets).
    eligible:
        Optional boolean eligibility mask.
    method:
        ``"symmetric"`` (Löwdin symmetric orthogonalization, order-invariant) or
        ``"sequential"`` (Gram-Schmidt residualization in ``order``).
    order:
        Factor ordering used when ``method == "sequential"``.
    rank_transform:
        If True, cross-sectionally rank-standardize factors before orthogonalizing.
    min_cross_section:
        Minimum jointly valid assets required to orthogonalize a date.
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
        if m < max(min_cross_section, k + 2):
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
            inv_sqrt = np.where(eigvals > 1e-8, 1.0 / np.sqrt(np.maximum(eigvals, 1e-8)), 0.0)
            transform = eigvecs @ np.diag(inv_sqrt) @ eigvecs.T
            z_orth = z @ transform
        else:
            # Sequential Gram-Schmidt with intercept already removed (columns zero-mean)
            z_orth = np.zeros_like(z)
            for i in range(k):
                v = z[:, i].copy()
                for prev in range(i):
                    u = z_orth[:, prev]
                    denom = float(np.dot(u, u))
                    if denom > 1e-12:
                        v = v - (float(np.dot(v, u)) / denom) * u
                z_orth[:, i] = _standardize_row(v)

        for i in range(k):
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


def cluster_deduplicate(
    factors: dict[str, pd.DataFrame],
    *,
    scores: dict[str, float] | None = None,
    corr_threshold: float = 0.70,
    eligible: pd.DataFrame | None = None,
    method: str = "spearman",
    min_cross_section: int = 10,
) -> ClusterDeduplicationResult:
    """Deterministically deduplicate highly correlated factors by priority score.

    Factors are ranked in descending order of ``scores`` (ties broken lexicographically
    by name for 100% determinism). A candidate is dropped if its absolute cross-sectional
    correlation with any already-kept factor is ``>= corr_threshold``.
    """
    corr_res = factor_correlation_matrix(
        factors,
        eligible=eligible,
        method=method,
        corr_threshold=corr_threshold,
        min_cross_section=min_cross_section,
    )
    corr_df = corr_res.correlation_matrix
    names = list(factors.keys())

    if scores is not None:
        def _score_key(n: str) -> tuple[float, str]:
            val = float(scores.get(n, 0.0))
            return (-val if np.isfinite(val) else float('inf'), n)
        priority = sorted(names, key=_score_key)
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


def cluster_capped_weights(
    factor_weights: dict[str, float],
    cluster_map: dict[str, str],
    *,
    max_cluster_weight: float = 0.35,
) -> ClusterWeightResult:
    """Project non-negative factor weights onto the simplex with hard cluster caps.

    Preserves relative weights within each cluster and iteratively redistributes
    excess weight from capped clusters to uncapped clusters until convergence.
    """
    if not factor_weights:
        raise ValueError("factor_weights must be non-empty")
    max_cluster_weight = validate_float(max_cluster_weight, "max_cluster_weight", min_exclusive=0.0, max_inclusive=1.0)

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
        over = [c for c, w in c_weights.items() if c not in capped and w > max_cluster_weight + 1e-12]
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

    # Distribute each cluster's weight back to its member factors proportionally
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
]
