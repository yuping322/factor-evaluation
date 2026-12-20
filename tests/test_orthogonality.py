"""Unit tests for cross-sectional factor correlation, orthogonalization, and cluster caps."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import factor_evaluation as fe


def _make_correlated_factors(seed: int = 7) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=60)
    assets = [f"A{i:03d}" for i in range(40)]

    base = rng.standard_normal((len(dates), len(assets)))
    f1 = pd.DataFrame(base, index=dates, columns=assets)
    f2 = pd.DataFrame(
        0.92 * base + 0.39 * rng.standard_normal((len(dates), len(assets))),
        index=dates,
        columns=assets,
    )
    f3 = pd.DataFrame(rng.standard_normal((len(dates), len(assets))), index=dates, columns=assets)
    eligible = pd.DataFrame(True, index=dates, columns=assets)
    return {"f1": f1, "f2": f2, "f3": f3}, eligible


def test_factor_correlation_and_deduplication() -> None:
    factors, eligible = _make_correlated_factors()
    corr_res = fe.factor_correlation_matrix(factors, eligible=eligible, corr_threshold=0.70)
    assert corr_res.correlation_matrix.shape == (3, 3)
    assert corr_res.correlation_matrix.loc["f1", "f2"] > 0.85
    assert abs(corr_res.correlation_matrix.loc["f1", "f3"]) < 0.25
    assert len(corr_res.redundant_pairs) == 1
    assert set(corr_res.redundant_pairs[0][:2]) == {"f1", "f2"}

    dedup = fe.cluster_deduplicate(
        factors,
        scores={"f1": 0.9, "f2": 0.5, "f3": 0.7},
        corr_threshold=0.70,
        eligible=eligible,
    )
    assert dedup.kept_factors == ("f1", "f3")
    assert dedup.dropped_factors == ("f2",)
    assert dedup.redundant_mapping["f2"][0] == "f1"


def test_symmetric_and_sequential_orthogonalization() -> None:
    factors, eligible = _make_correlated_factors(seed=11)

    sym = fe.orthogonalize_factors(factors, eligible=eligible, method="symmetric")
    assert sym.mean_abs_corr_before > 0.25
    assert sym.mean_abs_corr_after < 0.05

    seq = fe.orthogonalize_factors(
        factors,
        eligible=eligible,
        method="sequential",
        order=["f1", "f2", "f3"],
    )
    assert seq.mean_abs_corr_after < 0.05
    # Verify causality: changing future dates does not alter earlier dates
    factors_mod = {k: v.copy() for k, v in factors.items()}
    factors_mod["f1"].iloc[-10:] += 50.0
    sym_mod = fe.orthogonalize_factors(factors_mod, eligible=eligible, method="symmetric")
    pd.testing.assert_frame_equal(sym.factors["f1"].iloc[:-10], sym_mod.factors["f1"].iloc[:-10])


def test_cluster_capped_weights() -> None:
    weights = {"a1": 0.40, "a2": 0.20, "b1": 0.20, "c1": 0.20}
    clusters = {"a1": "vol", "a2": "vol", "b1": "mom", "c1": "val"}
    res = fe.cluster_capped_weights(weights, clusters, max_cluster_weight=0.35)
    assert pytest.approx(sum(res.factor_weights.values()), abs=1e-9) == 1.0
    assert res.cluster_weights["vol"] <= 0.35 + 1e-9
    assert "vol" in res.capped_clusters
    # Intra-cluster ratio preserved (a1 : a2 == 2 : 1)
    assert pytest.approx(res.factor_weights["a1"] / res.factor_weights["a2"], rel=1e-6) == 2.0

    with pytest.raises(ValueError, match="Infeasible"):
        fe.cluster_capped_weights(weights, clusters, max_cluster_weight=0.20)
