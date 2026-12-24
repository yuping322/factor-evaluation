"""Unit tests for cross-sectional factor correlation, orthogonalization, and cluster caps."""

from __future__ import annotations

import numpy as np
import pandas as pd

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

