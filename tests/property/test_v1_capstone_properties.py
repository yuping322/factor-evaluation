"""Hypothesis property-based fuzz tests for v1.0 capstone modules."""

from __future__ import annotations

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

import factor_evaluation as fe


@settings(max_examples=25, deadline=None)
@given(
    n_factors=st.integers(min_value=3, max_value=8),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_property_cluster_capped_weights_invariants(n_factors: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    names = [f"f{i}" for i in range(n_factors)]
    weights = {n: float(rng.uniform(0.0, 5.0)) for n in names}
    n_clusters = min(n_factors, 3)
    cluster_map = {n: f"c{i % n_clusters}" for i, n in enumerate(names)}
    cap = max(0.35, 1.0 / n_clusters + 0.05)

    res = fe.cluster_capped_weights(weights, cluster_map, max_cluster_weight=cap)
    total = sum(res.factor_weights.values())
    assert abs(total - 1.0) < 1e-8
    assert all(w >= -1e-12 for w in res.factor_weights.values())
    assert all(cw <= cap + 1e-8 for cw in res.cluster_weights.values())


@settings(max_examples=20, deadline=None)
@given(
    n_dates=st.integers(min_value=15, max_value=40),
    n_cols=st.integers(min_value=3, max_value=6),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_property_shrunk_ir_weights_simplex_and_causality(
    n_dates: int, n_cols: int, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    cols = [f"s{i}" for i in range(n_cols)]
    ic = pd.DataFrame(rng.normal(0.02, 0.05, (n_dates, n_cols)), index=dates, columns=cols)
    min_w = 0.05
    max_w = max(0.40, 1.0 / n_cols + 0.10)

    w1 = fe.shrunk_ir_weights(ic, lag=1, min_weight=min_w, max_weight=max_w)
    row_sums = w1.sum(axis=1).to_numpy(dtype=np.float64)
    assert np.allclose(row_sums, 1.0, atol=1e-6)
    assert (w1.to_numpy(dtype=np.float64) >= min_w - 1e-6).all()
    assert (w1.to_numpy(dtype=np.float64) <= max_w + 1e-6).all()

    # Future perturbation invariance
    ic_mod = ic.copy()
    ic_mod.iloc[-3:] = 99.0
    w2 = fe.shrunk_ir_weights(ic_mod, lag=1, min_weight=min_w, max_weight=max_w)
    pd.testing.assert_frame_equal(w1.iloc[:-3], w2.iloc[:-3])


@settings(max_examples=15, deadline=None)
@given(
    n_obs=st.integers(min_value=40, max_value=120),
    num_trials=st.integers(min_value=1, max_value=200),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_property_dsr_bounded_and_monotone_in_trials(
    n_obs: int, num_trials: int, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0005, 0.01, n_obs)
    r1 = fe.deflated_sharpe_ratio(ret, num_trials=1)
    rn = fe.deflated_sharpe_ratio(ret, num_trials=num_trials)
    assert 0.0 <= r1.dsr_probability <= 1.0
    assert 0.0 <= rn.dsr_probability <= 1.0
    # More trials cannot increase DSR probability
    assert rn.dsr_probability <= r1.dsr_probability + 1e-12
