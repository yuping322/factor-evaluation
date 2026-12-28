"""Hypothesis property-based fuzz tests for v1.0 capstone modules."""

from __future__ import annotations

import numpy as np
import pytest

import factor_evaluation as fe

hypothesis = pytest.importorskip("hypothesis")
st = pytest.importorskip("hypothesis.strategies")
given = hypothesis.given
settings = hypothesis.settings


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
