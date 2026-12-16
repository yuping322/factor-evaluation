"""Unit and stress tests for rebalance settlement conservation tolerance."""

from __future__ import annotations

import numpy as np

from factor_evaluation._settlement import CONSERVATION_RTOL, solve_rebalance


def test_solve_rebalance_asymmetric_stress_conservation() -> None:
    """Bisection must converge well inside CONSERVATION_RTOL across many multi-asset rebalances."""
    rng = np.random.default_rng(20261216)
    n_assets = 300
    buy_rate = 5.0 / 10000.0
    sell_rate = 15.0 / 10000.0

    for _ in range(500):
        # Random 60-stock equal-weight pre-trade holdings drifted by realistic daily returns
        pre_idx = rng.choice(n_assets, size=60, replace=False)
        tgt_idx = rng.choice(n_assets, size=60, replace=False)
        nav_scale = float(rng.uniform(0.7, 1.8))

        a_pre = np.zeros(n_assets, dtype=np.float64)
        drifted = rng.uniform(0.92, 1.08, size=60)
        a_pre[pre_idx] = nav_scale * drifted / drifted.sum()

        target_w = np.zeros(n_assets, dtype=np.float64)
        target_w[tgt_idx] = 1.0 / 60.0

        res = solve_rebalance(a_pre, 0.0, target_w, buy_rate, sell_rate)
        v_total = float(a_pre.sum())
        eq_res = abs(res.post_value_total + res.fee - v_total)
        asset_res = abs((float(res.post_values.sum()) + res.cash_after) - (v_total - res.fee))
        assert eq_res <= CONSERVATION_RTOL * v_total
        assert asset_res <= CONSERVATION_RTOL * v_total
        assert eq_res < 1e-13 * v_total
