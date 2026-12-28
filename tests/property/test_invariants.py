"""Property-based tests for invariants, causality (R01), and accounting conservation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_evaluation import evaluate, factor_portfolios
from factor_evaluation._settlement import solve_rebalance

hypothesis = pytest.importorskip("hypothesis")
st = pytest.importorskip("hypothesis.strategies")
given = hypothesis.given
settings = hypothesis.settings


@settings(max_examples=25, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    n_days=st.integers(min_value=5, max_value=12),
    n_syms=st.integers(min_value=6, max_value=15),
    groups=st.integers(min_value=2, max_value=5),
)
def test_evaluate_column_permutation_and_input_immutability(seed, n_days, n_syms, groups):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2024-01-02", periods=n_days, name="date")
    syms = pd.Index([f"S{i:02d}" for i in range(n_syms)], name="symbol")

    # Include ties and occasional NaNs
    raw_f = np.round(rng.normal(size=(n_days, n_syms)), 1)
    raw_f[rng.random((n_days, n_syms)) < 0.1] = np.nan
    raw_y = rng.normal(scale=0.03, size=(n_days, n_syms)).clip(-0.5, 0.5)
    raw_y[rng.random((n_days, n_syms)) < 0.1] = np.nan
    raw_e = rng.random((n_days, n_syms)) > 0.15

    f_df = pd.DataFrame(raw_f, index=days, columns=syms)
    y_df = pd.DataFrame(raw_y, index=days, columns=syms)
    e_df = pd.DataFrame(raw_e, index=days, columns=syms)

    f_orig, y_orig, e_orig = f_df.copy(deep=True), y_df.copy(deep=True), e_df.copy(deep=True)
    perm = list(rng.permutation(syms))

    res1 = evaluate(
        f_df,
        forward_returns=y_df,
        eligible=e_df,
        entry_shift=0,
        horizon=1,
        method="rank",
        min_observations=4,
        min_dates=2,
        groups=groups,
        nw_lags=0,
    )
    res2 = evaluate(
        f_df[perm],
        forward_returns=y_df[perm],
        eligible=e_df[perm],
        entry_shift=0,
        horizon=1,
        method="rank",
        min_observations=4,
        min_dates=2,
        groups=groups,
        nw_lags=0,
    )

    pd.testing.assert_frame_equal(f_df, f_orig)
    pd.testing.assert_frame_equal(y_df, y_orig)
    pd.testing.assert_frame_equal(e_df, e_orig)
    pd.testing.assert_frame_equal(res1.daily, res2.daily, atol=1e-12, rtol=1e-9)
    pd.testing.assert_frame_equal(res1.by_group, res2.by_group, atol=1e-12, rtol=1e-9)


@settings(max_examples=25, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    n_syms=st.integers(min_value=6, max_value=12),
    buy_bps=st.floats(min_value=0.0, max_value=200.0, allow_nan=False, allow_infinity=False),
    sell_bps=st.floats(min_value=0.0, max_value=200.0, allow_nan=False, allow_infinity=False),
)
def test_r01_causality_and_accounting_conservation(seed, n_syms, buy_bps, sell_bps):
    rng = np.random.default_rng(seed)
    n_days = 10
    days = pd.bdate_range("2024-01-02", periods=n_days, name="date")
    syms = pd.Index([f"S{i:02d}" for i in range(n_syms)], name="symbol")

    f_df = pd.DataFrame(rng.normal(size=(n_days, n_syms)), index=days, columns=syms)
    r_df = pd.DataFrame(
        rng.normal(scale=0.02, size=(n_days, n_syms)).clip(-0.4, 0.4),
        index=days,
        columns=syms,
    )
    e_df = pd.DataFrame(True, index=days, columns=syms)
    bench = pd.Series(rng.normal(scale=0.01, size=n_days).clip(-0.3, 0.3), index=days)

    # Perturb everything strictly after cutoff day 5
    cutoff = days[5]
    f_mut = f_df.copy()
    r_mut = r_df.copy()
    e_mut = e_df.copy()
    f_mut.iloc[6:] = rng.normal(size=(4, n_syms))
    r_mut.iloc[6:] = rng.normal(scale=0.05, size=(4, n_syms)).clip(-0.4, 0.4)
    e_mut.iloc[6:] = False

    popts = {
        "decision_dates": days[:8:2],
        "entry_shift": 1,
        "groups": 3,
        "min_members": 1,
        "direction": "high",
        "benchmark_returns": bench,
        "buy_cost_bps": buy_bps,
        "sell_cost_bps": sell_bps,
    }
    p1 = factor_portfolios(f_df, asset_returns=r_df, eligible=e_df, **popts)
    p2 = factor_portfolios(f_mut, asset_returns=r_mut, eligible=e_mut, **popts)

    # All settled rows on or before cutoff MUST be bit-for-bit identical
    g1_pre = p1.groups.loc[p1.groups.index.get_level_values("date") <= cutoff]
    g2_pre = p2.groups.loc[p2.groups.index.get_level_values("date") <= cutoff]
    pd.testing.assert_frame_equal(g1_pre, g2_pre)

    # Verify conservation equations across all days in p1
    for (_, _), row in p1.groups.iterrows():
        np.testing.assert_allclose(
            row["gross_return"] - row["net_return"],
            row["fee"] / row["start_value"],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            row["net_nav"],
            row["pre_trade_value"] - row["fee"],
            atol=1e-12,
        )


@settings(max_examples=40, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    n=st.integers(min_value=2, max_value=20),
    buy_rate=st.floats(min_value=0.0, max_value=0.05, allow_nan=False, allow_infinity=False),
    sell_rate=st.floats(min_value=0.0, max_value=0.05, allow_nan=False, allow_infinity=False),
    to_cash=st.booleans(),
)
def test_settlement_solver_exact_conservation(seed, n, buy_rate, sell_rate, to_cash):
    rng = np.random.default_rng(seed)
    a_pre = rng.uniform(0.0, 1.0, size=n)
    cash_before = float(rng.uniform(0.0, 0.5))
    v_total = cash_before + float(a_pre.sum())
    if to_cash:
        w = np.zeros(n, dtype=np.float64)
    else:
        mask = rng.random(n) > 0.4
        if not mask.any():
            mask[0] = True
        w = np.zeros(n, dtype=np.float64)
        w[mask] = 1.0 / mask.sum()

    res = solve_rebalance(a_pre, cash_before, w, buy_rate, sell_rate)
    tol = 1e-12 * v_total
    assert abs(res.fee - (buy_rate * res.buy_value + sell_rate * res.sell_value)) <= tol
    assert abs(res.cash_after - (cash_before + res.sell_value - res.buy_value - res.fee)) <= tol
    assert abs((float(res.post_values.sum()) + res.cash_after) - (v_total - res.fee)) <= tol
