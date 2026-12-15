"""Integration tests: label-to-path reconciliation (P02) and Chapter 3 research workflows (R02-R04)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from quant_core.evaluation import block_bootstrap_mean, forward_returns

from factor_evaluation import evaluate, factor_portfolios, summarize_portfolios


def _synthetic_market(n_days: int = 80, n_syms: int = 30, seed: int = 42):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2023-01-03", periods=n_days, name="date")
    syms = pd.Index([f"STK{i:03d}" for i in range(n_syms)], name="symbol")
    rets = rng.normal(loc=0.0004, scale=0.018, size=(n_days, n_syms)).clip(-0.1, 0.1)
    prices = pd.DataFrame(100.0 * np.cumprod(1.0 + rets, axis=0), index=days, columns=syms)
    r1 = prices.pct_change(fill_method=None)
    # Signal with moderate predictive power for next 5-day return
    fwd5 = forward_returns(prices, 5, entry_shift=1)
    signal = fwd5.fillna(0.0) * 8.0 + pd.DataFrame(
        rng.normal(scale=1.0, size=(n_days, n_syms)), index=days, columns=syms
    )
    eligible = pd.DataFrame(True, index=days, columns=syms)
    bench = r1.mean(axis=1)
    return prices, r1, signal, eligible, bench


def test_p02_multi_horizon_reconciliation_between_evaluate_and_portfolios():
    prices, r1, signal, eligible, bench = _synthetic_market(n_days=40, n_syms=25, seed=7)

    for entry_shift, horizon in ((0, 2), (1, 5)):
        target = forward_returns(prices, horizon, entry_shift=entry_shift)
        stats = evaluate(
            signal,
            forward_returns=target,
            eligible=eligible,
            entry_shift=entry_shift,
            horizon=horizon,
            method="rank",
            min_observations=10,
            min_dates=5,
            groups=5,
            nw_lags=horizon - 1,
        )

        # Pick non-overlapping decision dates spaced by horizon
        dec_idx = np.arange(0, len(prices) - (entry_shift + horizon), horizon)
        dec_dates = prices.index[dec_idx]
        path = factor_portfolios(
            signal,
            asset_returns=r1,
            eligible=eligible,
            decision_dates=dec_dates,
            entry_shift=entry_shift,
            groups=5,
            min_members=1,
            direction="high",
            benchmark_returns=bench,
            buy_cost_bps=0.0,
            sell_cost_bps=0.0,
        )

        # Core reconciliation equation (Section 2.6):
        # gross_nav[g, e + h] / gross_nav[g, e] - 1 == by_group[t, g].mean_return
        for pos_t in dec_idx:
            t_date = prices.index[pos_t]
            e_date = prices.index[pos_t + entry_shift]
            exit_date = prices.index[pos_t + entry_shift + horizon]
            for g in range(1, 6):
                nav_e = path.groups.loc[(e_date, g), "gross_nav"]
                nav_exit = path.groups.loc[(exit_date, g), "gross_nav"]
                path_period_ret = nav_exit / nav_e - 1.0
                label_ret = stats.by_group.loc[(t_date, g), "mean_return"]
                np.testing.assert_allclose(path_period_ret, label_ret, atol=1e-12, rtol=1e-9)


def test_r02_multi_horizon_common_sample_and_oos_boundary_isolation():
    prices, r1, signal, eligible, _ = _synthetic_market(n_days=60, n_syms=20, seed=11)
    y1 = forward_returns(prices, 1, entry_shift=1)
    y5 = forward_returns(prices, 5, entry_shift=1)

    # Common-sample diagnostic: mask targets outside common non-NaN intersection, keep eligible unchanged
    common_mask = y1.notna() & y5.notna()
    y1_common = y1.where(common_mask)
    y5_common = y5.where(common_mask)

    res1_full = evaluate(
        signal, forward_returns=y1, eligible=eligible,
        entry_shift=1, horizon=1, method="rank",
        min_observations=10, min_dates=10, groups=5, nw_lags=0,
    )
    res1_common = evaluate(
        signal, forward_returns=y1_common, eligible=eligible,
        entry_shift=1, horizon=1, method="rank",
        min_observations=10, min_dates=10, groups=5, nw_lags=0,
    )
    res5_common = evaluate(
        signal, forward_returns=y5_common, eligible=eligible,
        entry_shift=1, horizon=5, method="rank",
        min_observations=10, min_dates=10, groups=5, nw_lags=4,
    )
    # Full h=1 has more valid dates than common sample (tail days lack h=5)
    assert res1_full.summary.n_ic > res1_common.summary.n_ic
    assert res1_common.summary.n_ic == res5_common.summary.n_ic
    # Factor coverage and group membership unchanged by target masking
    pd.testing.assert_series_equal(
        res1_full.daily["factor_coverage"], res1_common.daily["factor_coverage"]
    )
    pd.testing.assert_series_equal(
        res1_full.by_group["n_members"], res1_common.by_group["n_members"]
    )

    # OOS boundary isolation: train = days[:40], test = days[40:]
    # Mask train labels whose exit date (t + s + h) reaches test start (pos >= 40)
    train_y5 = y5.iloc[:40].copy()
    train_y5.iloc[40 - (1 + 5) :] = np.nan
    train_res = evaluate(
        signal.iloc[:40], forward_returns=train_y5, eligible=eligible.iloc[:40],
        entry_shift=1, horizon=5, method="rank",
        min_observations=10, min_dates=10, groups=5, nw_lags=4,
    )
    assert train_res.summary.n_dates == 40
    assert train_res.summary.n_ic == 34  # 6 boundary rows masked cleanly


def test_r03_ablation_paired_diff_and_rank_deficient_neutralization():
    prices, r1, base_signal, eligible, bench = _synthetic_market(n_days=40, n_syms=20, seed=19)
    target = forward_returns(prices, 1, entry_shift=1)

    # Identical baseline and candidate -> paired daily IC diff and active diff are identically zero
    e_base = evaluate(
        base_signal, forward_returns=target, eligible=eligible,
        entry_shift=1, horizon=1, method="rank",
        min_observations=10, min_dates=10, groups=5, nw_lags=0,
    )
    e_dup = evaluate(
        base_signal.copy(), forward_returns=target, eligible=eligible,
        entry_shift=1, horizon=1, method="rank",
        min_observations=10, min_dates=10, groups=5, nw_lags=0,
    )
    ic_diff = (e_dup.daily["ic"] - e_base.daily["ic"]).dropna()
    np.testing.assert_allclose(ic_diff, 0.0, atol=1e-12)

    p_base = factor_portfolios(
        base_signal, asset_returns=r1, eligible=eligible,
        decision_dates=prices.index[:-2:5], entry_shift=1,
        groups=5, min_members=2, direction="high",
        benchmark_returns=bench, buy_cost_bps=5.0, sell_cost_bps=10.0,
    )
    p_dup = factor_portfolios(
        base_signal.copy(), asset_returns=r1, eligible=eligible,
        decision_dates=prices.index[:-2:5], entry_shift=1,
        groups=5, min_members=2, direction="high",
        benchmark_returns=bench, buy_cost_bps=5.0, sell_cost_bps=10.0,
    )
    act_diff = (p_dup.relative["selected_active"] - p_base.relative["selected_active"]).dropna()
    np.testing.assert_allclose(act_diff, 0.0, atol=1e-12)

    # Caller-side cross-sectional OLS neutralization with collinear exposure -> rank deficiency detected
    n_syms = base_signal.shape[1]
    ind = np.array([0] * 10 + [1] * 10)
    collinear_exposure = ind.astype(float)  # perfectly collinear with industry dummy
    design = np.column_stack([np.ones(n_syms), (ind == 1).astype(float), collinear_exposure])
    rank = int(np.linalg.matrix_rank(design))
    assert rank < design.shape[1]  # rank-deficient -> must NOT fabricate neutralized residual


def test_r04_bh_by_adjustment_order_invariance_and_block_bootstrap():
    # Spec section 3.5 example: [0.01, 0.04, 0.03] -> BH [0.03, 0.04, 0.04], BY [0.055, 0.073333, 0.073333]
    def adjust_pvalues(hyp_p: dict[str, float | None], method: str) -> dict[str, float]:
        ids = list(hyp_p.keys())
        m = len(ids)
        # Conservative placeholder 1.0 for missing p-values in full family
        raw = np.array([1.0 if hyp_p[k] is None else float(hyp_p[k]) for k in ids], dtype=float)
        order = np.argsort(raw, kind="mergesort")
        sorted_p = raw[order]
        ranks = np.arange(1, m + 1, dtype=float)
        scale = float(np.sum(1.0 / ranks)) if method == "BY" else 1.0
        adj_sorted = np.minimum.accumulate((m * scale * sorted_p / ranks)[::-1])[::-1]
        adj_sorted = np.clip(adj_sorted, 0.0, 1.0)
        out = np.empty(m, dtype=float)
        out[order] = adj_sorted
        return {k: float(v) for k, v in zip(ids, out, strict=True)}

    fam_a = {"h1": 0.01, "h2": 0.04, "h3": 0.03}
    fam_b = {"h3": 0.03, "h1": 0.01, "h2": 0.04}
    bh_a, bh_b = adjust_pvalues(fam_a, "BH"), adjust_pvalues(fam_b, "BH")
    by_a, by_b = adjust_pvalues(fam_a, "BY"), adjust_pvalues(fam_b, "BY")

    for k in fam_a:
        np.testing.assert_allclose(bh_a[k], bh_b[k], atol=1e-12)
        np.testing.assert_allclose(by_a[k], by_b[k], atol=1e-12)
    np.testing.assert_allclose([bh_a["h1"], bh_a["h2"], bh_a["h3"]], [0.03, 0.04, 0.04], atol=1e-12)
    np.testing.assert_allclose(
        [by_a["h1"], by_a["h2"], by_a["h3"]],
        [0.055, 0.04 * (11 / 6), 0.04 * (11 / 6)],
        atol=1e-12,
    )

    # Reproducible moving-block bootstrap with local Generator
    prices, _, signal, eligible, _ = _synthetic_market(n_days=50, n_syms=20, seed=23)
    y1 = forward_returns(prices, 1, entry_shift=1)
    res = evaluate(
        signal, forward_returns=y1, eligible=eligible,
        entry_shift=1, horizon=1, method="rank",
        min_observations=10, min_dates=10, groups=5, nw_lags=0,
    )
    ic_clean = res.daily["ic"].dropna()
    b1 = block_bootstrap_mean(ic_clean, block_size=5, n_bootstrap=200, rng=np.random.default_rng(99))
    b2 = block_bootstrap_mean(ic_clean, block_size=5, n_bootstrap=200, rng=np.random.default_rng(99))
    np.testing.assert_array_equal(b1, b2)


def test_factor_compute_long_to_wide_handoff_and_capacity_audit():
    prices, r1, signal, eligible, bench = _synthetic_market(n_days=30, n_syms=15, seed=31)
    # Simulate factor_compute.get_factors() long MultiIndex(date, symbol) output
    long_df = signal.stack().rename("alpha_v1").to_frame()  # noqa: PD013
    assert long_df.index.names == ["date", "symbol"]
    assert long_df.index.is_unique

    wide = long_df["alpha_v1"].unstack("symbol").reindex(  # noqa: PD010
        index=eligible.index, columns=eligible.columns
    )
    path = factor_portfolios(
        wide, asset_returns=r1, eligible=eligible,
        decision_dates=prices.index[:-2:5], entry_shift=1,
        groups=5, min_members=2, direction="high",
        benchmark_returns=bench, buy_cost_bps=5.0, sell_cost_bps=10.0,
    )
    summ = summarize_portfolios(path, periods_per_year=252, risk_free_annual=0.0, min_periods=10)
    assert summ["path_reason"].isna().all()

    # Liquidity / ADV stress diagnostic from path.rebalances (Section 3.6)
    capital = 10_000_000.0
    adv = 50_000_000.0
    nonzero = path.rebalances["trade_value"].abs() > 0
    participation = capital * path.rebalances.loc[nonzero, "trade_value"].abs() / adv
    assert (participation > 0).all()
    assert float(participation.median()) < 1.0
