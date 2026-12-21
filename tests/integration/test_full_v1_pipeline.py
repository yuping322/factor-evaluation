"""End-to-end integration test chaining every v1.0 factor-evaluation module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import factor_evaluation as fe


def test_end_to_end_v1_factor_pipeline() -> None:
    """Chain admission -> orthogonality -> attribution -> overfit/governance."""
    rng = np.random.default_rng(2026)
    dates = pd.bdate_range("2019-01-01", periods=320)
    assets = [f"STK_{i:03d}" for i in range(40)]

    # Latent persistent alpha + size style
    size_arr = rng.standard_normal((len(dates), len(assets)))
    alpha1 = np.zeros((len(dates), len(assets)))
    alpha2 = np.zeros((len(dates), len(assets)))
    for t in range(1, len(dates)):
        alpha1[t] = 0.94 * alpha1[t - 1] + rng.standard_normal(len(assets))
        alpha2[t] = 0.92 * alpha2[t - 1] + rng.standard_normal(len(assets))

    daily_ret = (
        0.0020 * alpha1
        + 0.0018 * alpha2
        + 0.0010 * size_arr
        + rng.normal(0.0, 0.015, (len(dates), len(assets)))
    )
    close = pd.DataFrame(100.0 * np.cumprod(1.0 + daily_ret, axis=0), index=dates, columns=assets)
    ret_df = close.pct_change().fillna(0.0)
    activity = pd.DataFrame(
        np.exp(rng.normal(0.0, 0.3, (len(dates), len(assets)))), index=dates, columns=assets
    )
    elig = pd.DataFrame(True, index=dates, columns=assets)

    f1 = pd.DataFrame(alpha1, index=dates, columns=assets)
    f2 = pd.DataFrame(alpha2, index=dates, columns=assets)
    f_dup = pd.DataFrame(
        0.95 * alpha1 + 0.05 * rng.standard_normal(alpha1.shape), index=dates, columns=assets
    )
    size_df = pd.DataFrame(size_arr, index=dates, columns=assets)

    # 1. Admission funnel
    adm1 = fe.audit_factor_admission("alpha1", f1, close, eligible=elig, min_icir=0.45, direction=1)
    assert adm1.admitted is True and adm1.route == "MAIN_POOL"
    adm_dup = fe.audit_factor_admission(
        "dup1", f_dup, close, eligible=elig, existing_library={"alpha1": f1}, max_library_corr=0.75
    )
    assert adm_dup.admitted is False and adm_dup.route == "REJECT"

    # 2. Orthogonalization & cluster-capped weights
    orth = fe.orthogonalize_factors({"alpha1": f1, "alpha2": f2}, eligible=elig, method="symmetric")
    assert orth.mean_abs_corr_after < 0.05
    with pytest.warns(DeprecationWarning, match="alpha_governor.allocator.weights"):
        cw = fe.cluster_capped_weights(
            {"alpha1": 0.7, "alpha2": 0.3},
            {"alpha1": "MICRO", "alpha2": "FLOW"},
            max_cluster_weight=0.60,
        )
    assert abs(sum(cw.factor_weights.values()) - 1.0) < 1e-9
    assert cw.cluster_weights["MICRO"] <= 0.60 + 1e-9

    # 3. Pure alpha attribution & crowding
    composite = (
        cw.factor_weights["alpha1"] * orth.factors["alpha1"]
        + cw.factor_weights["alpha2"] * orth.factors["alpha2"]
    )
    fwd20 = close.shift(-20) / close - 1.0
    pfr = fe.pure_factor_returns(
        composite.iloc[::20],
        fwd20.iloc[::20],
        style_exposures={"size": size_df.iloc[::20]},
        eligible=elig.iloc[::20],
        periods_per_year=12,
    )
    assert pfr.pure_t_stat > 2.0

    crowd = fe.factor_crowding_metrics(
        composite, activity=activity, returns=ret_df, eligible=elig, z_window=60
    )
    assert 0.0 <= crowd.crowded_fraction <= 1.0

    # 4. Causal governance + DSR + Bootstrap
    ic_df = pd.DataFrame(
        {
            "alpha1": f1.iloc[::20].rank(axis=1).corrwith(fwd20.iloc[::20].rank(axis=1), axis=1),
            "alpha2": f2.iloc[::20].rank(axis=1).corrwith(fwd20.iloc[::20].rank(axis=1), axis=1),
        }
    ).fillna(0.0)
    with pytest.warns(DeprecationWarning, match="alpha_governor.allocator.weights"):
        w_gov = fe.shrunk_ir_weights(ic_df, lag=1, min_weight=0.2, max_weight=0.8)
    assert np.allclose(w_gov.sum(axis=1).to_numpy(), 1.0, atol=1e-9)

    strat_ret = pd.Series(rng.normal(0.0028, 0.008, len(dates)), index=dates)
    dsr = fe.deflated_sharpe_ratio(strat_ret, num_trials=10)
    assert dsr.passes_red_line is True
    boot = fe.block_bootstrap_stress(strat_ret, block_length=20, n_paths=100, seed=7)
    assert boot.prob_positive_sharpe > 0.90
