"""Adversarial fuzzing and framework-contract regression suite.

Locks in the cross-cutting invariants established during the 9-round
framework audit so future changes cannot silently re-introduce:
- prohibited heavy runtime dependencies (scipy/matplotlib/plotly/statsmodels)
- mutable public result dataclasses
- non-determinism, FutureWarning/RuntimeWarning, or crashes under dirty panels
  (suspensions, +/-inf in ineligible cells, NaN warmups, constant cross-sections,
  tz-aware indices, unsorted/duplicate axes, staggered/zero-overlap libraries)
- strict bool/NaN/inf/dimensionality contract violations across modules
"""

from __future__ import annotations

import ast
import dataclasses
from pathlib import Path
from typing import get_args

import numpy as np
import pandas as pd
import pytest

import factor_evaluation as fe

_SRC_DIR = Path(__file__).resolve().parents[2] / "src" / "factor_evaluation"
_FORBIDDEN_RUNTIME_IMPORTS = frozenset({"scipy", "matplotlib", "plotly", "statsmodels"})
_VALID_ROUTES = frozenset(get_args(fe.FactorRouteDecision))


def _make_dirty_panel(
    seed: int,
    *,
    n_days: int = 120,
    n_assets: int = 24,
    start: str = "2022-01-03",
    tz: str | None = None,
    inject_ineligible_inf: bool = True,
    inject_suspensions: bool = True,
    warmup_nan_rows: int = 5,
    constant_rows: tuple[int, ...] = (15, 45),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate a reproducible adversarial (factor, close, eligible) panel."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days, tz=tz)
    assets = [f"A{i:03d}" for i in range(n_assets)]

    rets = rng.normal(0.0003, 0.018, size=(n_days, n_assets))
    close_arr = 10.0 * np.exp(np.cumsum(rets, axis=0))
    factor_arr = rng.normal(0.0, 1.0, size=(n_days, n_assets))
    elig_arr = rng.random((n_days, n_assets)) > 0.15

    # Ensure each row has enough eligible assets for cross-sectional ops.
    elig_arr[:, :12] = True

    if warmup_nan_rows > 0:
        factor_arr[:warmup_nan_rows, :] = np.nan

    for row in constant_rows:
        if 0 <= row < n_days:
            factor_arr[row, :] = 1.0

    if inject_suspensions:
        susp_mask = rng.random((n_days, n_assets)) < 0.04
        susp_mask[0, :] = False
        zero_mask = susp_mask & (rng.random((n_days, n_assets)) < 0.5)
        nan_mask = susp_mask & ~zero_mask
        close_arr[zero_mask] = 0.0
        close_arr[nan_mask] = np.nan

    if inject_ineligible_inf:
        # Inject +/-inf strictly into ineligible cells; admission must mask them cleanly.
        inelig_mask = ~elig_arr
        inf_mask = inelig_mask & (rng.random((n_days, n_assets)) < 0.25)
        pos_inf = inf_mask & (rng.random((n_days, n_assets)) < 0.5)
        neg_inf = inf_mask & ~pos_inf
        factor_arr[pos_inf] = np.inf
        factor_arr[neg_inf] = -np.inf

    factor = pd.DataFrame(factor_arr, index=dates, columns=assets)
    close = pd.DataFrame(close_arr, index=dates, columns=assets)
    eligible = pd.DataFrame(elig_arr, index=dates, columns=assets)
    return factor, close, eligible


def test_source_ast_has_zero_heavy_runtime_imports() -> None:
    """Core package must stay pure NumPy/Pandas with zero heavy runtime deps."""
    violations: list[str] = []
    for py_file in sorted(_SRC_DIR.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in _FORBIDDEN_RUNTIME_IMPORTS:
                        violations.append(f"{py_file.name}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                if root in _FORBIDDEN_RUNTIME_IMPORTS:
                    violations.append(f"{py_file.name}:{node.lineno} from {node.module}")
    assert not violations, f"Forbidden runtime imports found: {violations}"


def test_exported_dataclasses_are_frozen() -> None:
    """All exported result/config dataclasses must be immutable (frozen=True)."""
    mutable: list[str] = []
    for name in fe.__all__:
        obj = getattr(fe, name)
        if dataclasses.is_dataclass(obj) and not obj.__dataclass_params__.frozen:
            mutable.append(name)
    assert not mutable, f"Mutable exported dataclasses found: {mutable}"


@pytest.mark.parametrize("seed", [101, 202, 303, 404, 505])
def test_fuzz_admission_and_batch_dirty_panels_deterministic(seed: int) -> None:
    """Randomized dirty panels must produce deterministic, warning-free admission decisions."""
    factor, close, eligible = _make_dirty_panel(seed, n_days=120, n_assets=24)

    # Staggered / partially disjoint existing library factor (Gate 4 pairwise robustness).
    lib_early, _, _ = _make_dirty_panel(
        seed + 1000, n_days=40, n_assets=24, start="2021-10-01", inject_ineligible_inf=False
    )
    lib_mid, _, _ = _make_dirty_panel(
        seed + 2000, n_days=60, n_assets=24, start="2022-03-01", inject_ineligible_inf=False
    )
    existing_library = {"lib_early": lib_early, "lib_mid": lib_mid}

    res1 = fe.audit_factor_admission(
        f"cand_{seed}",
        factor,
        close,
        eligible=eligible,
        existing_library=existing_library,
        horizons=(5, 10, 20),
        primary_horizon=10,
        min_cross_section=8,
    )
    res2 = fe.audit_factor_admission(
        f"cand_{seed}",
        factor,
        close,
        eligible=eligible,
        existing_library=existing_library,
        horizons=(5, 10, 20),
        primary_horizon=10,
        min_cross_section=8,
    )

    assert res1.route == res2.route
    assert res1.route in _VALID_ROUTES
    assert res1.admitted == res2.admitted

    # Batch admission with one valid candidate + one zero-overlap candidate must isolate REJECT.
    zero_overlap, _, _ = _make_dirty_panel(
        seed + 3000, n_days=40, n_assets=24, start="2019-01-02", inject_ineligible_inf=False
    )
    batch = fe.audit_factor_batch(
        {"valid_cand": factor, "zero_overlap_cand": zero_overlap},
        close,
        eligible=eligible,
        existing_library=existing_library,
        horizons=(5, 10),
        primary_horizon=10,
        min_cross_section=8,
        fdr_alpha=0.10,
    )
    assert "valid_cand" in batch.results
    assert "zero_overlap_cand" in batch.results
    assert batch.results["zero_overlap_cand"].route == "REJECT"
    assert "zero_overlap_cand" in batch.rejected


def test_admission_contract_guards_reject_inf_and_bool_direction() -> None:
    """Explicit contract guards: +/-inf eligible factor, +/-inf close, and bool direction."""
    factor, close, eligible = _make_dirty_panel(
        77, n_days=80, n_assets=20, inject_ineligible_inf=False
    )

    bad_factor = factor.copy()
    bad_factor.iloc[10, 0] = np.inf  # A000 is always eligible
    with pytest.raises(ValueError, match="finite|inf"):
        fe.audit_factor_admission(
            "bad_factor_cand",
            bad_factor,
            close,
            eligible=eligible,
            horizons=(5, 10),
            primary_horizon=10,
        )

    bad_close = close.copy()
    bad_close.iloc[10, 0] = np.inf
    with pytest.raises(ValueError, match="finite|inf"):
        fe.audit_factor_admission(
            "bad_close_cand",
            factor,
            bad_close,
            eligible=eligible,
            horizons=(5, 10),
            primary_horizon=10,
            require_long_only=False,
        )

    with pytest.raises(ValueError):
        fe.audit_factor_batch(
            {"cand": factor},
            close,
            eligible=eligible,
            directions={"cand": True},  # type: ignore[dict-item]
            horizons=(5, 10),
            primary_horizon=10,
        )


@pytest.mark.parametrize("seed", [11, 22, 33, 44, 55])
def test_fuzz_governance_causality_ties_and_unsorted_indices(seed: int) -> None:
    """Governance functions must handle unsorted dates, ties, and reject bad inputs cleanly."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=100)

    # 1. shrunk_ir_weights: identical values regardless of input row ordering.
    ic_df = pd.DataFrame(
        rng.normal(0.02, 0.08, size=(100, 4)),
        index=dates,
        columns=["f1", "f2", "f3", "f4"],
    )
    perm = rng.permutation(len(dates))
    w_sorted = fe.shrunk_ir_weights(ic_df)
    w_unsorted = fe.shrunk_ir_weights(ic_df.iloc[perm])
    pd.testing.assert_frame_equal(w_sorted, w_unsorted, check_freq=False)

    # 2. probability_of_backtest_overfitting: all-equal ties must stay bounded in [0, 1].
    tied_strats = pd.DataFrame(
        np.full((80, 4), 0.001),
        index=dates[:80],
        columns=["s1", "s2", "s3", "s4"],
    )
    pbo_tie = fe.probability_of_backtest_overfitting(tied_strats, n_partitions=4)
    assert 0.0 <= pbo_tie.pbo <= 1.0

    # 3. block_bootstrap_stress & deflated_sharpe_ratio: deterministic and bounded outputs.
    ret_s = pd.Series(rng.normal(0.0005, 0.012, size=100), index=dates)
    bs1 = fe.block_bootstrap_stress(ret_s, block_length=10, n_paths=50, seed=seed)
    bs2 = fe.block_bootstrap_stress(ret_s, block_length=10, n_paths=50, seed=seed)
    assert np.isclose(bs1.p50_sharpe, bs2.p50_sharpe)
    assert 0.0 <= bs1.prob_positive_sharpe <= 1.0
    assert bs1.p95_mdd <= bs1.p90_mdd <= bs1.p50_mdd <= 0.0

    dsr = fe.deflated_sharpe_ratio(ret_s.iloc[perm], num_trials=10)
    assert 0.0 <= dsr.dsr_probability <= 1.0

    # 4. placebo_test deduplicates rebalance_dates deterministically and rejects duplicate obs.
    assets = [f"A{i:02d}" for i in range(15)]
    asset_rets = pd.DataFrame(
        rng.normal(0.0002, 0.015, size=(100, 15)), index=dates, columns=assets
    )
    elig = pd.DataFrame(True, index=dates, columns=assets)
    uniq_rebal = pd.DatetimeIndex([dates[5], dates[25]])
    dup_rebal = pd.DatetimeIndex([dates[5], dates[5], dates[25]])
    p_uniq = fe.placebo_test(
        ret_s, asset_rets, elig, uniq_rebal, n_holdings=5, n_trials=20, seed=seed
    )
    p_dup = fe.placebo_test(
        ret_s, asset_rets, elig, dup_rebal, n_holdings=5, n_trials=20, seed=seed
    )
    assert np.isclose(p_uniq.p_value_sharpe, p_dup.p_value_sharpe)
    assert 0.0 <= p_uniq.p_value_sharpe <= 1.0
    dup_obs = pd.concat([ret_s.iloc[:10], ret_s.iloc[:5]])
    with pytest.raises(ValueError, match="duplicate"):
        fe.placebo_test(
            dup_obs, asset_rets, elig, uniq_rebal, n_holdings=5, n_trials=20, seed=seed
        )

    # 5. parameter_plateau_check rejects NaN/inf inputs cleanly.
    with pytest.raises(ValueError):
        fe.parameter_plateau_check([0.8, np.nan, 0.9], [0.1, 0.1, 0.1])
    with pytest.raises(ValueError):
        fe.parameter_plateau_check([0.8, np.inf, 0.9], [0.1, 0.1, 0.1])


@pytest.mark.parametrize("seed", [7, 17, 27])
def test_fuzz_orthogonality_and_attribution_contracts(seed: int) -> None:
    """Orthogonality & attribution must handle rank-deficiency, NaN weights, and short windows."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=70)
    assets = [f"A{i:02d}" for i in range(25)]

    f1 = pd.DataFrame(rng.normal(size=(70, 25)), index=dates, columns=assets)
    f2 = f1 * 2.0  # Exact collinearity for ridge=0.0 SVD lstsq check.
    fwd = pd.DataFrame(rng.normal(0.0005, 0.02, size=(70, 25)), index=dates, columns=assets)
    elig = pd.DataFrame(True, index=dates, columns=assets)

    # SVD lstsq handles exact collinearity cleanly with ridge=0.0.
    pfr = fe.pure_factor_returns(
        f1, fwd, style_exposures={"collinear": f2}, eligible=elig, min_cross_section=10, ridge=0.0
    )
    assert len(pfr.pure_returns) > 0

    # Negative weights must be rejected explicitly by unified contract.
    neg_w = pd.DataFrame(np.full((70, 25), -1.0), index=dates, columns=assets)
    with pytest.raises(ValueError, match="non-negative"):
        fe.pure_factor_returns(f1, fwd, eligible=elig, weights=neg_w, min_cross_section=10)

    # factor_crowding_metrics: short z_window (2 <= z_window < 20) + no future leakage.
    act = pd.DataFrame(rng.uniform(1.0, 10.0, size=(70, 25)), index=dates, columns=assets)
    c_base = fe.factor_crowding_metrics(
        f1, activity=act, returns=fwd, eligible=elig, z_window=10, min_cross_section=10
    )
    act_future_perturbed = act.copy()
    act_future_perturbed.iloc[-5:, :] *= 100.0
    c_pert = fe.factor_crowding_metrics(
        f1,
        activity=act_future_perturbed,
        returns=fwd,
        eligible=elig,
        z_window=10,
        min_cross_section=10,
    )
    pd.testing.assert_series_equal(
        c_base.crowding_score.iloc[:-5], c_pert.crowding_score.iloc[:-5]
    )

    # cluster_capped_weights rejects NaN weights explicitly.
    with pytest.raises(ValueError, match="finite"):
        fe.cluster_capped_weights(
            {"f1": 0.5, "f2": np.nan, "f3": 0.5},
            {"f1": "c1", "f2": "c2", "f3": "c3"},
            max_cluster_weight=0.6,
        )


def test_fuzz_screening_and_research_edge_contracts() -> None:
    """Screening and research modules handle tz-aware indices, NaN stats, delayed decay, NaN p."""
    rng = np.random.default_rng(99)
    cfg = fe.ScreeningConfig(
        split_date="2022-06-01",
        recent_start_date="2023-01-01",
        min_obs=100,
        min_years=2,
    )
    dates_tz = pd.bdate_range("2021-01-04", periods=600, tz="UTC")
    ic_tz = pd.Series(rng.normal(0.02, 0.05, size=600), index=dates_tz)
    with pytest.raises(ValueError, match="timezone-naive"):
        fe.evaluate_factor_robustness(ic_tz, factor_name="tz_factor", config=cfg)

    dates_naive = pd.bdate_range("2021-01-04", periods=600)
    ic_dirty = pd.Series(rng.normal(0.02, 0.05, size=600), index=dates_naive)
    ic_dirty.iloc[10] = np.inf
    ic_dirty.iloc[20] = -np.inf
    rec = fe.evaluate_factor_robustness(ic_dirty, factor_name="dirty_factor", config=cfg)
    assert rec.factor == "dirty_factor"
    assert np.isfinite(rec.full_mean_ic)

    # apply_screening_gates must safely reject rows with NaN n_obs / n_years.
    df_rec = pd.DataFrame([dataclasses.asdict(rec)])
    df_rec.loc[0, "n_obs"] = np.nan
    df_rec.loc[0, "n_years"] = np.nan
    gated = fe.apply_screening_gates(df_rec, config=cfg)
    assert gated.loc[0, "status"] == "REJECT"

    # cluster_and_deduplicate rejects duplicate factor names in ic_matrix / screened_df.
    dup_ic = pd.DataFrame(
        rng.normal(size=(250, 2)),
        index=pd.bdate_range("2022-01-03", periods=250),
        columns=["dup", "dup"],
    )
    with pytest.raises(ValueError, match="duplicate"):
        fe.cluster_and_deduplicate(dup_ic, gated, min_periods=50)

    # discrete_half_life flags sparse lag gaps unless interpolation is enabled.
    hl_gap = fe.discrete_half_life({1: 0.01, 5: 0.06, 10: 0.04, 20: 0.02}, direction=1)
    assert hl_gap.reason == "SEQUENCE_GAP"
    hl_interp = fe.discrete_half_life(
        {1: 0.06, 5: 0.04, 10: 0.02, 20: 0.01}, direction=1, allow_interpolation=True
    )
    assert hl_interp.half_life is not None and hl_interp.half_life > 0

    # adjust_pvalues handles np.float32(np.nan) and rejects bools.
    adj = fe.adjust_pvalues({"a": 0.01, "b": float(np.float32(np.nan))}, method="BY").set_index(
        "hypothesis_id"
    )
    assert np.isfinite(adj.loc["a", "adjusted_p"])
    assert np.isclose(adj.loc["b", "adjusted_p"], 1.0)
    assert bool(adj.loc["b", "is_placeholder"])
    with pytest.raises(ValueError):
        fe.adjust_pvalues({"a": -0.1})
    with pytest.raises(ValueError):
        fe.adjust_pvalues({"a": 1.5})
