"""Integration checks for bounded, descriptive diagnostics."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from factor_evaluation import (
    deflated_sharpe_ratio,
    parameter_plateau_check,
    probability_of_backtest_overfitting,
)
from factor_evaluation.diagnostics import diagnose_candidate, diagnose_overfit


def _sample(n=90):
    rng = np.random.default_rng(456)
    days = pd.bdate_range("2024-01-01", periods=n)
    names = [f"S{k:02d}" for k in range(40)]
    factor = pd.DataFrame(rng.standard_normal((n, 40)), index=days, columns=names)
    # An independent daily signal drives only the first return after T+1 entry.
    exposure = np.r_[np.ones(20), -np.ones(20)]
    shock = rng.normal(0.0, 0.001, (n, 40))
    returns = 0.01 * factor.shift(2, fill_value=0.0) * exposure + shock
    prices = 100 * (1 + returns).cumprod()
    return factor, prices, factor.notna()


def _rank_ic(x, y):
    return x.rank(axis=1).corrwith(y.rank(axis=1), axis=1).mean()


def test_each_horizon_has_its_own_maturity_and_nw_lag():
    f, prices, eligible = _sample()
    report = diagnose_candidate(f, prices, eligible, entry_shift=2)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert not {"admitted", "route", "status", "decision"}.intersection(report)
    for h in (5, 10, 20):
        stats = report["horizons"][str(h)]
        forward = (prices.shift(-h - 2) / prices.shift(-2) - 1).iloc[: -h - 2]
        assert stats["n_ic"] == stats["n_dates"] == len(forward)
        assert stats["through"] == forward.index[-1].date().isoformat()
        assert stats["ic_mean"] == pytest.approx(_rank_ic(f.loc[forward.index], forward))
        assert stats["nw_lags"] == h - 1
    assert report["label_audit"]["n_dates"] == 78
    assert report["slices"] == {}


def test_decay_uses_delayed_daily_returns_on_common_calendar():
    f, prices, eligible = _sample()
    eligible.iloc[:, 20:] = False
    report = diagnose_candidate(f, prices, eligible)
    decay = report["half_life"]
    assert decay["period"]["n_dates"] == len(f) - 21
    assert decay["half_life"] == 2 and decay["reason"] is None
    one_day = prices.pct_change(fill_method=None)
    for lag in (1, 2, 10, 20):
        y = one_day.shift(-(1 + lag)).iloc[:-21, :20]
        x = f.iloc[:-21, :20]
        assert decay["ic_by_lag"][str(lag)] == pytest.approx(_rank_ic(x, y))
    assert report["lead_lag"]["best_shift"] == 2
    assert report["placebo"]["observed_score"] == pytest.approx(report["horizons"]["10"]["ic_mean"])
    assert 0 < report["placebo"]["p_value"] <= 1


def test_actual_slices_and_empty_universe_are_retained():
    f, prices, eligible = _sample()
    left = eligible.copy()
    left.iloc[:, 20:] = False
    right = ~left
    right.iloc[8] = False
    parts = {"A": left, "B": right, "empty": ~eligible}
    report = diagnose_candidate(f, prices, eligible, slices=parts)
    summary = report["slices"]
    assert set(summary) == set(parts)
    assert summary["A"]["ic_mean"] > 0 > summary["B"]["ic_mean"]
    assert summary["A"]["n_ic"] == summary["B"]["n_ic"] + 1
    assert summary["A"]["fdr_method"] == "BY"
    assert summary["A"]["adjusted_p"] >= summary["A"]["nw_p"]
    assert summary["B"]["nw_reason"] == "IC_GAP"
    assert summary["empty"]["ic_mean"] is None
    assert summary["empty"]["ic_reason"] == "TOO_FEW_DATES"
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    with pytest.raises(ValueError, match="index"):
        diagnose_candidate(f, prices, eligible, slices={"bad": left.iloc[:-1]})


def test_no_fill_at_suspension_or_beyond_window():
    f, prices, eligible = _sample()
    prices.iloc[25, 0] = np.nan
    prices.iloc[35, 1] = np.nan
    report = diagnose_candidate(f, prices, eligible, horizon=7)
    # Each missing quote affects both an entry and an exit, neither is imputed.
    assert report["label_audit"]["nan_ratio"] == pytest.approx(4 / (82 * 40))
    assert report["horizons"]["7"]["n_dates"] == 82
    assert report["horizons"]["7"]["n_spread"] <= 82
    assert report["label_audit"]["through"] == f.index[-9].date().isoformat()
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_sparse_and_too_short_panels_explain_unavailable_estimates():
    f, prices, eligible = _sample(6)
    report = diagnose_candidate(f * 0, prices, eligible, slices={"all": eligible})
    assert report["sparsity"]["flagged"]
    assert report["sparsity"]["mean_zero_ratio"] == 1
    assert report["half_life"]["half_life"] is None
    assert report["half_life"]["reason"] == "NON_FINITE_IC"
    assert report["lead_lag"]["reason"] == "NO_VALID_SHIFTS"
    assert report["placebo"]["reason"] == "NO_VALID_SHIFTS"
    assert report["label_audit"]["reason"] == "NO_FINITE_LABELS"
    assert report["slices"]["all"]["ic_reason"] == "NO_MATURE_LABELS"
    assert report["horizons"]["5"]["n_dates"] == 0
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_inputs_require_aligned_masks_and_positive_observed_prices():
    f, prices, eligible = _sample()
    with pytest.raises(TypeError, match="boolean"):
        diagnose_candidate(f, prices, eligible, slices={"numeric": f})
    with pytest.raises(ValueError, match="index"):
        diagnose_candidate(f, prices.iloc[:-1], eligible)
    with pytest.raises(ValueError, match="positive"):
        diagnose_candidate(f, prices * 0, eligible)


def _returns():
    return pd.DataFrame(
        np.random.default_rng(7).normal(0.001, 0.01, (62, 3)),
        index=pd.bdate_range("2022-01-01", periods=62),
        columns=["a", "b", "c"],
    )


def test_native_overfit_diagnostics_and_tail_disclosure():
    r = _returns()
    result = diagnose_overfit(r, selected="b", total_trials=17, parameter_variants=True)
    dsr = deflated_sharpe_ratio(r["b"], num_trials=17)
    assert result["dsr"]["dsr_probability"] == pytest.approx(dsr.dsr_probability)
    assert result["dsr"]["n_obs"] == 62
    pbo = probability_of_backtest_overfitting(r)
    assert result["pbo"]["pbo"] == pbo.pbo
    assert result["pbo"]["unused_tail_dates"] == 2
    assert result["pbo"]["period"]["through"] == r.index[-3].date().isoformat()
    sharpe = r.mean() / r.std() * np.sqrt(252)
    cagr = (1 + r).prod() ** (252 / len(r)) - 1
    plateau = parameter_plateau_check(sharpe.to_numpy(), cagr.to_numpy())
    assert result["plateau"]["sharpe_cv"] == pytest.approx(plateau.sharpe_cv)
    assert result["plateau"]["cagr_median"] == pytest.approx(plateau.cagr_median)
    assert result["plateau"]["is_stable"] == plateau.is_stable
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_no_plateau_by_default_or_pbo_from_one_path():
    r = _returns()
    only = diagnose_overfit(r[["b"]], selected="b", total_trials=17)
    assert only["dsr"]["num_trials"] == 17
    assert only["pbo"]["reason"] == "NEED_MULTIPLE_CANDIDATES"
    assert "passes_red_line" not in only["pbo"]
    short = diagnose_overfit(r.iloc[:9], selected="b", total_trials=3)
    assert short["dsr"]["reason"] == "NEED_10_DATES"
    assert short["pbo"]["reason"] == "NEED_50_DATES_FOR_10_PARTITIONS"
    assert short["plateau"]["reason"] == "NOT_PARAMETER_VARIANTS"
    assert "is_stable" not in short["plateau"]


def test_gaps_and_flat_positive_returns_are_not_successes():
    r = _returns()
    r.iloc[:20, 0] = np.nan
    r.iloc[-20:, 1] = np.nan
    result = diagnose_overfit(r, selected="b", total_trials=3, parameter_variants=True)
    for key in ["dsr", "pbo", "plateau"]:
        assert result[key]["reason"] == "INCOMPLETE_RETURN_MATRIX"
    r = _returns().assign(b=0.001)
    result = diagnose_overfit(r, selected="b", total_trials=3, parameter_variants=True)
    for key in ["dsr", "pbo", "plateau"]:
        assert result[key]["reason"] == "ZERO_VARIANCE"
        assert "passes_red_line" not in result[key] and "is_stable" not in result[key]


def test_overfit_validates_identity_and_trial_denominator():
    r = _returns()
    with pytest.raises(ValueError, match="total_trials"):
        diagnose_overfit(r, selected="a", total_trials=2)
    with pytest.raises(ValueError, match="selected"):
        diagnose_overfit(r, selected="unknown", total_trials=3)
    with pytest.raises(TypeError, match="parameter_variants"):
        diagnose_overfit(r, selected="a", total_trials=3, parameter_variants=1)
    with pytest.raises(ValueError, match="infinite"):
        diagnose_overfit(r.assign(b=np.inf), selected="b", total_trials=3)
