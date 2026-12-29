import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from factor_evaluation.comparison import (
    ComparisonPolicy,
    assess,
    compare,
    compare_factor_versions,
    matured_labels,
    screen_rankings,
)


def _panels():
    rng = np.random.default_rng(4)
    days = pd.bdate_range("2022-03-01", periods=51)
    symbols = [f"S{i:02d}" for i in range(20)]

    def panel():
        return pd.DataFrame(rng.normal(size=(51, 20)), index=days, columns=symbols)

    parent, extra = panel(), panel()
    candidate = parent + extra
    returns = 0.01 * (extra + panel())
    eligible = pd.DataFrame(True, index=days, columns=symbols)
    return parent, candidate, returns, eligible


def test_missing_dependency_is_explicit(monkeypatch):
    monkeypatch.setitem(sys.modules, "factor_evaluation", None)
    with pytest.raises(RuntimeError, match="factor-evaluation"):
        compare(*_panels())


def test_frozen_protocol_and_json(monkeypatch):
    parent, candidate, returns, mask = _panels()

    def ablation(base, child, *, forward_returns, eligible, **params):
        assert base is parent and child is candidate and forward_returns is returns
        assert eligible is mask
        assert params == {
            "method": "rank",
            "entry_shift": 1,
            "horizon": 10,
            "min_dates": 40,
            "min_observations": 10,
            "groups": 5,
            "nw_lags": 9,
            "block_size": 10,
            "n_bootstrap": 500,
            "seed": 42,
            "confidence": 0.95,
            "baseline_direction": 1,
            "candidate_direction": 1,
        }
        return SimpleNamespace(
            n_common_dates=np.int64(0),
            paired_ic_diff_mean=np.nan,
            paired_ic_diff_nw_p=np.nan,
            paired_ic_diff_nw_t=np.nan,
            paired_ic_diff_ci_low=-np.inf,
            paired_ic_diff_ci_high=np.inf,
            ci_reason="TOO_FEW_DATES",
            nw_reason="TOO_FEW_DATES",
        )

    fake = SimpleNamespace(ablation_compare=ablation, evaluate=ablation, __version__="2.0.0")
    monkeypatch.setitem(sys.modules, "quant_core", SimpleNamespace(__version__="2.0.0"))
    monkeypatch.setitem(sys.modules, "factor_evaluation", fake)
    report = compare(parent, candidate, returns, mask)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["ci_reason"] == report["nw_reason"] == "TOO_FEW_DATES"
    assert report["paired_ic_diff_mean"] is None
    assert not {"pass", "decision", "admitted", "route"}.intersection(report)


def test_real_fe_paired_rank_ic():
    parent, candidate, returns, eligible = _panels()
    parent.iloc[:, 0] = np.nan
    candidate.iloc[:, 1] = np.nan
    eligible.iloc[:, 2] = False
    returns.iloc[-2:] = np.nan
    valid = eligible & parent.notna() & candidate.notna() & returns.notna()
    target = returns.where(valid).rank(axis=1)

    def ic(panel):
        return panel.where(valid).rank(axis=1).corrwith(target, axis=1)

    expected = (ic(candidate) - ic(parent)).mean()
    report = compare(parent, candidate, returns, eligible)
    assert report["n_common_dates"] == 49
    assert report["paired_ic_diff_mean"] == pytest.approx(expected)
    assert report["paired_ic_diff_ci_low"] < report["paired_ic_diff_ci_high"]
    assert report["nw_reason"] is None and report["ci_reason"] is None
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert compare(parent, candidate, returns, eligible) == report


def test_real_fe_identical_scores():
    parent, _, returns, eligible = _panels()
    report = compare(parent, parent, returns, eligible)
    assert report["paired_ic_diff_mean"] == pytest.approx(0)
    assert report["paired_ic_diff_ci_low"] is None
    assert report["paired_ic_diff_nw_p"] is None
    assert report["ci_reason"] == report["nw_reason"] == "ZERO_DIFF_STD"


def _case():
    parent, child, returns, mask = _panels()
    factors = {"parent": parent, "candidate": child}
    scores = {"anchor": -child, "parent": parent, "candidate": child}
    return factors, scores, returns, mask


@pytest.mark.parametrize("name", ["factor_evaluation", "quant_core"])
def test_refuse_version_drift(monkeypatch, name):
    import quant_core

    import factor_evaluation

    dep = factor_evaluation if name == "factor_evaluation" else quant_core
    monkeypatch.setattr(dep, "__version__", "2.0.1")
    with pytest.raises(RuntimeError, match="2.0.0"):
        assess(*_case())


def test_real_fe_assessment_and_quintiles():
    factors, scores, returns, eligible = _case()
    report = assess(factors, scores, returns, eligible)
    assert report["status"] == "PASS"
    assert report["failed"] == []
    assert report["version"] == "2.0.0"
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    for name, signal in factors.items():
        s = report["factors"][name]
        ic = returns.rank(axis=1).corrwith(signal.rank(axis=1), axis=1)
        assert s["n_ic"] == s["n_spread"] == 51
        assert s["ic_mean"] == pytest.approx(ic.mean())
        assert s["nw_t"] is not None and 0 <= s["nw_p"] <= 1
        ranks = signal.rank(axis=1)
        high = returns.where(ranks > 16).mean(axis=1)
        low = returns.where(ranks <= 4).mean(axis=1)
        assert s["group_mean_returns"]["Q5"] == pytest.approx(high.mean())
        assert s["group_mean_returns"]["Q1"] == pytest.approx(low.mean())
        assert s["spread_mean"] == pytest.approx((high - low).mean())
    for control in ("parent", "anchor"):
        diff = report["comparisons"][f"vs_{control}"]
        assert diff == compare(scores[control], scores["candidate"], returns, eligible)
        assert diff["paired_ic_diff_ci_low"] > 0


@pytest.mark.parametrize("bad", ["candidate", "parent", "anchor"])
def test_real_fe_each_veto_is_independent(bad):
    factors, scores, returns, eligible = _case()
    if bad == "candidate":
        factors["candidate"] = -factors["candidate"]
        failure = "candidate.nonpositive_ic"
    else:
        scores[bad] = factors["candidate"] - factors["parent"]
        failure = f"vs_{bad}.nonpositive_delta"
    report = assess(factors, scores, returns, eligible)
    assert report["status"] == "FAIL"
    assert report["failed"] == [failure]


@pytest.mark.parametrize("n", [39, 40])
def test_real_fe_date_threshold(n):
    factors, scores, returns, eligible = _case()
    eligible.iloc[n:, 9:] = False  # Fewer than 10 names are not an effective date.
    report = assess(factors, scores, returns, eligible)
    assert report["factors"]["candidate"]["n_ic"] == n
    assert report["comparisons"]["vs_anchor"]["n_common_dates"] == n
    assert report["status"] == ("PASS" if n == 40 else "INSUFFICIENT")
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_real_fe_internal_gap_blocks_even_with_enough_days():
    factors, scores, returns, eligible = _case()
    factors["parent"] = factors["parent"].copy()
    factors["parent"].iloc[25] = np.nan
    report = assess(factors, scores, returns, eligible)
    assert report["factors"]["parent"]["n_ic"] == 50
    assert report["factors"]["parent"]["nw_reason"] == "IC_GAP"
    assert report["failed"] == ["parent.insufficient"]
    assert report["status"] == "INSUFFICIENT"


def test_real_fe_no_variance_is_insufficient():
    factors, scores, returns, eligible = _case()
    scores["candidate"] = scores["parent"]
    report = assess(factors, scores, returns, eligible)
    assert report["comparisons"]["vs_parent"]["ci_reason"] == "ZERO_DIFF_STD"
    assert report["status"] == "INSUFFICIENT"
    assert report["failed"] == ["vs_parent.insufficient"]


def test_real_fe_positive_mean_inconclusive_interval():
    factors, scores, returns, eligible = _case()
    # Deliberately weak comparator. The interval overlaps zero despite a positive mean.
    rng = np.random.default_rng(4)
    noise = rng.normal(size=(5, *returns.shape))[-1]
    scores["anchor"] = scores["parent"]
    scores["parent"] = -factors["candidate"]
    scores["candidate"] = pd.DataFrame(noise, index=returns.index, columns=returns.columns)
    report = assess(factors, scores, returns, eligible)
    pair = report["comparisons"]["vs_anchor"]
    assert pair["paired_ic_diff_mean"] > 0 and pair["paired_ic_diff_ci_low"] < 0
    assert report["status"] == "INSUFFICIENT"
    assert report["failed"] == ["vs_anchor.ci_not_positive"]


def test_real_fe_sparse_binary_factor_cannot_supply_five_groups():
    factors, scores, returns, eligible = _case()
    factors["candidate"] = factors["candidate"].gt(0).astype(float)
    report = assess(factors, scores, returns, eligible)
    candidate = report["factors"]["candidate"]
    assert candidate["n_ic"] >= 40 and candidate["ic_mean"] > 0
    assert min(candidate["group_valid_dates"].values()) < 40
    assert report["status"] == "INSUFFICIENT"
    assert report["failed"] == ["candidate.insufficient"]
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_window_and_decision_direction():
    p, c, y, eligible = _panels()
    prices = (1 + y).cumprod()
    result = compare_factor_versions(
        parent_factor=p,
        candidate_factor=c,
        baseline_score=-c,
        parent_score=p,
        candidate_score=c,
        execution_price=prices,
        eligible=eligible,
        policy=ComparisonPolicy(horizon=5, entry_shift=2, min_dates=35),
    )
    assert result["matured_dates"] == 44
    assert result["health"]["parent"]["ic_dates"] == 44
    assert result["last_label_date"] == str(y.index[43].date())
    assert len(result["diagnostics"]) == len(result["failed"])
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    prices.iloc[10, 0] = np.nan
    labels = matured_labels(prices, horizon=5, entry_shift=2)
    assert pd.isna(labels.iloc[3, 0]) and pd.isna(labels.iloc[8, 0])
    assert labels.iloc[2, 1] == pytest.approx(prices.iloc[9, 1] / prices.iloc[4, 1] - 1)
    with pytest.raises(ValueError):
        compare_factor_versions(
            parent_factor=p,
            candidate_factor=c,
            baseline_score=-c,
            parent_score=p,
            candidate_score=c.iloc[::-1],
            execution_price=prices,
            eligible=eligible,
        )


def test_quality_mask_and_equivalent_rankings():
    p, c, _, mask = _panels()
    mask.iloc[:, 0] = False
    alias = p.copy()
    alias.iloc[:, 0] = 0
    report = screen_rankings(p, mask, library={"dup": alias, "other": c}, counterfactual=p)
    assert report["matched"] == ["dup"]
    assert report["failed"] == ["same_ranking", "no_alternative_contribution"]
    assert report["quality"]["coverage"] == 1
    assert not screen_rankings(p * 0, mask, library={})["passed"]
    with pytest.raises(ValueError):
        ComparisonPolicy(min_coverage=2)
