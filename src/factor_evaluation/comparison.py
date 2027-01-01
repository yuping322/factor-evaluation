"""Reusable, versioned research evidence. Does not issue admission manifests."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from ._validate import (
    validate_aligned_axes,
    validate_eligible_frame,
    validate_float,
    validate_int,
    validate_numeric_frame,
    validate_wide_frame_axes,
)

CONTRACT = "factor_comparison/1.0"


@dataclass(frozen=True, slots=True)
class ComparisonPolicy:
    """Fixed before opening a window. The application owns the policy selection."""

    horizon: int = 10
    entry_shift: int = 1
    min_dates: int = 40
    min_observations: int = 10
    groups: int = 5
    confidence: float = 0.95
    n_bootstrap: int = 500
    seed: int = 42
    min_coverage: float = 0.90
    min_dispersed: float = 0.80

    def __post_init__(self) -> None:
        for key in (
            "horizon",
            "entry_shift",
            "min_dates",
            "min_observations",
            "groups",
            "n_bootstrap",
            "seed",
        ):
            floor = 0 if key in ("entry_shift", "seed") else 1
            validate_int(getattr(self, key), key, min_value=floor)
        for key in ("min_coverage", "min_dispersed", "confidence"):
            validate_float(getattr(self, key), key, min_value=0, max_inclusive=1)
        if not 0 < self.confidence < 1 or self.groups < 2 or self.min_observations < self.groups:
            raise ValueError("invalid confidence or grouping")

    def parameters(self) -> dict:
        return {
            "method": "rank",
            "horizon": self.horizon,
            "entry_shift": self.entry_shift,
            "min_observations": self.min_observations,
            "min_dates": self.min_dates,
            "groups": self.groups,
            "nw_lags": self.horizon - 1,
        }


DEFAULT = ComparisonPolicy()


def require_fe():
    """Resolve the fixed referee lazily. No fallback to local metrics."""
    try:
        import quant_core

        import factor_evaluation as fe
    except ImportError as exc:
        raise RuntimeError("FE requires factor-evaluation and quant-core 2.0.0") from exc
    for name, package in (("factor-evaluation", fe), ("quant-core", quant_core)):
        if getattr(package, "__version__", None) != "2.0.0":
            raise RuntimeError(f"FE requires {name}==2.0.0")
    if not all(callable(getattr(fe, name, None)) for name in ("evaluate", "ablation_compare")):
        raise RuntimeError("Incompatible factor-evaluation API")
    return fe


def matured_labels(
    prices: pd.DataFrame,
    *,
    horizon: int,
    entry_shift: int,
    can_buy: pd.DataFrame | None = None,
    can_sell: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Strict observed endpoints only. Retain internal missing returns and purge the tail."""
    validate_wide_frame_axes(prices, "prices")
    x = validate_numeric_frame(prices, "prices")
    validate_int(horizon, "horizon", min_value=1)
    validate_int(entry_shift, "entry_shift", min_value=0)
    if np.any(x <= 0):
        raise ValueError("prices must be positive where observed")
    stop = horizon + entry_shift
    for name, mask in (("can_buy", can_buy), ("can_sell", can_sell)):
        if mask is not None:
            validate_aligned_axes(prices, mask, "prices", name)
            validate_eligible_frame(mask, name)
    entry = prices if can_buy is None else prices.where(can_buy.astype(bool))
    exit_price = prices if can_sell is None else prices.where(can_sell.astype(bool))
    return (exit_price.shift(-stop) / entry.shift(-entry_shift) - 1).iloc[:-stop]


def signal_summary(
    factor: pd.DataFrame, eligible: pd.DataFrame, *, policy: ComparisonPolicy = DEFAULT
) -> dict:
    """Asset-day coverage and date-level dispersion on the full input window."""
    z = require_fe().signal_quality(
        factor, eligible=eligible, min_cross_section=policy.min_observations
    )
    coverage = float(z.n_factor.sum() / max(1, z.n_eligible.sum()))
    dispersed = float(z.n_unique.ge(2).mean())
    min_names = int(z.n_eligible.min())
    return {
        "coverage": coverage,
        "dispersed_fraction": dispersed,
        "min_universe": min_names,
        "usable": bool(
            coverage >= policy.min_coverage
            and dispersed >= policy.min_dispersed
            and min_names >= policy.min_observations
        ),
    }


def screen_rankings(
    ranking: pd.DataFrame,
    eligible: pd.DataFrame,
    *,
    library: Mapping[str, pd.DataFrame],
    counterfactual: pd.DataFrame | None = None,
    policy: ComparisonPolicy = DEFAULT,
) -> dict:
    """Screen point-in-time percentiles. Correlation is diagnostic; exact matches block."""
    stats = signal_summary(ranking, eligible, policy=policy)
    errors = [] if stats["usable"] else ["coverage_or_variation"]
    x = ranking.where(eligible)
    match = []
    for label, old in library.items():
        validate_aligned_axes(x, old, "ranking", "library")
        if np.allclose(x, old.where(eligible), atol=1e-9, rtol=0, equal_nan=True):
            match.append(label)
    if match:
        errors.append("same_ranking")
    if counterfactual is not None:
        validate_aligned_axes(x, counterfactual, "ranking", "counterfactual")
        if np.allclose(x, counterfactual.where(eligible), atol=1e-9, rtol=0, equal_nan=True):
            errors.append("no_alternative_contribution")
    return {"quality": stats, "matched": match, "failed": errors, "passed": not errors}


def summarize_factor(
    factor: pd.DataFrame,
    execution_price: pd.DataFrame,
    eligible: pd.DataFrame,
    *,
    can_buy: pd.DataFrame | None = None,
    can_sell: pd.DataFrame | None = None,
    policy: ComparisonPolicy = DEFAULT,
) -> dict:
    """Describe a baseline on already observed trading dates."""
    validate_aligned_axes(factor, execution_price, "factor", "execution_price")
    stats = signal_summary(factor, eligible, policy=policy)
    labels = matured_labels(
        execution_price,
        horizon=policy.horizon,
        entry_shift=policy.entry_shift,
        can_buy=can_buy,
        can_sell=can_sell,
    )
    report = single(factor.loc[labels.index], labels, eligible.loc[labels.index], policy=policy)
    return {**stats, "rank_ic": report["ic_mean"], "ic_dates": report["n_ic"], "fe": report}


def _finite(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def single(
    factor: pd.DataFrame,
    forward: pd.DataFrame,
    eligible: pd.DataFrame,
    *,
    policy: ComparisonPolicy = DEFAULT,
) -> dict:
    result = require_fe().evaluate(
        factor, forward_returns=forward, eligible=eligible, **policy.parameters()
    )
    summary = asdict(result.summary)
    groups = dict(tuple(result.by_group["mean_return"].groupby(level="group")))
    return {
        **{k: _finite(v) if isinstance(v, float) else v for k, v in summary.items()},
        "group_mean_returns": {f"Q{g}": _finite(col.mean()) for g, col in groups.items()},
        "group_valid_dates": {f"Q{g}": int(col.count()) for g, col in groups.items()},
    }


def compare(
    parent: pd.DataFrame,
    candidate: pd.DataFrame,
    forward_returns: pd.DataFrame,
    eligible: pd.DataFrame,
    *,
    policy: ComparisonPolicy = DEFAULT,
) -> dict:
    """Paired Rank IC difference on the common universe, with fixed directions."""
    fe = require_fe()
    params = {
        **policy.parameters(),
        "block_size": policy.horizon,
        "seed": policy.seed,
        "n_bootstrap": policy.n_bootstrap,
        "confidence": policy.confidence,
        "baseline_direction": 1,
        "candidate_direction": 1,
    }
    result = fe.ablation_compare(
        parent,
        candidate,
        forward_returns=forward_returns,
        eligible=eligible,
        **params,
    )
    return {
        "method": "factor_evaluation.ablation_compare",
        "version": fe.__version__,
        "params": params,
        "n_common_dates": int(result.n_common_dates),
        "paired_ic_diff_mean": _finite(result.paired_ic_diff_mean),
        "paired_ic_diff_ci_low": _finite(result.paired_ic_diff_ci_low),
        "paired_ic_diff_ci_high": _finite(result.paired_ic_diff_ci_high),
        "paired_ic_diff_nw_t": _finite(result.paired_ic_diff_nw_t),
        "paired_ic_diff_nw_p": _finite(result.paired_ic_diff_nw_p),
        "ci_reason": result.ci_reason,
        "nw_reason": result.nw_reason,
    }


def _single_ready(stats: dict, policy: ComparisonPolicy) -> bool:
    dates = stats["group_valid_dates"]
    return (
        stats["n_ic"] >= policy.min_dates
        and stats["n_spread"] >= policy.min_dates
        and len(dates) == policy.groups
        and all(count >= policy.min_dates for count in dates.values())
        and all(value is not None for value in stats["group_mean_returns"].values())
        and all(stats[k] is None for k in ("ic_reason", "ir_reason", "nw_reason", "spread_reason"))
        and all(stats[k] is not None for k in ("ic_mean", "ic_ir", "nw_t", "nw_p", "spread_mean"))
    )


def _paired_ready(stats: dict, policy: ComparisonPolicy) -> bool:
    return (
        stats["n_common_dates"] >= policy.min_dates
        and stats["ci_reason"] is None
        and stats["nw_reason"] is None
        and all(
            stats[f"paired_ic_diff_{key}"] is not None
            for key in ("mean", "nw_t", "nw_p", "ci_low", "ci_high")
        )
        and stats["paired_ic_diff_ci_low"] <= stats["paired_ic_diff_ci_high"]
    )


def assess(
    factors: dict,
    scores: dict,
    forward_returns: pd.DataFrame,
    eligible: pd.DataFrame,
    *,
    policy: ComparisonPolicy = DEFAULT,
) -> dict:
    """Assess one window of pre-aligned labels on a common calendar.

    Group returns are gross label means, not strategy P&L. This check can block
    research promotion but does not itself admit a factor or a strategy.
    """
    fe = require_fe()
    singles = {
        name: single(factors[name], forward_returns, eligible, policy=policy)
        for name in ("parent", "candidate")
    }
    pairs = {
        f"vs_{name}": compare(
            scores[name], scores["candidate"], forward_returns, eligible, policy=policy
        )
        for name in ("parent", "anchor")
    }
    missing = [
        f"{name}.insufficient"
        for name, stats in singles.items()
        if not _single_ready(stats, policy)
    ]
    missing += [
        f"{name}.insufficient" for name, stats in pairs.items() if not _paired_ready(stats, policy)
    ]
    failed = []
    uncertain = []
    if _single_ready(singles["candidate"], policy) and singles["candidate"]["ic_mean"] <= 0:
        failed.append("candidate.nonpositive_ic")
    # Report negative paired evidence even when some quintile dates are missing.
    for name, stats in pairs.items():
        if not _paired_ready(stats, policy):
            continue
        if stats["paired_ic_diff_mean"] <= 0:
            failed.append(f"{name}.nonpositive_delta")
        elif stats["paired_ic_diff_ci_low"] <= 0:
            uncertain.append(f"{name}.ci_not_positive")

    return {
        "version": fe.__version__,
        "method": "factor_evaluation.evaluate",
        "params": policy.parameters(),
        "status": "INSUFFICIENT"
        if missing
        else "FAIL"
        if failed
        else "INSUFFICIENT"
        if uncertain
        else "PASS",
        "failed": missing + failed + uncertain,
        "factors": singles,
        "comparisons": pairs,
    }


def compare_factor_versions(
    *,
    parent_factor: pd.DataFrame,
    candidate_factor: pd.DataFrame,
    baseline_score: pd.DataFrame,
    parent_score: pd.DataFrame,
    candidate_score: pd.DataFrame,
    execution_price: pd.DataFrame,
    eligible: pd.DataFrame,
    can_buy: pd.DataFrame | None = None,
    can_sell: pd.DataFrame | None = None,
    policy: ComparisonPolicy = DEFAULT,
) -> dict:
    """Compare fully specified scores without constructing a portfolio or choosing weights.

    Pass only the reserved period. Coverage uses all sessions, whereas IC and
    ablation use only matured labels. Missing execution prices stay missing.
    """
    factors = {"parent": parent_factor, "candidate": candidate_factor}
    scores = {"anchor": baseline_score, "parent": parent_score, "candidate": candidate_score}
    validate_wide_frame_axes(eligible, "eligible")
    for frame in (*factors.values(), *scores.values(), execution_price):
        validate_aligned_axes(eligible, frame, "eligible", "panel")
        validate_numeric_frame(frame, "panel")
    labels = matured_labels(
        execution_price,
        horizon=policy.horizon,
        entry_shift=policy.entry_shift,
        can_buy=can_buy,
        can_sell=can_sell,
    )
    if labels.empty:
        raise ValueError("no matured labels in the supplied window")
    idx = labels.index
    evidence = assess(
        {k: v.loc[idx] for k, v in factors.items()},
        {k: v.loc[idx] for k, v in scores.items()},
        labels,
        eligible.loc[idx],
        policy=policy,
    )
    health = {}
    for name, factor in factors.items():
        stats = signal_summary(factor, eligible, policy=policy)
        summary = evidence["factors"][name]
        health[name] = {
            **stats,
            f"rank_ic_{policy.horizon}d": summary["ic_mean"],
            "ic_dates": summary["n_ic"],
        }
        if not stats["usable"]:
            evidence["failed"].append(f"{name}.coverage_or_variation")
            evidence["status"] = "INSUFFICIENT"
    correlation = require_fe().factor_correlation_matrix(
        factors, eligible=eligible, min_cross_section=policy.min_observations
    )
    return {
        **evidence,
        "contract": CONTRACT,
        "policy": asdict(policy),
        "health": health,
        "correlation": _finite(correlation.correlation_matrix.loc["parent", "candidate"]),
        "matured_dates": len(idx),
        "last_label_date": str(idx[-1].date()),
        "diagnostics": _reasons(evidence, policy),
    }


def _reasons(evidence: dict, policy: ComparisonPolicy) -> list[dict]:
    """Machine-readable observations, independent of downstream research actions."""
    issues = []
    for reason in evidence["failed"]:
        subject, code = reason.split(".", 1)
        if subject in evidence["comparisons"]:
            item = evidence["comparisons"][subject]
            details = {
                k: item[k]
                for k in (
                    "n_common_dates",
                    "paired_ic_diff_mean",
                    "paired_ic_diff_ci_low",
                    "paired_ic_diff_ci_high",
                    "nw_reason",
                    "ci_reason",
                )
            }
        else:
            item = evidence["factors"][subject]
            details = {
                k: item[k]
                for k in (
                    "ic_mean",
                    "n_ic",
                    "n_spread",
                    "ic_reason",
                    "ir_reason",
                    "spread_reason",
                    "nw_reason",
                )
            }
            details["short_groups"] = {
                k: v for k, v in item["group_valid_dates"].items() if v < policy.min_dates
            }
        issues.append({"subject": subject, "code": code, "evidence": details})
    return issues


def feedback(report: dict) -> dict:
    """Bounded, JSON-ready explanation for downstream applications."""
    pair_fields = (
        "n_common_dates",
        "paired_ic_diff_mean",
        "paired_ic_diff_ci_low",
        "paired_ic_diff_ci_high",
    )
    return {
        "status": report["status"],
        "failed": report["failed"],
        "min_dates": report["params"]["min_dates"],
        "group_valid_dates": {k: v["group_valid_dates"] for k, v in report["factors"].items()},
        "comparisons": {
            k: {m: v[m] for m in pair_fields} for k, v in report["comparisons"].items()
        },
        "correlation": report.get("correlation"),
        "diagnostics": report.get("diagnostics", []),
    }
