"""Strict batch admission evidence for research callers, without manifest issuance."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from factor_evaluation._validate import (
    validate_aligned_axes,
    validate_eligible_frame,
    validate_int,
    validate_naive_timestamp,
    validate_non_empty_str,
    validate_numeric_frame,
    validate_wide_frame_axes,
)
from factor_evaluation.admission import BatchAdmissionResult, audit_factor_batch


def audit_candidates(
    factors: Mapping[str, pd.DataFrame],
    close: pd.DataFrame,
    *,
    eligible: pd.DataFrame,
    execution_price: pd.DataFrame,
    tradable: pd.DataFrame,
    sell_tradable: pd.DataFrame | None = None,
    industry: pd.DataFrame,
    liquidity: pd.DataFrame,
    existing_library: Mapping[str, pd.DataFrame],
    truncated_factors: Mapping[str, pd.DataFrame],
    cutoff: pd.Timestamp,
    total_trials: int,
    profile: str = "standard",
    primary_horizon: int = 10,
    entry_shift: int = 1,
    min_overlap_dates: int = 1,
) -> tuple[BatchAdmissionResult, dict[str, str]]:
    """Review already oriented panels on a shared price calendar.

    Supply independently recomputed prefixes ending on cutoff and the cumulative
    number of attempted hypotheses, including failures outside this batch. The
    caller owns source provenance. A matching prefix alone cannot prove how it
    was computed. Restricted routes retain all gate outcomes, including failed
    main-pool checks. Only the native route determines the permitted use.
    """
    if profile != "standard":
        raise ValueError("Formal batch review requires the standard profile with FDR")
    if not factors:
        raise ValueError("Provide at least one candidate")
    total_trials = validate_int(total_trials, "total_trials", min_value=len(factors))
    primary_horizon = validate_int(primary_horizon, "primary_horizon", min_value=1)
    entry_shift = validate_int(entry_shift, "entry_shift", min_value=1)
    for name in (*factors, *existing_library):
        validate_non_empty_str(name, "factor name")
    if factors.keys() & existing_library.keys():
        # Gate 4 deliberately excludes the candidate's own name from its comparison.
        raise ValueError("Candidate names must be distinct from existing_library names")

    dates, _ = validate_wide_frame_axes(close, "close")
    cutoff = validate_naive_timestamp(cutoff, "cutoff")
    if cutoff not in dates[:-1]:
        raise ValueError("cutoff must be a session before the end of the review window")
    for name, frame in (
        ("eligible", eligible),
        ("execution_price", execution_price),
        ("tradable", tradable),
        ("industry", industry),
        ("liquidity", liquidity),
    ):
        validate_wide_frame_axes(frame, name)
        validate_aligned_axes(close, frame, "close", name)
    validate_eligible_frame(eligible)
    validate_eligible_frame(tradable, "tradable")
    if sell_tradable is not None:
        validate_aligned_axes(close, sell_tradable, "close", "sell_tradable")
        validate_eligible_frame(sell_tradable, "sell_tradable")

    # A full panel passed as its own truncation or two all-missing prefixes
    # could otherwise satisfy a pure comparison of values through cutoff.
    prefix = close.loc[:cutoff]
    verified_inputs = {}
    pit_errors = {}
    for name, factor in factors.items():
        validate_wide_frame_axes(factor, name)
        validate_aligned_axes(close, factor, "close", name)
        truncated = truncated_factors.get(name)
        if truncated is None:
            pit_errors[name] = "Missing recomputed prefix"
            continue
        try:
            validate_wide_frame_axes(truncated, "truncated_factor")
            validate_aligned_axes(prefix, truncated, "price prefix", "truncated_factor")
            validate_numeric_frame(truncated, "truncated_factor")
            if not (truncated.notna() & eligible.loc[:cutoff]).any().any():
                raise ValueError("No eligible observations through cutoff")
        except (TypeError, ValueError) as exc:
            pit_errors[name] = str(exc)
        else:
            verified_inputs[name] = truncated

    # The native batch calls audit_factor_admission once per candidate, applies
    # the route-specific FDR adjustment, then deduplicates surviving peers.
    batch = audit_factor_batch(
        factors,
        close,
        eligible=eligible,
        execution_price=execution_price,
        tradable=tradable,
        sell_tradable=sell_tradable,
        industry=industry,
        liquidity=liquidity,
        existing_library=existing_library,
        min_overlap_dates=validate_int(min_overlap_dates, "min_overlap_dates", min_value=1),
        direction=1,
        primary_horizon=primary_horizon,
        entry_shift=entry_shift,
        stress_cost_multiplier=2.0,
        require_pit_audit=True,
        pit_cutoff_date=cutoff,
        truncated_candidates=verified_inputs,
        total_trials=total_trials,
        profile="standard",
        strict_mode=True,
        fdr_method="BY",
        fdr_alpha=0.05,
        isolate_candidate_errors=True,
    )
    return batch, pit_errors


def review_candidates(
    factors: Mapping[str, pd.DataFrame],
    close: pd.DataFrame,
    *,
    eligible: pd.DataFrame,
    execution_price: pd.DataFrame,
    tradable: pd.DataFrame,
    sell_tradable: pd.DataFrame | None = None,
    industry: pd.DataFrame,
    liquidity: pd.DataFrame,
    existing_library: Mapping[str, pd.DataFrame],
    truncated_factors: Mapping[str, pd.DataFrame],
    cutoff: pd.Timestamp,
    total_trials: int,
    profile: str = "standard",
    primary_horizon: int = 10,
    entry_shift: int = 1,
) -> dict[str, Any]:
    """Return research evidence only, never a release."""
    batch, pit_errors = audit_candidates(
        factors,
        close,
        eligible=eligible,
        execution_price=execution_price,
        tradable=tradable,
        sell_tradable=sell_tradable,
        industry=industry,
        liquidity=liquidity,
        existing_library=existing_library,
        truncated_factors=truncated_factors,
        cutoff=cutoff,
        total_trials=total_trials,
        profile=profile,
        primary_horizon=primary_horizon,
        entry_shift=entry_shift,
    )
    report = batch.to_dict()
    q_values = batch.summary.set_index("factor_name")["fdr_q"]
    for name, row in report["results"].items():
        row["fdr_q"] = float(q_values.loc[name])
        row["failed"] = [gate["name"] for gate in row["gates"] if not gate["passed"]]
        if name in pit_errors:
            row["pit_input_error"] = pit_errors[name]
    # Audit results alone lack the producer and referee release provenance
    # required by export_admitted_factors_manifest. Never synthesize either SHA.
    admitted = sorted(name for name, result in batch.results.items() if result.admitted)
    return {
        "manifest": {
            "issued": False,
            "reason": "PROVENANCE_REQUIRED" if admitted else "NO_ADMITTED_FACTORS",
            "pending_provenance": admitted,
        },
        "method": "factor_evaluation.audit_factor_batch",
        "profile": profile,
        "primary_horizon": primary_horizon,
        "entry_shift": entry_shift,
        "cutoff": cutoff.isoformat(),
        "total_trials": total_trials,
        "fdr_method": "BY",
        "fdr_alpha": 0.05,
        "library_names": sorted(existing_library),
        "stress_cost_multiplier": 2.0,
        **report,
    }
