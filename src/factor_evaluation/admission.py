"""Hard factor admission funnel (Gate 0-7), batch/streaming deduplication, and OOS lifecycle.

Pure NumPy/Pandas implementation with zero SciPy dependencies and 100% determinism.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import re
import subprocess
import tempfile
import warnings
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from factor_evaluation._checkpoint import (
    ADMISSION_CONTRACT_VERSION,
    CHECKPOINT_SCHEMA_VERSION,
    compute_eval_context_sha256,
    compute_factor_checkpoint_fingerprint,
    hash_frame_canonical,
    hash_version_token,
    is_valid_sha256_hex,
)
from factor_evaluation._groups import average_rank_times_two, is_constant_1d
from factor_evaluation._math import norm_ppf, student_t_two_sided_pvalue
from factor_evaluation._validate import (
    descending_score_key,
    validate_and_reindex_eligible,
    validate_and_sort_label_series,
    validate_and_sort_time_series,
    validate_float,
    validate_int,
    validate_naive_timestamp,
    validate_non_empty_str,
    validate_numeric_frame,
    validate_real_numeric_dtype,
    validate_sign,
    validate_wide_frame_axes,
)
from factor_evaluation.hygiene import (
    PitTruncationAuditResult,
    audit_pit_truncation,
    signal_quality,
)
from factor_evaluation.overfit import adjust_pvalues
from factor_evaluation.performance import summarize_portfolios
from factor_evaluation.portfolios import factor_portfolios, staggered_factor_portfolios
from factor_evaluation.research import discrete_half_life
from factor_evaluation.statistics import _vectorized_masked_corr

FactorLifecycleState = Literal["ACTIVE", "WATCHLIST", "DORMANT", "RETIRED"]
FactorRouteDecision = Literal[
    "MAIN_POOL",
    "GATE_ONLY",
    "ENTRY_OVERLAY",
    "REGIME_SCOPED",
    "CONDITIONAL_REGIME",
    "REJECT",
]
ADMITTED_ROUTES: tuple[str, ...] = (
    "MAIN_POOL",
    "GATE_ONLY",
    "ENTRY_OVERLAY",
    "REGIME_SCOPED",
    "CONDITIONAL_REGIME",
)
ALL_ROUTES: tuple[str, ...] = (*ADMITTED_ROUTES, "REJECT")
ALLOWED_MANIFEST_SCHEMAS: tuple[str, ...] = ("factor_manifest/1.0", "factor_manifest/1.1")
AdmissionProfile = Literal["standard", "high_attack_sparse"]
VALID_ADMISSION_PROFILES: tuple[str, ...] = ("standard", "high_attack_sparse")


@dataclass(frozen=True, slots=True)
class LifecycleStatusResult:
    """Rolling out-of-sample factor lifecycle state and audit trail."""

    current_state: FactorLifecycleState
    state_history: pd.Series
    trailing_12m_ic: float
    trailing_12m_ir: float
    trailing_24m_ic: float
    trailing_24m_ir: float
    consecutive_weak_months: int


def _json_float(val: float) -> float | None:
    """Convert float to JSON-safe float or None when non-finite."""
    f = float(val)
    return f if math.isfinite(f) else None


@dataclass(frozen=True, slots=True)
class AdmissionGateCheck:
    """Single hard admission gate outcome."""

    name: str
    passed: bool
    metric_value: float
    threshold: float
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": bool(self.passed),
            "metric_value": _json_float(self.metric_value),
            "threshold": _json_float(self.threshold),
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class FactorAdmissionResult:
    """Unified hard factor admission decision and routing report."""

    factor_name: str
    admitted: bool
    route: FactorRouteDecision
    gates: tuple[AdmissionGateCheck, ...]
    non_overlapping_icir: float
    first_half_ic: float
    second_half_ic: float
    half_life_days: float
    max_library_corr: float
    lifecycle_state: FactorLifecycleState
    effective_direction: Literal[1, -1] = 1
    top_group_cagr: float = float("nan")
    top_active_excess: float = float("nan")
    bottom_active_excess: float = float("nan")
    long_short_spread: float = float("nan")
    quantile_monotonicity: float = float("nan")
    group_cagrs: tuple[float, ...] = ()
    non_overlapping_tstat: float = float("nan")
    non_overlapping_pvalue: float = float("nan")
    stress_top_active_excess: float = float("nan")
    neutralized_icir: float = float("nan")
    ic_retention_ratio: float = float("nan")
    non_overlapping_n: int = 0
    valid_regime: str = ""
    target_regimes: tuple[str, ...] = ()
    regime_affinity: int = 0
    conditional_icir_by_regime: dict[str, float] | None = None
    off_regime_floor_ic: float = float("nan")
    conditional_audit_meta: dict[str, Any] | None = None
    eval_window_days: int = 0
    short_horizon_pvalue: float = float("nan")
    profile: AdmissionProfile = "standard"

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_name": self.factor_name,
            "admitted": bool(self.admitted),
            "route": self.route,
            "effective_direction": int(self.effective_direction),
            "non_overlapping_icir": _json_float(self.non_overlapping_icir),
            "non_overlapping_tstat": _json_float(self.non_overlapping_tstat),
            "non_overlapping_pvalue": _json_float(self.non_overlapping_pvalue),
            "non_overlapping_n": int(self.non_overlapping_n),
            "first_half_ic": _json_float(self.first_half_ic),
            "second_half_ic": _json_float(self.second_half_ic),
            "half_life_days": _json_float(self.half_life_days),
            "max_library_corr": _json_float(self.max_library_corr),
            "lifecycle_state": self.lifecycle_state,
            "top_group_cagr": _json_float(self.top_group_cagr),
            "top_active_excess": _json_float(self.top_active_excess),
            "bottom_active_excess": _json_float(self.bottom_active_excess),
            "long_short_spread": _json_float(self.long_short_spread),
            "quantile_monotonicity": _json_float(self.quantile_monotonicity),
            "group_cagrs": [_json_float(x) for x in self.group_cagrs],
            "stress_top_active_excess": _json_float(self.stress_top_active_excess),
            "neutralized_icir": _json_float(self.neutralized_icir),
            "ic_retention_ratio": _json_float(self.ic_retention_ratio),
            "valid_regime": self.valid_regime,
            "target_regimes": list(self.target_regimes),
            "regime_affinity": int(self.regime_affinity),
            "conditional_icir_by_regime": (
                {k: _json_float(v) for k, v in self.conditional_icir_by_regime.items()}
                if self.conditional_icir_by_regime is not None
                else None
            ),
            "off_regime_floor_ic": _json_float(self.off_regime_floor_ic),
            "conditional_audit_meta": (
                dict(self.conditional_audit_meta)
                if self.conditional_audit_meta is not None
                else None
            ),
            "eval_window_days": int(self.eval_window_days),
            "short_horizon_pvalue": _json_float(self.short_horizon_pvalue),
            "profile": str(self.profile),
            "gates": [g.to_dict() for g in self.gates],
        }


@dataclass(frozen=True, slots=True)
class BatchAdmissionResult:
    """Joint multi-factor admission result with greedy intra-batch deduplication."""

    results: dict[str, FactorAdmissionResult]
    summary: pd.DataFrame
    main_pool: tuple[str, ...]
    gate_only: tuple[str, ...]
    entry_overlay: tuple[str, ...]
    rejected: tuple[str, ...]
    regime_scoped: tuple[str, ...] = ()
    conditional_regime: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "main_pool": list(self.main_pool),
            "gate_only": list(self.gate_only),
            "entry_overlay": list(self.entry_overlay),
            "regime_scoped": list(self.regime_scoped),
            "conditional_regime": list(self.conditional_regime),
            "rejected": list(self.rejected),
            "results": {k: v.to_dict() for k, v in self.results.items()},
        }


def compute_manifest_sha256(manifest: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 digest of a ``factor_manifest/1.0`` payload.

    Excludes the ``manifest_sha256`` field itself so both ``factor-evaluation``
    and ``strategy-evaluation`` produce bit-identical verification hashes.
    """
    payload = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _manifest_origin_errors(raw: Mapping[str, Any]) -> list[str]:
    """Check provenance independently of content integrity, including legacy short SHAs."""
    errors: list[str] = []
    for key in ("factor_compute_commit", "factor_evaluation_commit"):
        value = raw.get(key)
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{7,40}", value) or not value.strip("0"):
            errors.append(f"{key} must be a nonzero Git commit (7-40 hexadecimal characters)")
    stamp = raw.get("generated_at")
    try:
        if not isinstance(stamp, str) or "T" not in stamp:
            raise ValueError
        parsed = datetime.fromisoformat(stamp.removesuffix("Z") + ("+00:00" if stamp.endswith("Z") else ""))
        if parsed.utcoffset() is None:
            raise ValueError
    except ValueError:
        errors.append("generated_at must be an ISO 8601 timestamp with a UTC offset")
    return errors


def validate_factor_manifest(
    raw: Mapping[str, Any],
    *,
    require_sha256: bool = True,
) -> list[str]:
    """Fail-closed canonical validator for ``factor_manifest/1.0`` payloads.

    Single source of truth shared by ``export_admitted_factors_manifest`` and
    ``factor-eval verify-manifest``. Returns a list of human-readable error strings
    (empty list means valid).
    """
    errors: list[str] = []
    if not isinstance(raw, Mapping):
        return ["Manifest root must be a JSON object"]
    sv = raw.get("schema_version")
    if sv not in ALLOWED_MANIFEST_SCHEMAS:
        errors.append(f"Unsupported schema_version={sv!r}; expected {ALLOWED_MANIFEST_SCHEMAS}")

    digest = raw.get("manifest_sha256")
    expected: str | None = None
    try:
        expected = compute_manifest_sha256(raw)
    except (TypeError, ValueError) as exc:
        errors.append(f"Manifest contains non-canonical/non-JSON values: {exc}")

    if digest is None:
        if require_sha256:
            errors.append("Missing required 'manifest_sha256' tamper-detection digest")
    elif expected is not None:
        if not isinstance(digest, str) or digest != expected:
            errors.append(
                f"manifest_sha256 tamper mismatch: got {digest!r}, expected {expected!r}"
            )

    errors.extend(_manifest_origin_errors(raw))
    factors = raw.get("factors")
    if not isinstance(factors, Mapping):
        errors.append("Missing or non-object 'factors' mapping")
        return errors

    for fname, entry in factors.items():
        if not isinstance(fname, str) or not fname.strip():
            errors.append(f"Invalid empty/blank factor name key: {fname!r}")
            continue
        if not isinstance(entry, Mapping):
            errors.append(f"factors[{fname!r}] must be an object")
            continue
        route = entry.get("route")
        if route not in ADMITTED_ROUTES:
            errors.append(
                f"factors[{fname!r}] invalid route={route!r}; expected {ADMITTED_ROUTES}"
            )
        direction = entry.get("direction")
        if isinstance(direction, bool) or not isinstance(direction, int) or direction not in (-1, 1):
            errors.append(
                f"factors[{fname!r}] invalid direction={direction!r}; expected int 1 or -1"
            )
        bh = entry.get("best_horizon")
        if isinstance(bh, bool) or not isinstance(bh, int) or bh < 1:
            errors.append(f"factors[{fname!r}] invalid best_horizon={bh!r}; expected int >= 1")
        if not isinstance(entry.get("gate6_pass"), bool):
            errors.append(
                f"factors[{fname!r}] invalid gate6_pass={entry.get('gate6_pass')!r}; expected bool"
            )
        if "profile" in entry and entry["profile"] not in VALID_ADMISSION_PROFILES:
            errors.append(
                f"factors[{fname!r}] invalid profile={entry['profile']!r}; expected {VALID_ADMISSION_PROFILES}"
            )
        if "eval_window_days" in entry:
            ewd = entry["eval_window_days"]
            if isinstance(ewd, bool) or not isinstance(ewd, int) or ewd < 1:
                errors.append(
                    f"factors[{fname!r}] invalid eval_window_days={ewd!r}; expected int >= 1"
                )
        if route == "CONDITIONAL_REGIME":
            tr = entry.get("target_regimes")
            if (
                not isinstance(tr, list)
                or len(tr) == 0
                or any(not isinstance(x, str) or not x.strip() for x in tr)
            ):
                errors.append(
                    f"factors[{fname!r}] CONDITIONAL_REGIME requires non-empty list of target_regimes, got {tr!r}"
                )
        elif "target_regimes" in entry:
            tr = entry["target_regimes"]
            if not isinstance(tr, list) or any(not isinstance(x, str) or not x.strip() for x in tr):
                errors.append(
                    f"factors[{fname!r}] invalid target_regimes={tr!r}; expected list of non-empty strings"
                )
        if route == "REGIME_SCOPED" or "valid_regime" in entry:
            vr = entry.get("valid_regime")
            if not isinstance(vr, str) or not vr.strip():
                errors.append(
                    f"factors[{fname!r}] invalid valid_regime={vr!r}; expected non-empty string"
                )
        if "regime_affinity" in entry:
            ra = entry["regime_affinity"]
            if isinstance(ra, bool) or not isinstance(ra, int) or ra not in (-1, 0, 1):
                errors.append(
                    f"factors[{fname!r}] invalid regime_affinity={ra!r}; expected int -1, 0, or 1"
                )
        for metric_key in (
            "icir",
            "tstat",
            "raw_p",
            "q_value",
            "half_life_days",
            "gate6_excess_1x",
            "gate6_excess_2x",
            "gate7_retention",
            "off_regime_floor_ic",
        ):
            if metric_key in entry and entry[metric_key] is not None:
                mv = entry[metric_key]
                if isinstance(mv, bool) or not isinstance(mv, (int, float)) or not math.isfinite(float(mv)):
                    errors.append(
                        f"factors[{fname!r}] invalid {metric_key}={mv!r}; expected finite number or null"
                    )
        if "conditional_icir_by_regime" in entry and entry["conditional_icir_by_regime"] is not None:
            cir = entry["conditional_icir_by_regime"]
            if not isinstance(cir, Mapping):
                errors.append(
                    f"factors[{fname!r}] invalid conditional_icir_by_regime={cir!r}; expected object or null"
                )
            else:
                for rk, rv in cir.items():
                    if not isinstance(rk, str) or not rk.strip():
                        errors.append(
                            f"factors[{fname!r}] invalid conditional_icir_by_regime key={rk!r}; expected non-empty string"
                        )
                    elif rv is not None and (
                        isinstance(rv, bool)
                        or not isinstance(rv, (int, float))
                        or not math.isfinite(float(rv))
                    ):
                        errors.append(
                            f"factors[{fname!r}] invalid conditional_icir_by_regime[{rk!r}]={rv!r}; "
                            "expected finite number or null"
                        )
        if "conditional_audit_meta" in entry and entry["conditional_audit_meta"] is not None:
            if not isinstance(entry["conditional_audit_meta"], Mapping):
                errors.append(
                    f"factors[{fname!r}] invalid conditional_audit_meta; expected object or null"
                )
    return errors


def _evaluate_factor_lifecycle(
    ic_series: pd.Series,
    *,
    watchlist_months: int = 12,
    retire_months: int = 24,
    min_ic: float = 0.0,
    min_ir: float = 0.25,
    periods_per_month: int = 21,
    horizon: int = 1,
    settle_lag: int = 0,
) -> LifecycleStatusResult:
    """Evaluate a factor's causal rolling OOS lifecycle state.

    Parameters
    ----------
    ic_series : pd.Series
        Daily (or periodic) IC series oriented in the factor's active direction.
    horizon : int, default 1
        Forward-return horizon (in observation steps) of ``ic_series``.
    settle_lag : int, default 0
        Causal shift applied before computing rolling statistics so unsettled
        forward-return ICs cannot leak into the lifecycle state. Set
        ``settle_lag=entry_shift + horizon`` when passing freshly computed
        forward-looking ICs (``audit_factor_admission`` sets this automatically).
    """
    watchlist_months = validate_int(watchlist_months, "watchlist_months", min_value=1)
    retire_months = validate_int(retire_months, "retire_months", min_value=watchlist_months + 1)
    periods_per_month = validate_int(periods_per_month, "periods_per_month", min_value=1)
    horizon = validate_int(horizon, "horizon", min_value=1)
    settle_lag = validate_int(settle_lag, "settle_lag", min_value=0)
    min_ic = validate_float(min_ic, "min_ic")
    min_ir = validate_float(min_ir, "min_ir")

    ic_sorted = validate_and_sort_time_series(ic_series, "ic_series", allow_inf=True, expected_type="series")
    if settle_lag > 0:
        ic_sorted = ic_sorted.shift(settle_lag)
        post_settle = ic_sorted.iloc[settle_lag:]
    else:
        post_settle = ic_sorted
    post_settle_num = post_settle.astype(np.float64).replace([np.inf, -np.inf], np.nan)
    clean = post_settle_num.dropna()
    if len(clean) == 0:
        empty_hist = pd.Series(dtype=object, name="lifecycle_state")
        return LifecycleStatusResult(
            current_state="WATCHLIST",
            state_history=empty_hist,
            trailing_12m_ic=0.0,
            trailing_12m_ir=0.0,
            trailing_24m_ic=0.0,
            trailing_24m_ir=0.0,
            consecutive_weak_months=0,
        )

    w12 = watchlist_months * periods_per_month
    w24 = retire_months * periods_per_month
    ann_scale = np.sqrt(12.0 * float(periods_per_month) / float(horizon))

    def _safe_roll_ir(mean_s: pd.Series, std_s: pd.Series) -> pd.Series:
        m_arr = mean_s.to_numpy(dtype=np.float64)
        s_arr = std_s.to_numpy(dtype=np.float64)
        out = np.full(m_arr.shape, np.nan, dtype=np.float64)
        valid_std = np.isfinite(m_arr) & np.isfinite(s_arr) & (s_arr > 1e-12)
        out[valid_std] = (m_arr[valid_std] / s_arr[valid_std]) * ann_scale
        zero_std = np.isfinite(m_arr) & np.isfinite(s_arr) & (s_arr <= 1e-12)
        out[zero_std & (m_arr > 0.0)] = math.inf
        out[zero_std & (m_arr < 0.0)] = -math.inf
        out[zero_std & (m_arr == 0.0)] = 0.0
        return pd.Series(out, index=mean_s.index)

    roll12_mean = clean.rolling(w12, min_periods=max(5, periods_per_month)).mean()
    roll12_std = clean.rolling(w12, min_periods=max(5, periods_per_month)).std(ddof=1)
    roll12_ir = _safe_roll_ir(roll12_mean, roll12_std)

    roll24_mean = clean.rolling(w24, min_periods=max(10, w12)).mean()
    roll24_std = clean.rolling(w24, min_periods=max(10, w12)).std(ddof=1)
    roll24_ir = _safe_roll_ir(roll24_mean, roll24_std)

    states: list[FactorLifecycleState] = []
    for idx in range(len(clean)):
        m12 = float(roll12_mean.iloc[idx]) if np.isfinite(roll12_mean.iloc[idx]) else 0.0
        raw_ir12 = float(roll12_ir.iloc[idx])
        ir12 = raw_ir12 if not math.isnan(raw_ir12) else 0.0
        has_24 = idx + 1 >= w24 and np.isfinite(roll24_mean.iloc[idx])
        m24 = float(roll24_mean.iloc[idx]) if has_24 else m12
        raw_ir24 = float(roll24_ir.iloc[idx])
        ir24 = raw_ir24 if (has_24 and not math.isnan(raw_ir24)) else ir12

        ok12 = (m12 > min_ic) and (ir12 >= min_ir)
        ok24 = (m24 > min_ic) and (ir24 >= min_ir)

        # Never promote to ACTIVE before a full watchlist_months window has elapsed.
        if idx + 1 < w12:
            state: FactorLifecycleState = "WATCHLIST"
        elif ok12:
            state = "ACTIVE"
        elif has_24 and not ok24:
            state = "RETIRED"
        elif m12 <= min_ic and ir24 < min_ir:
            state = "DORMANT"
        else:
            state = "WATCHLIST"
        states.append(state)

    hist = pd.Series(states, index=clean.index, name="lifecycle_state")

    weak_periods = 0
    for st in reversed(states):
        if st != "ACTIVE":
            weak_periods += 1
        else:
            break
    weak_months = weak_periods // periods_per_month

    last_m12 = float(roll12_mean.iloc[-1]) if np.isfinite(roll12_mean.iloc[-1]) else 0.0
    last_ir12_raw = float(roll12_ir.iloc[-1])
    last_ir12 = last_ir12_raw if not math.isnan(last_ir12_raw) else 0.0
    last_m24 = float(roll24_mean.iloc[-1]) if np.isfinite(roll24_mean.iloc[-1]) else last_m12
    last_ir24_raw = float(roll24_ir.iloc[-1])
    last_ir24 = last_ir24_raw if not math.isnan(last_ir24_raw) else last_ir12

    final_state: FactorLifecycleState = states[-1]
    # Anti-NaN-compression dead-tail check on the uncompressed post-settle calendar:
    # if a factor stops emitting valid ICs for months, dropna() must not keep it ACTIVE.
    n_cal = len(post_settle_num)
    w6 = max(1, (watchlist_months // 2) * periods_per_month)
    if n_cal >= w6:
        valid_6m = float(post_settle_num.iloc[-w6:].notna().mean())
        if valid_6m < 0.25:
            final_state = "RETIRED"
    if n_cal >= w12 and final_state == "ACTIVE":
        valid_12m = float(post_settle_num.iloc[-w12:].notna().mean())
        if valid_12m < 0.50:
            final_state = "DORMANT"

    return LifecycleStatusResult(
        current_state=final_state,
        state_history=hist,
        trailing_12m_ic=last_m12,
        trailing_12m_ir=last_ir12,
        trailing_24m_ic=last_m24,
        trailing_24m_ir=last_ir24,
        consecutive_weak_months=int(weak_months),
    )


def _daily_rank_ic(
    factor: pd.DataFrame,
    fwd_ret: pd.DataFrame,
    eligible: pd.DataFrame,
    *,
    min_cross_section: int = 10,
) -> pd.Series:
    """Compute daily Spearman Rank IC via canonical statistics._vectorized_masked_corr."""
    f_arr = factor.to_numpy(dtype=np.float64, copy=False)
    r_arr = fwd_ret.to_numpy(dtype=np.float64, copy=False)
    e_arr = eligible.to_numpy(dtype=bool, copy=False)
    joint_mask = e_arr & np.isfinite(f_arr) & np.isfinite(r_arr)
    keep_rows = joint_mask.sum(axis=1) >= min_cross_section
    if not bool(keep_rows.any()):
        return pd.Series(dtype=np.float64)

    corrs = _vectorized_masked_corr(
        f_arr[keep_rows],
        r_arr[keep_rows],
        joint_mask[keep_rows],
        method="rank",
    )
    return pd.Series(corrs, index=factor.index[keep_rows], dtype=np.float64).dropna()


def _max_pairwise_spearman_corr(
    candidate: pd.DataFrame,
    library: Mapping[str, pd.DataFrame],
    eligible: pd.DataFrame,
    *,
    min_cross_section: int = 10,
    use_abs_daily: bool = True,
    min_overlap_dates: int = 0,
) -> float:
    """Compute max cross-sectional Spearman corr against each library factor.

    When ``use_abs_daily=True`` (default), uses ``max(|mean(r_t)|, mean(|r_t|))``
    so regime-flipping duplicates (``+0.95`` in H1 and ``-0.95`` in H2) cannot
    cancel out to ``0.0``. When ``min_overlap_dates > 0`` and valid overlap days
    fall below ``min_overlap_dates``, fails closed by returning ``1.0``.
    """
    max_corr = 0.0
    for lib_df in library.values():
        c_dates = (
            candidate.index.intersection(lib_df.index)
            .intersection(eligible.index)
            .sort_values()
        )
        c_assets = candidate.columns.intersection(lib_df.columns).intersection(eligible.columns)
        if len(c_dates) == 0 or len(c_assets) == 0:
            if min_overlap_dates > 0:
                return 1.0
            continue
        f_sub = candidate.reindex(index=c_dates, columns=c_assets)
        l_sub = lib_df.reindex(index=c_dates, columns=c_assets)
        e_arr = validate_and_reindex_eligible(eligible, c_dates, c_assets, "eligible")
        e_sub = pd.DataFrame(e_arr, index=c_dates, columns=c_assets)
        daily_corr = _daily_rank_ic(f_sub, l_sub, e_sub, min_cross_section=min_cross_section)
        if len(daily_corr) < min_overlap_dates:
            return 1.0
        if len(daily_corr) > 0:
            mean_signed = abs(float(daily_corr.mean()))
            if use_abs_daily:
                mean_abs = float(daily_corr.abs().mean())
                eff = max(mean_signed, mean_abs)
            else:
                eff = mean_signed
            if math.isfinite(eff) and eff > max_corr:
                max_corr = eff
    return max_corr


def _rank_gaussian_1d(values: np.ndarray) -> np.ndarray:
    """Map a 1D finite array to van der Waerden normal scores (outlier-immune, tie-invariant)."""
    n = values.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if is_constant_1d(values):
        return np.zeros(n, dtype=np.float64)
    r2 = average_rank_times_two(values).astype(np.float64)
    # u = (average_rank - 0.5) / n = (r2 - 1.0) / (2 * n), strictly inside (0, 1)
    u = np.clip((r2 - 1.0) / (2.0 * float(n)), 1e-12, 1.0 - 1e-12)
    return np.array([norm_ppf(float(ui)) for ui in u], dtype=np.float64)


def _max_library_r2(
    candidate: pd.DataFrame,
    library: Mapping[str, pd.DataFrame],
    eligible: pd.DataFrame,
    *,
    min_cross_section: int = 10,
    min_overlap_dates: int = 0,
) -> float:
    """Compute time-averaged cross-sectional multivariate R^2 of candidate against active library peers.

    Catches linear-combination clones (e.g. 0.58*B1 + 0.58*B2 + 0.58*B3) whose
    pairwise correlations stay below max_library_corr while multivariate R^2 -> 1.0.
    Uses the per-date active subset of library peers (>= 2 peers) so a younger or
    sparser library factor cannot blind R^2 detection against older dense peers.
    """
    lib_list = list(library.values())
    if len(lib_list) < 2:
        return 0.0

    c_dates = candidate.index.intersection(eligible.index).sort_values()
    c_assets = candidate.columns.intersection(eligible.columns)
    if len(c_dates) == 0 or len(c_assets) == 0:
        return 1.0 if min_overlap_dates > 0 else 0.0

    cand_arr = candidate.reindex(index=c_dates, columns=c_assets).to_numpy(dtype=np.float64, copy=False)
    e_arr = validate_and_reindex_eligible(eligible, c_dates, c_assets, "eligible")
    lib_arrs = [
        lib_df.reindex(index=c_dates, columns=c_assets).to_numpy(dtype=np.float64, copy=False)
        for lib_df in lib_list
    ]

    r2_vals: list[float] = []
    for t in range(len(c_dates)):
        base_valid = e_arr[t] & np.isfinite(cand_arr[t])
        if int(base_valid.sum()) < max(min_cross_section, 4):
            continue
        # Rank library peers by finite overlap on date t and greedily keep active peers
        # without collapsing the cross-section below max(min_cross_section, k_kept + 2).
        peer_masks: list[tuple[int, int, np.ndarray]] = []
        for j, la in enumerate(lib_arrs):
            m_j = base_valid & np.isfinite(la[t])
            cnt_j = int(m_j.sum())
            if cnt_j >= min_cross_section:
                peer_masks.append((cnt_j, j, m_j))
        if len(peer_masks) < 2:
            continue
        peer_masks.sort(key=lambda item: (-item[0], item[1]))
        kept_indices: list[int] = []
        valid = base_valid
        for _, j, m_j in peer_masks:
            next_valid = valid & m_j
            next_k = len(kept_indices) + 1
            if int(next_valid.sum()) >= max(min_cross_section, next_k + 2):
                valid = next_valid
                kept_indices.append(j)
        if len(kept_indices) < 2:
            continue
        idx = np.flatnonzero(valid)
        y = _rank_gaussian_1d(cand_arr[t, idx])
        y = y - float(y.mean())
        ss_tot = float(np.dot(y, y))
        if ss_tot <= 1e-12:
            continue
        X = np.column_stack([_rank_gaussian_1d(lib_arrs[j][t, idx]) for j in kept_indices])
        X = X - X.mean(axis=0, keepdims=True)
        coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        if not np.all(np.isfinite(coef)):
            continue
        resid = y - X @ coef
        ss_res = float(np.dot(resid, resid))
        r2_t = max(0.0, min(1.0, 1.0 - ss_res / ss_tot))
        r2_vals.append(r2_t)

    if len(r2_vals) < min_overlap_dates:
        return 1.0
    if not r2_vals:
        return 0.0
    return float(np.mean(r2_vals))


def _phase_averaged_non_overlapping_stats_full(
    daily_ic: pd.Series,
    horizon: int,
    *,
    calendar_index: pd.Index | None = None,
    use_student_t: bool = True,
) -> tuple[float, float, float, float, float, int, tuple[float, ...]]:
    """Compute calendar-aligned, start-date-invariant non-overlapping stats across all phases.

    Returns
    -------
    tuple
        ``(med_icir, med_h1, med_h2, med_t, p_val, med_n, median_3seg_means)``
        where ``p_val`` uses exact Student-t (``df = max(med_n - 1, 1)``) when
        ``use_student_t=True`` and ``median_3seg_means`` gives the median mean IC
        across 3 contiguous segments (for regime-scoped stability checks).
    """
    if calendar_index is not None and len(calendar_index) > 0 and len(daily_ic) > 0:
        aligned_ic = daily_ic.reindex(calendar_index)
    else:
        aligned_ic = daily_ic

    n_total = len(aligned_ic)
    if n_total < 4:
        return 0.0, 0.0, 0.0, 0.0, 1.0, 0, ()

    ann_factor = math.sqrt(252.0 / float(horizon))
    icirs: list[float] = []
    h1s: list[float] = []
    h2s: list[float] = []
    tstats: list[float] = []
    ns: list[int] = []
    seg0s: list[float] = []
    seg1s: list[float] = []
    seg2s: list[float] = []

    n_phases = min(horizon, n_total)
    for phase in range(n_phases):
        sub_raw = aligned_ic.iloc[phase::horizon]
        sub = sub_raw.dropna()
        m = len(sub)
        if m < 4:
            continue
        mu = float(sub.mean())
        sd = float(sub.std(ddof=1))
        if sd > 1e-12:
            icir_p = (mu / sd) * ann_factor
            t_p = (mu / sd) * math.sqrt(float(m))
        elif mu > 1e-12:
            icir_p = math.inf
            t_p = math.inf
        elif mu < -1e-12:
            icir_p = -math.inf
            t_p = -math.inf
        else:
            icir_p = 0.0
            t_p = 0.0
        # Split on calendar positions (not compressed dropna positions) so dead H2/H1
        # periods cannot be hidden by dropping constant/NaN dates.
        m_cal = len(sub_raw)
        mid_cal = m_cal // 2
        h1_raw = sub_raw.iloc[:mid_cal]
        h2_raw = sub_raw.iloc[mid_cal:]
        h1_valid = int(h1_raw.notna().sum())
        h2_valid = int(h2_raw.notna().sum())
        if calendar_index is not None:
            min_h1 = max(1, int(math.ceil(0.25 * len(h1_raw)))) if len(h1_raw) > 0 else 1
            min_h2 = max(1, int(math.ceil(0.25 * len(h2_raw)))) if len(h2_raw) > 0 else 1
            h1_val = float(h1_raw.fillna(0.0).mean()) if h1_valid >= min_h1 else 0.0
            h2_val = float(h2_raw.fillna(0.0).mean()) if h2_valid >= min_h2 else 0.0
        else:
            h1_val = float(h1_raw.dropna().mean()) if h1_valid > 0 else 0.0
            h2_val = float(h2_raw.dropna().mean()) if h2_valid > 0 else 0.0
        icirs.append(icir_p)
        h1s.append(h1_val)
        h2s.append(h2_val)
        tstats.append(t_p)
        ns.append(m)
        if m >= 6 and m_cal >= 6:
            raw_arr = sub_raw.to_numpy(dtype=np.float64, copy=False)
            cal_splits = np.array_split(raw_arr, 3)
            if calendar_index is not None:
                s_vals = []
                for sp in cal_splits:
                    if sp.size == 0:
                        s_vals.append(0.0)
                    else:
                        fin = np.isfinite(sp)
                        min_sp = max(1, int(math.ceil(0.25 * sp.size)))
                        s_vals.append(
                            float(np.mean(np.where(fin, sp, 0.0)))
                            if int(fin.sum()) >= min_sp
                            else 0.0
                        )
                seg0s.append(s_vals[0])
                seg1s.append(s_vals[1])
                seg2s.append(s_vals[2])
            else:
                s0 = cal_splits[0][np.isfinite(cal_splits[0])]
                s1 = cal_splits[1][np.isfinite(cal_splits[1])]
                s2 = cal_splits[2][np.isfinite(cal_splits[2])]
                seg0s.append(float(np.mean(s0)) if s0.size > 0 else 0.0)
                seg1s.append(float(np.mean(s1)) if s1.size > 0 else 0.0)
                seg2s.append(float(np.mean(s2)) if s2.size > 0 else 0.0)

    if not icirs:
        return 0.0, 0.0, 0.0, 0.0, 1.0, 0, ()

    med_icir = float(np.median(icirs))
    med_h1 = float(np.median(h1s))
    med_h2 = float(np.median(h2s))
    med_t = float(np.median(tstats))
    med_n = int(round(float(np.median(ns))))
    if math.isinf(med_t):
        p_val = 0.0
    elif use_student_t:
        df = max(float(med_n) - 1.0, 1.0)
        p_val = float(student_t_two_sided_pvalue(med_t, df))
    else:
        p_val = float(math.erfc(abs(med_t) / math.sqrt(2.0)))

    seg_means = (
        (float(np.median(seg0s)), float(np.median(seg1s)), float(np.median(seg2s)))
        if seg0s
        else ()
    )
    return med_icir, med_h1, med_h2, med_t, p_val, med_n, seg_means


def _phase_averaged_non_overlapping_stats(
    daily_ic: pd.Series,
    horizon: int,
    *,
    calendar_index: pd.Index | None = None,
    use_student_t: bool = True,
) -> tuple[float, float, float, float, float]:
    """Compute start-date-invariant non-overlapping stats across all ``horizon`` phases."""
    med_icir, med_h1, med_h2, med_t, p_val, _, _ = _phase_averaged_non_overlapping_stats_full(
        daily_ic,
        horizon,
        calendar_index=calendar_index,
        use_student_t=use_student_t,
    )
    return med_icir, med_h1, med_h2, med_t, p_val


def _spearman_monotonicity(values: np.ndarray) -> float:
    """Compute Spearman rank correlation of a 1D quantile metric vector vs [1..Q] (pure NumPy)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 2 or not np.all(np.isfinite(arr)):
        return float("nan")
    if is_constant_1d(arr):
        return 0.0
    ranks_x = np.arange(1, arr.size + 1, dtype=np.float64)
    ranks_y = average_rank_times_two(arr).astype(np.float64) * 0.5
    dx = ranks_x - ranks_x.mean()
    dy = ranks_y - ranks_y.mean()
    denom = float(np.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))
    if denom <= 1e-15:
        return 0.0
    return float(np.clip(np.sum(dx * dy) / denom, -1.0, 1.0))


def _compute_robust_half_life(
    delayed_ics: dict[int, float],
    *,
    direction: Literal[1, -1],
) -> float:
    """Compute half-life delegating to ``research.discrete_half_life(allow_delayed_onset=True)``."""
    lags = sorted(delayed_ics.keys())
    if not lags:
        return 0.0

    hl_res = discrete_half_life(
        delayed_ics,
        direction=direction,
        allow_interpolation=True,
        allow_delayed_onset=True,
    )
    if hl_res.half_life is not None and np.isfinite(hl_res.half_life):
        return float(hl_res.half_life)
    if hl_res.reason == "NOT_REACHED":
        return float(max(lags))
    return 0.0


def _build_mtm_returns(
    close: pd.DataFrame,
    *,
    carry_post_delist_nan: bool = False,
) -> pd.DataFrame:
    """Vectorized daily MTM returns that ffill internal suspensions and never mask persistent zeros.

    If a stock's price drops to ``<= 0`` permanently (no later strictly positive quote),
    the transition day records ``-1.0``. By default (``carry_post_delist_nan=False``),
    rows after the last strictly positive quote remain ``NaN`` (except the single ``-1.0``
    transition day). When ``carry_post_delist_nan=True`` (used by Gate 6 long-only portfolio
    simulation), non-terminal post-delisting rows carry ``0.0`` MTM return until the next
    rebalance exits the position via ``eligible=False``, preventing a single mid-window
    delisting/merger from aborting a multi-year NAV path with ``MISSING_HELD_RETURN``.
    """
    arr = close.to_numpy(dtype=np.float64, copy=False)
    n_rows, n_cols = arr.shape
    ret = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return pd.DataFrame(ret, index=close.index, columns=close.columns)

    pos = np.isfinite(arr) & (arr > 0.0)
    has_pos = pos.any(axis=0)
    if not bool(has_pos.any()):
        return pd.DataFrame(ret, index=close.index, columns=close.columns)

    row_idx = np.arange(n_rows, dtype=np.int64)[:, None]
    col_idx = np.arange(n_cols, dtype=np.int64)[None, :]

    # Index of the most recent strictly positive quote at or before row i (-1 if none yet)
    seen_idx = np.maximum.accumulate(np.where(pos, row_idx, -1), axis=0)
    prev_idx = np.full((n_rows, n_cols), -1, dtype=np.int64)
    if n_rows > 1:
        prev_idx[1:, :] = seen_idx[:-1, :]
    has_prev = prev_idx >= 0
    safe_prev = np.maximum(prev_idx, 0)
    prev_price = np.where(has_prev, arr[safe_prev, col_idx], np.nan)

    # Last strictly positive row per column (for columns with at least one positive quote)
    last_pos = np.where(
        has_pos,
        (n_rows - 1) - np.argmax(pos[::-1, :], axis=0),
        -1,
    )[None, :]

    # 1. Strictly positive quote with a prior positive quote -> exact MTM return
    m_pos = pos & has_prev
    ret[m_pos] = arr[m_pos] / prev_price[m_pos] - 1.0

    # 2. Internal suspension (strictly positive quote appears later) -> 0% MTM return
    m_susp = (~pos) & has_prev & (row_idx < last_pos)
    ret[m_susp] = 0.0

    # 3. After the last positive quote: first persistent <= 0 records a single -100% loss
    m_term_cand = (~pos) & has_prev & (row_idx >= last_pos) & np.isfinite(arr) & (arr <= 0.0)
    m_first_term = m_term_cand & (np.cumsum(m_term_cand, axis=0) == 1)
    ret[m_first_term] = -1.0

    # 4. Optional post-delisting MTM carry for held positions until next rebalance exits
    if carry_post_delist_nan:
        m_post_delist = (~pos) & has_prev & (row_idx > last_pos) & (~m_first_term)
        ret[m_post_delist] = 0.0

    return pd.DataFrame(ret, index=close.index, columns=close.columns)


def _neutralize_for_gate7(
    factor: pd.DataFrame,
    eligible: pd.DataFrame,
    *,
    style_controls: Mapping[str, pd.DataFrame] | None = None,
    industry: pd.DataFrame | None = None,
    min_cross_section: int = 10,
    robust_rank: bool = True,
    include_nonlinear_styles: bool = True,
) -> pd.DataFrame:
    """Cross-sectional OLS neutralization via Frisch-Waugh-Lovell (FWL) projection.

    Demeans ``factor`` and continuous ``style_controls`` within each industry group first
    (using ``np.bincount``), then solves the reduced ``k``-column OLS problem. Mathematically
    identical to full one-hot industry+style OLS (to ~1e-14) while ~45x faster on Full-A panels.
    """
    dates = factor.index
    assets = factor.columns
    f_arr = factor.to_numpy(dtype=np.float64, copy=False)
    e_arr = eligible.to_numpy(dtype=bool, copy=False)

    style_arrs: list[np.ndarray] = []
    if style_controls:
        for s_df in style_controls.values():
            style_arrs.append(
                s_df.reindex(index=dates, columns=assets).to_numpy(dtype=np.float64, copy=False)
            )
    ind_arr = (
        industry.reindex(index=dates, columns=assets).to_numpy(dtype=object, copy=False)
        if industry is not None
        else None
    )

    out = np.full_like(f_arr, np.nan)
    n_t = f_arr.shape[0]

    for t in range(n_t):
        valid = e_arr[t] & np.isfinite(f_arr[t])
        for sa in style_arrs:
            valid &= np.isfinite(sa[t])
        if ind_arr is not None:
            ind_row = ind_arr[t]
            valid &= pd.notna(ind_row)
        idx = np.flatnonzero(valid)
        n = idx.size
        if n < min_cross_section:
            continue

        if robust_rank:
            y = _rank_gaussian_1d(f_arr[t, idx])
        else:
            y = f_arr[t, idx].astype(np.float64, copy=True)
        y_orig_sd = float(np.std(y, ddof=0))
        if not math.isfinite(y_orig_sd) or y_orig_sd <= 1e-12 or is_constant_1d(y):
            continue

        x_cols: list[np.ndarray] = []
        base_z_styles: list[np.ndarray] = []
        for sa in style_arrs:
            sc = _rank_gaussian_1d(sa[t, idx]) if robust_rank else sa[t, idx].astype(np.float64, copy=True)
            x_cols.append(sc)
            if robust_rank:
                base_z_styles.append(sc)
            else:
                sc_sd = float(np.std(sc, ddof=0))
                if sc_sd > 1e-12 and not is_constant_1d(sc):
                    base_z_styles.append((sc - float(np.mean(sc))) / sc_sd)
            if include_nonlinear_styles:
                if robust_rank:
                    # Hermite H_2(z) = z^2 - 1 + RankGauss(|z|) annihilate symmetric unimodal style shells
                    x_cols.append(sc * sc - 1.0)
                    x_cols.append(_rank_gaussian_1d(np.abs(sc)))
                else:
                    sc_sd = float(np.std(sc, ddof=0))
                    if sc_sd > 1e-12 and not is_constant_1d(sc):
                        sc_z = (sc - float(np.mean(sc))) / sc_sd
                        x_cols.append(sc_z * sc_z - 1.0)
        if include_nonlinear_styles and 2 <= len(base_z_styles) <= 6:
            n_pairs = len(base_z_styles) * (len(base_z_styles) - 1) // 2
            if n >= min_cross_section + len(x_cols) + n_pairs + 2:
                for i_s in range(len(base_z_styles)):
                    for j_s in range(i_s + 1, len(base_z_styles)):
                        x_cols.append(base_z_styles[i_s] * base_z_styles[j_s])
        X = np.column_stack(x_cols) if x_cols else None
        k_eff = X.shape[1] if X is not None else 0

        if ind_arr is not None:
            cats, inv = np.unique(ind_row[idx].astype(str), return_inverse=True)
            n_g = cats.size
            if n <= n_g + k_eff:
                continue
            counts = np.bincount(inv, minlength=n_g).astype(np.float64)
            y -= (np.bincount(inv, weights=y, minlength=n_g) / counts)[inv]
            if X is not None:
                X = X.copy()
                for c in range(k_eff):
                    xc_mean = np.bincount(inv, weights=X[:, c], minlength=n_g) / counts
                    X[:, c] -= xc_mean[inv]
        else:
            if n <= 1 + k_eff:
                continue
            y -= y.mean()
            if X is not None:
                X = X - X.mean(axis=0, keepdims=True)

        if X is not None and k_eff > 0:
            coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
            if not np.all(np.isfinite(coef)):
                continue
            resid = y - X @ coef
        else:
            resid = y
        # Guard against float64 roundoff amplification when factor is collinear with controls.
        resid_sd = float(np.std(resid, ddof=0))
        if not math.isfinite(resid_sd) or resid_sd <= 1e-10 * max(1.0, y_orig_sd):
            continue
        out[t, idx] = resid

    return pd.DataFrame(out, index=dates, columns=assets)


def _evaluate_long_only_gate(
    factor_oriented: pd.DataFrame,
    close: pd.DataFrame,
    eligible: pd.DataFrame,
    *,
    entry_shift: int,
    primary_horizon: int,
    rebalance_every: int,
    n_groups: int,
    buy_cost_bps: float,
    sell_cost_bps: float,
    periods_per_year: int = 252,
    execution_price: pd.DataFrame | None = None,
    benchmark_returns: pd.Series | None = None,
    tradable: pd.DataFrame | None = None,
    sell_tradable: pd.DataFrame | None = None,
    n_tranches: int = 1,
    precomputed_asset_returns: pd.DataFrame | None = None,
) -> tuple[float, float, float, float, float, tuple[float, ...]]:
    """Run canonical net-of-cost quantile portfolios and extract long-only diagnostics."""
    price_panel = execution_price if execution_price is not None else close
    if precomputed_asset_returns is not None:
        asset_returns = precomputed_asset_returns.reindex(
            index=price_panel.index, columns=price_panel.columns
        )
    else:
        asset_returns = _build_mtm_returns(price_panel, carry_post_delist_nan=True)
    valid_dates = asset_returns.index[1:]
    if len(valid_dates) < max(20, primary_horizon + entry_shift + 2):
        nan = float("nan")
        return nan, nan, nan, nan, nan, ()

    f_sub = factor_oriented.reindex(index=valid_dates)
    r_sub = asset_returns.reindex(index=valid_dates)
    e_raw = validate_and_reindex_eligible(eligible, valid_dates, close.columns, "eligible")
    px_pos = price_panel.reindex(index=valid_dates, columns=close.columns) > 0.0
    e_sub = (
        pd.DataFrame(e_raw, index=valid_dates, columns=close.columns)
        & r_sub.notna()
        & px_pos.fillna(False)
    )

    if benchmark_returns is not None:
        bench_sorted = validate_and_sort_time_series(benchmark_returns, "benchmark_returns", expected_type="series")
        bench_reindexed = bench_sorted.reindex(valid_dates).astype(np.float64)
        finite_overlap = (
            float(np.isfinite(bench_reindexed.to_numpy(dtype=np.float64, copy=False)).mean())
            if len(valid_dates) > 0
            else 0.0
        )
        if finite_overlap < 0.50:
            raise ValueError(
                f"Parameter 'benchmark_returns' covers only {finite_overlap:.1%} of evaluation dates "
                "(minimum 50% finite overlap required; check date alignment)."
            )
        # Preserve internal gaps so factor_portfolios propagates BENCHMARK_GAP fail-closed
        # rather than fabricating 0.0% benchmark returns on missing dates.
        bench = bench_reindexed
    else:
        bench = r_sub.where(e_sub).mean(axis=1).fillna(0.0)

    blocked_df: pd.DataFrame | None = None
    if tradable is not None:
        tr_arr = validate_and_reindex_eligible(tradable, valid_dates, close.columns, "tradable")
        blocked_df = pd.DataFrame(~tr_arr, index=valid_dates, columns=close.columns)
    sell_blocked = blocked_df
    if sell_tradable is not None:
        can_exit = validate_and_reindex_eligible(
            sell_tradable, valid_dates, close.columns, "sell_tradable"
        )
        sell_blocked = pd.DataFrame(~can_exit, index=valid_dates, columns=close.columns)

    decision_dates = pd.DatetimeIndex(valid_dates[::rebalance_every])
    if len(decision_dates) < 2:
        nan = float("nan")
        return nan, nan, nan, nan, nan, ()

    if n_tranches > 1:
        pf = staggered_factor_portfolios(
            f_sub,
            asset_returns=r_sub,
            eligible=e_sub,
            rebalance_every=rebalance_every,
            n_tranches=n_tranches,
            entry_shift=entry_shift,
            groups=n_groups,
            min_members=max(2, n_groups),
            direction="high",
            benchmark_returns=bench,
            buy_cost_bps=buy_cost_bps,
            sell_cost_bps=sell_cost_bps,
            buy_blocked=blocked_df,
            sell_blocked=sell_blocked,
        )
    else:
        pf = factor_portfolios(
            f_sub,
            asset_returns=r_sub,
            eligible=e_sub,
            decision_dates=decision_dates,
            entry_shift=entry_shift,
            groups=n_groups,
            min_members=max(2, n_groups),
            direction="high",
            benchmark_returns=bench,
            buy_cost_bps=buy_cost_bps,
            sell_cost_bps=sell_cost_bps,
            buy_blocked=blocked_df,
            sell_blocked=sell_blocked,
        )
    summary = summarize_portfolios(
        pf,
        periods_per_year=periods_per_year,
        risk_free_annual=0.0,
        min_periods=max(10, primary_horizon),
    )

    cagrs = summary["cagr"].to_numpy(dtype=np.float64)
    if cagrs.size != n_groups or not np.all(np.isfinite(cagrs)):
        nan = float("nan")
        return nan, nan, nan, nan, nan, tuple(float(x) for x in cagrs)

    n_obs = int(summary["n_periods"].iloc[-1])
    bench_tot = float(summary["benchmark_total_return"].iloc[-1])
    if n_obs > 0 and np.isfinite(bench_tot) and (1.0 + bench_tot) > 0.0:
        bench_cagr = float((1.0 + bench_tot) ** (float(periods_per_year) / float(n_obs)) - 1.0)
    elif benchmark_returns is not None:
        bench_cagr = float("nan")
    else:
        bench_cagr = float(np.nanmean(cagrs))

    bottom_cagr = float(cagrs[0])
    top_cagr = float(cagrs[-1])
    top_active_excess = top_cagr - bench_cagr
    bottom_active_excess = bottom_cagr - bench_cagr
    ls_spread = top_cagr - bottom_cagr
    mono = _spearman_monotonicity(cagrs)
    return (
        top_cagr,
        top_active_excess,
        bottom_active_excess,
        ls_spread,
        mono,
        tuple(float(x) for x in cagrs),
    )


def _compute_forward_returns_panel(
    price_panel: pd.DataFrame,
    *,
    entry_shift: int,
    horizon: int,
) -> pd.DataFrame:
    """Compute forward returns preserving internal suspensions and permanent <=0 delistings (-1.0)."""
    close_pos = price_panel.where(price_panel > 0.0)
    c_entry = close_pos.shift(-entry_shift) if entry_shift > 0 else close_pos
    c_exit = close_pos.ffill()
    last_pos_mask = close_pos.notna().iloc[::-1].cummax().iloc[::-1]
    c_exit = c_exit.where(last_pos_mask)
    perm_zero_mask = (~last_pos_mask) & price_panel.notna() & (price_panel <= 0.0)
    has_ever_pos = close_pos.notna().cummax()
    c_exit = c_exit.mask(perm_zero_mask & has_ever_pos, 0.0)
    return c_exit.shift(-(entry_shift + horizon)) / c_entry - 1.0


def _build_tradable_eligible_mask(
    eligible: pd.DataFrame,
    tradable: pd.DataFrame | None,
    price_calendar: pd.Index,
    *,
    entry_shift: int,
) -> pd.DataFrame | None:
    """Build entry-shifted ``eligible & tradable(t + entry_shift)`` mask for Gate 4 dedup."""
    if tradable is None:
        return None
    validate_wide_frame_axes(tradable, "tradable")
    common_assets = eligible.columns.intersection(tradable.columns)
    if len(common_assets) == 0:
        return pd.DataFrame(False, index=eligible.index, columns=eligible.columns, dtype=bool)
    tr_full_arr = validate_and_reindex_eligible(tradable, price_calendar, common_assets, "tradable")
    if entry_shift > 0:
        tr_entry_arr = np.zeros_like(tr_full_arr, dtype=bool)
        if entry_shift < tr_full_arr.shape[0]:
            tr_entry_arr[:-entry_shift] = tr_full_arr[entry_shift:]
    else:
        tr_entry_arr = tr_full_arr
    tr_entry_full = pd.DataFrame(tr_entry_arr, index=price_calendar, columns=common_assets, dtype=bool)
    tr_aligned = tr_entry_full.reindex(
        index=eligible.index, columns=eligible.columns, fill_value=False
    )
    e_arr = validate_and_reindex_eligible(eligible, eligible.index, eligible.columns, "eligible")
    return pd.DataFrame(
        e_arr & tr_aligned.to_numpy(dtype=bool, copy=False),
        index=eligible.index,
        columns=eligible.columns,
        dtype=bool,
    )


def _check_peer_library_dedup(
    candidate: pd.DataFrame,
    res: FactorAdmissionResult,
    peer_lib: Mapping[str, pd.DataFrame],
    eligible: pd.DataFrame,
    *,
    min_cross_section: int,
    max_library_corr: float,
    max_library_r2: float | None,
    use_abs_daily_corr: bool,
    min_overlap_dates: int,
    tradable_eligible: pd.DataFrame | None = None,
) -> FactorAdmissionResult:
    """Enforce both pairwise Spearman and multi-factor R^2 dedup on admitted peers."""
    if not peer_lib:
        return res
    peer_route = res.route
    peer_max_corr = _max_pairwise_spearman_corr(
        candidate,
        peer_lib,
        eligible,
        min_cross_section=min_cross_section,
        use_abs_daily=use_abs_daily_corr,
        min_overlap_dates=min_overlap_dates,
    )
    if tradable_eligible is not None:
        tr_peer_corr = _max_pairwise_spearman_corr(
            candidate,
            peer_lib,
            tradable_eligible,
            min_cross_section=min_cross_section,
            use_abs_daily=use_abs_daily_corr,
            min_overlap_dates=min_overlap_dates,
        )
        peer_max_corr = max(peer_max_corr, tr_peer_corr)
    peer_r2 = 0.0
    if max_library_r2 is not None and len(peer_lib) >= 2:
        peer_r2 = _max_library_r2(
            candidate,
            peer_lib,
            eligible,
            min_cross_section=min_cross_section,
            min_overlap_dates=min_overlap_dates,
        )
        if tradable_eligible is not None:
            tr_peer_r2 = _max_library_r2(
                candidate,
                peer_lib,
                tradable_eligible,
                min_cross_section=min_cross_section,
                min_overlap_dates=min_overlap_dates,
            )
            peer_r2 = max(peer_r2, tr_peer_r2)
    corr_dup = peer_max_corr >= max_library_corr
    r2_dup = max_library_r2 is not None and len(peer_lib) >= 2 and peer_r2 >= max_library_r2
    if corr_dup or r2_dup:
        detail_parts = [f"max_peer_lib_corr={peer_max_corr:.3f} (<{max_library_corr:.2f})"]
        if max_library_r2 is not None and len(peer_lib) >= 2:
            detail_parts.append(f"peer_lib_r2={peer_r2:.3f} (<{max_library_r2:.2f})")
        dup_gate = AdmissionGateCheck(
            name="gate4_low_corr_incremental",
            passed=False,
            metric_value=max(res.max_library_corr, peer_max_corr),
            threshold=max_library_corr,
            detail=f"{', '.join(detail_parts)} (duplicate of admitted {peer_route})",
        )
        return replace(
            res,
            admitted=False,
            route="REJECT",
            gates=_replace_or_append_gate(res.gates, dup_gate),
            max_library_corr=max(res.max_library_corr, peer_max_corr),
        )
    return res


def _replace_or_append_gate(
    gates: tuple[AdmissionGateCheck, ...],
    new_gate: AdmissionGateCheck,
) -> tuple[AdmissionGateCheck, ...]:
    """Replace an existing gate with the same name or append it."""
    out = list(gates)
    for idx, g in enumerate(out):
        if g.name == new_gate.name:
            out[idx] = new_gate
            return tuple(out)
    out.append(new_gate)
    return tuple(out)


def audit_factor_admission(
    factor_name: str,
    factor: pd.DataFrame,
    close: pd.DataFrame,
    *,
    eligible: pd.DataFrame,
    existing_library: Mapping[str, pd.DataFrame] | None = None,
    horizons: tuple[int, ...] = (5, 10, 20),
    primary_horizon: int = 20,
    entry_shift: int = 1,
    min_coverage: float = 0.70,
    min_cross_section: int = 10,
    min_icir: float = 0.45,
    min_half_life_days: float = 5.0,
    max_library_corr: float = 0.75,
    incremental_sharpe_delta: float | None = None,
    direction: Literal[1, -1] | None = None,
    periods_per_month: int = 21,
    require_long_only: bool = True,
    n_groups: int = 5,
    rebalance_every: int | None = None,
    buy_cost_bps: float = 15.0,
    sell_cost_bps: float = 20.0,
    min_top_active_excess: float = 0.0,
    min_long_short_spread: float = 0.0,
    min_monotonicity: float = 0.50,
    min_gate_short_avoidance: float = 0.03,
    execution_price: pd.DataFrame | None = None,
    tradable: pd.DataFrame | None = None,
    sell_tradable: pd.DataFrame | None = None,
    benchmark_returns: pd.Series | None = None,
    n_tranches: int = 1,
    stress_cost_multiplier: float | None = None,
    min_stress_top_active_excess: float = 0.0,
    style_controls: Mapping[str, pd.DataFrame] | None = None,
    industry: pd.DataFrame | None = None,
    min_neutralized_icir: float = 0.30,
    min_ic_retention: float = 0.50,
    truncated_factor: pd.DataFrame | None = None,
    pit_cutoff_date: pd.Timestamp | str | None = None,
    pit_atol: float = 1e-12,
    pit_audit_result: PitTruncationAuditResult | None = None,
    require_pit_audit: bool = False,
    use_abs_daily_corr: bool = True,
    min_overlap_dates: int = 0,
    max_top_group_drop: float | None = None,
    require_overlay_cost_pass: bool = True,
    min_overlay_active_excess: float = 0.0,
    allow_regime_scoped: bool = False,
    regime_mask: pd.Series | None = None,
    regime_label: str = "",
    min_regime_nonoverlap: int = 12,
    min_regime_tstat: float = 2.2,
    max_regime_pvalue: float = 0.05,
    max_regime_segment_share: float = 0.75,
    max_warmup_ratio: float = 0.35,
    max_pvalue: float | None = 0.05,
    min_non_overlapping_n: int = 6,
    max_segment_share: float | None = 0.75,
    max_library_r2: float | None = 0.70,
    include_nonlinear_styles: bool = True,
    min_top_vs_mid_spread: float | None = 0.0,
    liquidity: pd.DataFrame | None = None,
    min_liquid_top_active_excess: float | None = 0.0,
    liquidity_bottom_quantile: float = 0.30,
    min_liquid_active_retention: float = 0.25,
    precomputed_asset_returns: pd.DataFrame | None = None,
    profile: AdmissionProfile = "standard",
) -> FactorAdmissionResult:
    """Run the unified Gate 0-7 hard admission funnel for a candidate factor.

    All gates are strictly aligned to the same ``entry_shift`` (default ``1``:
    signal at close ``t`` enters at ``t + entry_shift`` and earns returns starting
    after ``t + entry_shift``) so IC gates and net-of-cost portfolio gates share
    identical tradable timing.
    """
    factor_name = validate_non_empty_str(factor_name, "factor_name")
    if not isinstance(profile, str) or profile not in VALID_ADMISSION_PROFILES:
        raise ValueError(
            f"profile must be one of {VALID_ADMISSION_PROFILES}, got {profile!r}"
        )
    is_ha_sparse = profile == "high_attack_sparse"
    if is_ha_sparse:
        if min_coverage == 0.70:
            min_coverage = 0.01
        if max_warmup_ratio == 0.35:
            max_warmup_ratio = 0.55
        if min_monotonicity == 0.50:
            min_monotonicity = 0.0
        if stress_cost_multiplier is None:
            stress_cost_multiplier = 2.0
        require_long_only = True
    entry_shift = validate_int(entry_shift, "entry_shift", min_value=0)
    primary_horizon = validate_int(primary_horizon, "primary_horizon", min_value=1)
    min_cross_section = validate_int(min_cross_section, "min_cross_section", min_value=2)
    if not horizons or any(
        (isinstance(h, (bool, np.bool_)) or not isinstance(h, (int, np.integer)) or int(h) < 1)
        for h in horizons
    ):
        raise ValueError(
            f"horizons must be a non-empty tuple of positive integers, got {horizons!r}"
        )
    horizons = tuple(int(h) for h in horizons)
    if direction is not None:
        direction = validate_sign(direction, "direction")
    min_coverage = validate_float(min_coverage, "min_coverage", min_value=0.0, max_inclusive=1.0)
    max_library_corr = validate_float(
        max_library_corr, "max_library_corr", min_exclusive=0.0, max_inclusive=1.0
    )
    min_icir = validate_float(min_icir, "min_icir", min_value=0.0)
    min_half_life_days = validate_float(min_half_life_days, "min_half_life_days", min_value=0.0)
    periods_per_month = validate_int(periods_per_month, "periods_per_month", min_value=1)
    n_groups = validate_int(n_groups, "n_groups", min_value=2)
    if rebalance_every is not None:
        rebalance_every = validate_int(rebalance_every, "rebalance_every", min_value=1)
    buy_cost_bps = validate_float(
        buy_cost_bps, "buy_cost_bps", min_value=0.0, max_exclusive=10000.0
    )
    sell_cost_bps = validate_float(
        sell_cost_bps, "sell_cost_bps", min_value=0.0, max_exclusive=10000.0
    )
    min_top_active_excess = validate_float(min_top_active_excess, "min_top_active_excess")
    min_long_short_spread = validate_float(min_long_short_spread, "min_long_short_spread")
    min_monotonicity = validate_float(
        min_monotonicity, "min_monotonicity", min_value=-1.0, max_inclusive=1.0
    )
    min_gate_short_avoidance = validate_float(
        min_gate_short_avoidance, "min_gate_short_avoidance", min_value=0.0
    )
    if incremental_sharpe_delta is not None:
        incremental_sharpe_delta = validate_float(
            incremental_sharpe_delta, "incremental_sharpe_delta"
        )
    n_tranches = validate_int(n_tranches, "n_tranches", min_value=1)
    if stress_cost_multiplier is not None:
        stress_cost_multiplier = validate_float(
            stress_cost_multiplier, "stress_cost_multiplier", min_exclusive=1.0
        )
    min_stress_top_active_excess = validate_float(
        min_stress_top_active_excess, "min_stress_top_active_excess"
    )
    min_neutralized_icir = validate_float(
        min_neutralized_icir, "min_neutralized_icir", min_value=0.0
    )
    min_ic_retention = validate_float(min_ic_retention, "min_ic_retention", min_value=0.0)
    pit_atol = validate_float(pit_atol, "pit_atol", min_value=0.0)
    min_overlap_dates = validate_int(min_overlap_dates, "min_overlap_dates", min_value=0)
    if max_top_group_drop is not None:
        max_top_group_drop = validate_float(
            max_top_group_drop, "max_top_group_drop", min_value=0.0
        )
    min_overlay_active_excess = validate_float(
        min_overlay_active_excess, "min_overlay_active_excess"
    )
    min_regime_nonoverlap = validate_int(
        min_regime_nonoverlap, "min_regime_nonoverlap", min_value=4
    )
    min_regime_tstat = validate_float(min_regime_tstat, "min_regime_tstat", min_value=0.0)
    max_regime_pvalue = validate_float(
        max_regime_pvalue, "max_regime_pvalue", min_exclusive=0.0, max_inclusive=1.0
    )
    max_regime_segment_share = validate_float(
        max_regime_segment_share, "max_regime_segment_share", min_exclusive=0.0, max_inclusive=1.0
    )
    max_warmup_ratio = validate_float(
        max_warmup_ratio, "max_warmup_ratio", min_value=0.0, max_inclusive=1.0
    )
    if max_pvalue is not None:
        max_pvalue = validate_float(max_pvalue, "max_pvalue", min_exclusive=0.0, max_inclusive=1.0)
    min_non_overlapping_n = validate_int(min_non_overlapping_n, "min_non_overlapping_n", min_value=1)
    if max_segment_share is not None:
        max_segment_share = validate_float(
            max_segment_share, "max_segment_share", min_exclusive=0.0, max_inclusive=1.0
        )
    if max_library_r2 is not None:
        max_library_r2 = validate_float(
            max_library_r2, "max_library_r2", min_exclusive=0.0, max_inclusive=1.0
        )
    if min_top_vs_mid_spread is not None:
        min_top_vs_mid_spread = validate_float(min_top_vs_mid_spread, "min_top_vs_mid_spread")

    validate_wide_frame_axes(factor, "factor")
    for _col, _dt in zip(factor.columns, factor.dtypes, strict=True):
        validate_real_numeric_dtype(_dt, f"factor[{_col!r}]")
    if execution_price is not None:
        validate_wide_frame_axes(execution_price, "execution_price")
        validate_numeric_frame(execution_price, "execution_price")
    if tradable is not None:
        validate_wide_frame_axes(tradable, "tradable")
    if style_controls is not None:
        for sc_name, sc_df in style_controls.items():
            validate_wide_frame_axes(sc_df, f"style_controls[{sc_name!r}]")
            validate_numeric_frame(sc_df, f"style_controls[{sc_name!r}]")
    if liquidity is not None:
        validate_wide_frame_axes(liquidity, "liquidity")
        validate_numeric_frame(liquidity, "liquidity")
    if min_liquid_top_active_excess is not None:
        min_liquid_top_active_excess = validate_float(
            min_liquid_top_active_excess, "min_liquid_top_active_excess"
        )
    liquidity_bottom_quantile = validate_float(
        liquidity_bottom_quantile, "liquidity_bottom_quantile", min_value=0.0, max_inclusive=0.50
    )
    min_liquid_active_retention = validate_float(
        min_liquid_active_retention, "min_liquid_active_retention", min_value=0.0, max_inclusive=1.0
    )
    if industry is not None:
        validate_wide_frame_axes(industry, "industry")
    validate_wide_frame_axes(close, "close")
    validate_numeric_frame(close, "close")
    validate_wide_frame_axes(eligible, "eligible")
    if benchmark_returns is not None:
        benchmark_returns = validate_and_sort_time_series(
            benchmark_returns, "benchmark_returns", expected_type="series"
        )
        if np.isinf(benchmark_returns.to_numpy(dtype=np.float64, copy=False)).any():
            raise ValueError("Parameter 'benchmark_returns' must not contain +/-inf values.")
    if existing_library is not None:
        for lib_name, lib_df in existing_library.items():
            validate_wide_frame_axes(lib_df, f"existing_library[{lib_name!r}]")
            validate_numeric_frame(lib_df, f"existing_library[{lib_name!r}]")

    # Gate 0 (optional/hard): PIT truncation causality audit
    g0: AdmissionGateCheck | None = None
    g0_pass = True
    if pit_audit_result is not None or truncated_factor is not None or require_pit_audit:
        if pit_audit_result is not None:
            pit_res = pit_audit_result
        elif truncated_factor is not None:
            cutoff_ts = validate_naive_timestamp(pit_cutoff_date, "pit_cutoff_date") if pit_cutoff_date is not None else None
            pit_res = audit_pit_truncation(
                factor,
                truncated_factor,
                cutoff_date=cutoff_ts,
                atol=pit_atol,
            )
        else:
            pit_res = None

        if pit_res is None:
            g0_pass = False
            g0 = AdmissionGateCheck(
                name="gate0_pit_causality",
                passed=False,
                metric_value=float("nan"),
                threshold=pit_atol,
                detail="require_pit_audit=True but neither truncated_factor nor pit_audit_result was provided",
            )
        else:
            g0_pass = bool(pit_res.passes)
            g0 = AdmissionGateCheck(
                name="gate0_pit_causality",
                passed=g0_pass,
                metric_value=float(pit_res.max_abs_diff),
                threshold=pit_atol,
                detail=(
                    f"is_causal={pit_res.passes}, max_abs_diff={pit_res.max_abs_diff:.3e}, "
                    f"n_changed={pit_res.n_changed_cells}/{pit_res.n_compared_cells}, "
                    f"cutoff={pit_res.cutoff_date.date() if pd.notna(pit_res.cutoff_date) else 'NaT'}"
                ),
            )

    common_dates = factor.index.intersection(close.index).intersection(eligible.index).sort_values()
    common_assets = factor.columns.intersection(close.columns).intersection(eligible.columns)
    if len(common_dates) == 0 or len(common_assets) == 0:
        raise ValueError("No overlapping dates or assets across factor, close, and eligible")

    # Compute forward returns on the FULL price calendar BEFORE intersecting with factor/eligible (#32).
    px_for_ret = execution_price if execution_price is not None else close
    close_pos_full = px_for_ret.where(px_for_ret > 0.0)
    c_entry_full = close_pos_full.shift(-entry_shift) if entry_shift > 0 else close_pos_full
    # Only fill internal suspensions (not persistent zeros) when computing exit prices.
    if sell_tradable is None:
        c_exit_full = close_pos_full.ffill()
    else:
        # A valuation mark during a halt cannot be used for a realized exit.
        sell_mask = validate_and_reindex_eligible(
            sell_tradable, px_for_ret.index, px_for_ret.columns, "sell_tradable"
        )
        c_exit_full = close_pos_full.where(sell_mask)
    last_pos_mask = close_pos_full.notna().iloc[::-1].cummax().iloc[::-1]
    c_exit_full = c_exit_full.where(last_pos_mask)
    # Preserve permanent <= 0.0 terminal delistings as 0.0 exit price (-100% return) instead of NaN.
    perm_zero_mask = (~last_pos_mask) & px_for_ret.notna() & (px_for_ret <= 0.0)
    has_ever_pos = close_pos_full.notna().cummax()
    c_exit_full = c_exit_full.mask(perm_zero_mask & has_ever_pos, 0.0)
    fwd_primary_full = c_exit_full.shift(-(entry_shift + primary_horizon)) / c_entry_full - 1.0
    daily_ret_1d_full = c_exit_full.shift(-(entry_shift + 1)) / c_entry_full - 1.0
    short_h = min(horizons)
    fwd_short_full = c_exit_full.shift(-(entry_shift + short_h)) / c_entry_full - 1.0

    # Optional regime window mask (applied after full-calendar forward returns)
    if regime_mask is not None:
        rm_sorted = validate_and_sort_label_series(regime_mask, "regime_mask")
        if not pd.api.types.is_bool_dtype(rm_sorted.dtype):
            raise TypeError(
                f"Parameter 'regime_mask' must have boolean dtype, got {rm_sorted.dtype}."
            )
        if rm_sorted.isna().any():
            raise ValueError("Parameter 'regime_mask' must not contain NaN/NA values.")
        rm_aligned = rm_sorted.reindex(common_dates, fill_value=False).to_numpy(dtype=bool)
        masked_dates = common_dates[rm_aligned]
        if len(masked_dates) == 0:
            raise ValueError("regime_mask selected zero overlapping dates")
        common_dates = masked_dates

    e_arr_al = validate_and_reindex_eligible(eligible, common_dates, common_assets, "eligible")
    e_al = pd.DataFrame(e_arr_al, index=common_dates, columns=common_assets)
    f_al = factor.reindex(index=common_dates, columns=common_assets).where(e_al)
    c_al = close.reindex(index=common_dates, columns=common_assets)

    # Trim leading rolling-warmup dates (capped by max_warmup_ratio so a factor cannot
    # cherry-pick only the last 100 days of a multi-year sample).
    valid_per_day = (e_al & f_al.notna()).sum(axis=1)
    first_valid_mask = valid_per_day >= min_cross_section
    if bool(first_valid_mask.any()):
        first_valid_pos = int(np.flatnonzero(first_valid_mask.to_numpy())[0])
        max_trim = int(math.floor(len(common_dates) * max_warmup_ratio))
        trim_pos = min(first_valid_pos, max_trim)
        if trim_pos > 0:
            f_al = f_al.iloc[trim_pos:]
            c_al = c_al.iloc[trim_pos:]
            e_al = e_al.iloc[trim_pos:]

    active_dates = f_al.index
    fwd_primary = fwd_primary_full.reindex(index=active_dates, columns=common_assets)
    fwd_short = fwd_short_full.reindex(index=active_dates, columns=common_assets)

    # Apply entry-day tradable mask consistently to Gate 2/3/7 IC evaluation when provided.
    if tradable is not None:
        tr_full_arr = validate_and_reindex_eligible(
            tradable, px_for_ret.index, common_assets, "tradable"
        )
        if entry_shift > 0:
            tr_entry_arr = np.zeros_like(tr_full_arr, dtype=bool)
            if entry_shift < tr_full_arr.shape[0]:
                tr_entry_arr[:-entry_shift] = tr_full_arr[entry_shift:]
        else:
            tr_entry_arr = tr_full_arr
        tr_entry_full = pd.DataFrame(
            tr_entry_arr, index=px_for_ret.index, columns=common_assets, dtype=bool
        )
        tr_entry_al = tr_entry_full.reindex(
            index=active_dates, columns=common_assets, fill_value=False
        )
        e_ic = e_al & tr_entry_al
    else:
        e_ic = e_al

    # Gate 1: Effective non-constant coverage (constant-0.0 days count as 0.0 coverage)
    sq = signal_quality(f_al, eligible=e_al)
    if "coverage" in sq.columns and len(sq) > 0:
        eff_cov_series = sq["coverage"].where(sq["n_unique"] >= 2, 0.0)
        mean_cov = float(eff_cov_series.mean())
    else:
        mean_cov = 0.0
    if tradable is not None:
        if entry_shift < len(active_dates):
            f_tr_sub = f_al.iloc[:-entry_shift] if entry_shift > 0 else f_al
            e_tr_sub = e_ic.iloc[:-entry_shift] if entry_shift > 0 else e_ic
            sq_tr = signal_quality(f_tr_sub, eligible=e_tr_sub)
            if "coverage" in sq_tr.columns and len(sq_tr) > 0:
                eff_cov_tr = sq_tr["coverage"].where(
                    (sq_tr["n_unique"] >= 2) | sq_tr["coverage"].isna(), 0.0
                )
                tr_cov = float(eff_cov_tr.mean())
                if not math.isfinite(tr_cov):
                    tr_cov = 0.0
                mean_cov = min(mean_cov, tr_cov)
            else:
                mean_cov = 0.0
        else:
            mean_cov = 0.0
    g1_pass = bool(np.isfinite(mean_cov) and mean_cov >= min_coverage)
    g1 = AdmissionGateCheck(
        name="gate1_coverage",
        passed=g1_pass,
        metric_value=mean_cov,
        threshold=min_coverage,
        detail=f"mean effective_coverage={mean_cov:.3f} (min {min_coverage:.2f})",
    )

    # Gate 2: Calendar-aligned all-phase non-overlapping Rank ICIR + exact Student-t p-value
    settle_lag_primary = entry_shift + primary_horizon
    cal_settled_dates = (
        active_dates[:-settle_lag_primary]
        if settle_lag_primary < len(active_dates)
        else active_dates[:0]
    )
    daily_ic = _daily_rank_ic(f_al, fwd_primary, e_ic, min_cross_section=min_cross_section)
    no_icir, first_ic, second_ic, no_tstat, no_pval, no_n, seg_means = (
        _phase_averaged_non_overlapping_stats_full(
            daily_ic,
            primary_horizon,
            calendar_index=cal_settled_dates if len(cal_settled_dates) > 0 else active_dates,
            use_student_t=True,
        )
    )
    same_sign = bool((first_ic * second_ic) > 0.0)

    if direction is not None:
        effective_direction: Literal[1, -1] = direction
    elif no_icir != 0.0 and not math.isnan(no_icir):
        effective_direction = 1 if no_icir > 0.0 else -1
    else:
        mid_ic = 0.5 * (first_ic + second_ic)
        effective_direction = 1 if (not math.isfinite(mid_ic) or mid_ic >= 0.0) else -1

    signed_no_icir = float(no_icir * float(effective_direction))
    # Always verify half-splits match effective_direction (including inferred direction, #30).
    dir_consistent = bool(
        (first_ic * float(effective_direction) > 0.0)
        and (second_ic * float(effective_direction) > 0.0)
    )
    pval_ok = True if max_pvalue is None else bool(np.isfinite(no_pval) and no_pval <= max_pvalue)
    n_ok = bool(no_n >= min_non_overlapping_n)
    seg_g2_ok = True
    if max_segment_share is not None and len(seg_means) == 3:
        oriented_segs_g2 = [m * float(effective_direction) for m in seg_means]
        pos_segs_g2 = sum(1 for s in oriented_segs_g2 if s > 0.0)
        pos_tot_g2 = sum(max(s, 0.0) for s in oriented_segs_g2)
        max_sh_g2 = (
            max(max(s, 0.0) for s in oriented_segs_g2) / pos_tot_g2
            if pos_tot_g2 > 1e-12
            else 1.0
        )
        seg_g2_ok = bool(pos_segs_g2 >= 2 and max_sh_g2 <= max_segment_share)
    g2_pass = bool(
        signed_no_icir >= min_icir
        and same_sign
        and dir_consistent
        and pval_ok
        and n_ok
        and seg_g2_ok
    )
    g2_detail = (
        f"non-overlap {primary_horizon}d (shift={entry_shift}, n={no_n}) "
        f"signed_ICIR={signed_no_icir:+.3f} "
        f"(dir={effective_direction:+d}, t={no_tstat:+.2f}, p={no_pval:.3g}), "
        f"H1_IC={first_ic:+.4f}, H2_IC={second_ic:+.4f}, same_sign={same_sign}"
    )
    if is_ha_sparse:
        g2_pass = True
        g2_detail += " [waived: high_attack_sparse]"
    g2 = AdmissionGateCheck(
        name="gate2_predictive_power",
        passed=g2_pass,
        metric_value=signed_no_icir,
        threshold=min_icir,
        detail=g2_detail,
    )

    # Gate 3: Delayed 1-day IC decay curve & half-life (strictly aligned to entry_shift & effective_direction)
    lag_grid = sorted(set((1,) + tuple(horizons) + (primary_horizon,)))
    delayed_ics: dict[int, float] = {}
    for lag in lag_grid:
        shifted_ret_full = daily_ret_1d_full.shift(-(lag - 1)) if lag > 1 else daily_ret_1d_full
        shifted_ret = shifted_ret_full.reindex(index=active_dates, columns=common_assets)
        ic_l = _daily_rank_ic(f_al, shifted_ret, e_ic, min_cross_section=min_cross_section)
        delayed_ics[lag] = float(ic_l.mean()) if len(ic_l) > 0 else 0.0

    hl_days = _compute_robust_half_life(delayed_ics, direction=effective_direction)

    # Short-horizon all-phase non-overlapping ICIR + half-split sign consistency for ENTRY_OVERLAY
    settle_lag_short = entry_shift + short_h
    cal_settled_short = (
        active_dates[:-settle_lag_short]
        if settle_lag_short < len(active_dates)
        else active_dates[:0]
    )
    short_daily_ic = _daily_rank_ic(f_al, fwd_short, e_ic, min_cross_section=min_cross_section)
    raw_short_icir, s_first, s_second, _, short_pval, short_n, short_seg_means = (
        _phase_averaged_non_overlapping_stats_full(
            short_daily_ic,
            short_h,
            calendar_index=cal_settled_short if len(cal_settled_short) > 0 else active_dates,
            use_student_t=True,
        )
    )
    short_icir = float(raw_short_icir * float(effective_direction))
    short_same_sign = bool((s_first * s_second) > 0.0)
    short_dir_consistent = bool(
        (s_first * float(effective_direction) > 0.0)
        and (s_second * float(effective_direction) > 0.0)
    )

    g3_pass = bool(hl_days >= min_half_life_days)
    g3_detail = (
        f"half_life={hl_days:.1f}d (min {min_half_life_days:.1f}d), "
        f"short_{short_h}d_ICIR={short_icir:.3f}, short_same_sign={short_same_sign}"
    )
    if is_ha_sparse:
        g3_pass = True
        g3_detail += " [waived: high_attack_sparse]"
    g3 = AdmissionGateCheck(
        name="gate3_half_life",
        passed=g3_pass,
        metric_value=hl_days,
        threshold=min_half_life_days,
        detail=g3_detail,
    )

    # Gate 4: Max library correlation (anti-sign-cancellation) + optional incremental Sharpe check
    max_corr = 0.0
    lib_r2 = 0.0
    other_lib = (
        {k: v for k, v in existing_library.items() if k != factor_name}
        if existing_library
        else {}
    )
    if other_lib:
        max_corr = _max_pairwise_spearman_corr(
            f_al,
            other_lib,
            e_al,
            min_cross_section=min_cross_section,
            use_abs_daily=use_abs_daily_corr,
            min_overlap_dates=min_overlap_dates,
        )
        if tradable is not None:
            tr_corr = _max_pairwise_spearman_corr(
                f_al,
                other_lib,
                e_ic,
                min_cross_section=min_cross_section,
                use_abs_daily=use_abs_daily_corr,
                min_overlap_dates=min_overlap_dates,
            )
            max_corr = max(max_corr, tr_corr)
        if max_library_r2 is not None and len(other_lib) >= 2:
            lib_r2 = _max_library_r2(
                f_al,
                other_lib,
                e_al,
                min_cross_section=min_cross_section,
                min_overlap_dates=min_overlap_dates,
            )
            if tradable is not None:
                tr_r2 = _max_library_r2(
                    f_al,
                    other_lib,
                    e_ic,
                    min_cross_section=min_cross_section,
                    min_overlap_dates=min_overlap_dates,
                )
                lib_r2 = max(lib_r2, tr_r2)

    inc_ok = True if incremental_sharpe_delta is None else (incremental_sharpe_delta >= 0.0)
    r2_ok = True if (max_library_r2 is None or len(other_lib) < 2) else (lib_r2 < max_library_r2)
    g4_pass = bool(max_corr < max_library_corr and r2_ok and inc_ok)
    g4 = AdmissionGateCheck(
        name="gate4_low_corr_incremental",
        passed=g4_pass,
        metric_value=max_corr,
        threshold=max_library_corr,
        detail=(
            f"max_lib_corr={max_corr:.3f} (<{max_library_corr:.2f}, abs_daily={use_abs_daily_corr})"
            + (
                f", lib_r2={lib_r2:.3f} (<{max_library_r2:.2f})"
                if (max_library_r2 is not None and len(other_lib) >= 2)
                else ""
            )
            + (
                f", delta_sharpe={incremental_sharpe_delta:+.3f}"
                if incremental_sharpe_delta is not None
                else ""
            )
        ),
    )

    # Gate 5: Horizon-adjusted & causally settled lifecycle health (calendar-aligned so
    # dead/constant trailing periods register 0.0 IC instead of being dropped via dropna).
    reindexed_daily_ic = (
        daily_ic.reindex(cal_settled_dates) if len(cal_settled_dates) > 0 else daily_ic
    )
    oriented_ic = reindexed_daily_ic.fillna(0.0) * float(effective_direction)
    settled_len = int(len(oriented_ic))
    is_short_sample = settled_len < 12 * periods_per_month
    lc = _evaluate_factor_lifecycle(
        oriented_ic,
        periods_per_month=periods_per_month,
        horizon=primary_horizon,
        settle_lag=0,
    )
    lc_state: FactorLifecycleState = lc.current_state
    dead_tail_detail = ""
    if len(cal_settled_dates) > 0:
        valid_tail = reindexed_daily_ic.notna()
        w6 = 6 * periods_per_month
        w12 = 12 * periods_per_month
        if settled_len >= w6:
            valid_6m = float(valid_tail.iloc[-w6:].mean())
            if valid_6m < 0.25:
                lc_state = "RETIRED"
                dead_tail_detail = f", trailing_6m_valid={valid_6m:.1%}"
        if settled_len >= w12 and lc_state == "ACTIVE":
            valid_12m = float(valid_tail.iloc[-w12:].mean())
            if valid_12m < 0.50:
                lc_state = "DORMANT"
                dead_tail_detail = f", trailing_12m_valid={valid_12m:.1%}"
    g5_pass = lc_state != "RETIRED"
    g5_detail = (
        f"state={lc_state}, 12m_IR={lc.trailing_12m_ir:.2f}, "
        f"24m_IR={lc.trailing_24m_ir:.2f}"
        + dead_tail_detail
        + (f", short_sample=True (settled={settled_len}d)" if is_short_sample else "")
    )
    if is_ha_sparse:
        g5_pass = True
        g5_detail += " [waived: high_attack_sparse]"
    g5 = AdmissionGateCheck(
        name="gate5_lifecycle",
        passed=g5_pass,
        metric_value=lc.trailing_12m_ir,
        threshold=0.25,
        detail=g5_detail,
    )

    # Gate 6: Net long-only quantile tradability, monotonicity & optional inverted-U guard
    top_cagr = float("nan")
    top_active = float("nan")
    bot_active = float("nan")
    ls_spread = float("nan")
    mono = float("nan")
    stress_top_active = float("nan")
    group_cagrs: tuple[float, ...] = ()
    gates_list: list[AdmissionGateCheck] = [g1, g2, g3, g4, g5]
    if g0 is not None:
        gates_list.insert(0, g0)
    f_oriented = f_al * float(effective_direction)
    exec_al = (
        execution_price.reindex(index=active_dates, columns=common_assets)
        if execution_price is not None
        else None
    )
    trad_al = (
        tradable.reindex(index=active_dates, columns=common_assets)
        if tradable is not None
        else None
    )
    mtm_full = (
        precomputed_asset_returns
        if precomputed_asset_returns is not None
        else (
            _build_mtm_returns(px_for_ret, carry_post_delist_nan=True)
            if require_long_only
            else None
        )
    )
    if require_long_only:
        reb_step = primary_horizon if rebalance_every is None else rebalance_every
        top_cagr, top_active, bot_active, ls_spread, mono, group_cagrs = _evaluate_long_only_gate(
            f_oriented,
            c_al,
            e_al,
            entry_shift=entry_shift,
            primary_horizon=primary_horizon,
            rebalance_every=reb_step,
            n_groups=n_groups,
            buy_cost_bps=buy_cost_bps,
            sell_cost_bps=sell_cost_bps,
            execution_price=exec_al,
            benchmark_returns=benchmark_returns,
            tradable=trad_al,
            sell_tradable=sell_tradable,
            n_tranches=n_tranches,
            precomputed_asset_returns=mtm_full,
        )
        stress_ok = True
        stress_gate_only_ok = True
        stress_detail = ""
        if stress_cost_multiplier is not None:
            (
                _,
                stress_top_active,
                stress_bot_active,
                _,
                _,
                stress_group_cagrs,
            ) = _evaluate_long_only_gate(
                f_oriented,
                c_al,
                e_al,
                entry_shift=entry_shift,
                primary_horizon=primary_horizon,
                rebalance_every=reb_step,
                n_groups=n_groups,
                buy_cost_bps=buy_cost_bps * stress_cost_multiplier,
                sell_cost_bps=sell_cost_bps * stress_cost_multiplier,
                execution_price=exec_al,
                benchmark_returns=benchmark_returns,
                tradable=trad_al,
                sell_tradable=sell_tradable,
                n_tranches=n_tranches,
                precomputed_asset_returns=mtm_full,
            )
            stress_ok = bool(
                np.isfinite(stress_top_active) and stress_top_active >= min_stress_top_active_excess
            )
            stress_rest_vs_q1 = (
                float(np.mean(stress_group_cagrs[1:]) - stress_group_cagrs[0])
                if len(stress_group_cagrs) >= 2 and all(np.isfinite(x) for x in stress_group_cagrs)
                else float("nan")
            )
            stress_gate_only_ok = bool(
                np.isfinite(stress_bot_active)
                and np.isfinite(stress_rest_vs_q1)
                and stress_bot_active <= -min_gate_short_avoidance
                and stress_rest_vs_q1 >= min_gate_short_avoidance
            )
            stress_detail = (
                f", {stress_cost_multiplier:.1f}x_stress_active={stress_top_active:+.2%}"
                f" (min {min_stress_top_active_excess:+.1%})"
            )

        inverted_u_ok = True
        inverted_u_detail = ""
        if max_top_group_drop is not None and len(group_cagrs) >= 2:
            q_top = group_cagrs[-1]
            q_prev = group_cagrs[-2]
            inverted_u_ok = bool(
                np.isfinite(q_top)
                and np.isfinite(q_prev)
                and q_top >= q_prev - max_top_group_drop
            )
            inverted_u_detail = (
                f", Q{n_groups}-Q{n_groups - 1}={(q_top - q_prev):+.2%} "
                f"(min -{max_top_group_drop:.2%})"
            )

        top_vs_mid_ok = True
        if min_top_vs_mid_spread is not None and len(group_cagrs) >= 3:
            mid_cagr = group_cagrs[len(group_cagrs) // 2]
            top_vs_mid_ok = bool(
                np.isfinite(group_cagrs[-1])
                and np.isfinite(mid_cagr)
                and (group_cagrs[-1] - mid_cagr) >= min_top_vs_mid_spread
            )

        liq_ok = True
        liq_gate_only_ok = True
        liq_detail = ""
        liq_panel = liquidity
        if liq_panel is None and style_controls is not None:
            _LIQ_KEYS = {
                "adv20",
                "log_adv20",
                "dollar_volume",
                "log_dollar_volume",
                "liquidity",
                "amount_20d",
            }
            for sc_name, sc_df in style_controls.items():
                if sc_name.lower() in _LIQ_KEYS:
                    liq_panel = sc_df
                    break
        if (
            liq_panel is not None
            and min_liquid_top_active_excess is not None
            and liquidity_bottom_quantile > 0.0
        ):
            liq_al = liq_panel.reindex(index=active_dates, columns=common_assets)
            liq_masked = liq_al.where(e_al)
            liq_pct = liq_masked.rank(axis=1, pct=True)
            e_liq = e_al & (liq_pct > liquidity_bottom_quantile)
            if int(e_liq.sum(axis=1).ge(max(2, n_groups)).sum()) >= max(10, primary_horizon):
                _, liq_top_active, liq_bot_active, _, _, liq_group_cagrs = _evaluate_long_only_gate(
                    f_oriented,
                    c_al,
                    e_liq,
                    entry_shift=entry_shift,
                    primary_horizon=primary_horizon,
                    rebalance_every=reb_step,
                    n_groups=n_groups,
                    buy_cost_bps=buy_cost_bps,
                    sell_cost_bps=sell_cost_bps,
                    execution_price=exec_al,
                    benchmark_returns=benchmark_returns,
                    tradable=trad_al,
                    sell_tradable=sell_tradable,
                    n_tranches=n_tranches,
                    precomputed_asset_returns=mtm_full,
                )
                liq_floor = min_liquid_top_active_excess
                if np.isfinite(top_active) and top_active > 0.02 and min_liquid_active_retention > 0.0:
                    liq_floor = max(liq_floor, min_liquid_active_retention * top_active)
                liq_ok = bool(
                    np.isfinite(liq_top_active)
                    and liq_top_active >= liq_floor
                )
                liq_rest_vs_q1 = (
                    float(np.mean(liq_group_cagrs[1:]) - liq_group_cagrs[0])
                    if len(liq_group_cagrs) >= 2 and all(np.isfinite(x) for x in liq_group_cagrs)
                    else float("nan")
                )
                full_rest_vs_q1 = (
                    float(np.mean(group_cagrs[1:]) - group_cagrs[0])
                    if len(group_cagrs) >= 2 and all(np.isfinite(x) for x in group_cagrs)
                    else float("nan")
                )
                liq_q1_floor = min_gate_short_avoidance
                if np.isfinite(full_rest_vs_q1) and full_rest_vs_q1 > 0.02 and min_liquid_active_retention > 0.0:
                    liq_q1_floor = max(liq_q1_floor, min_liquid_active_retention * full_rest_vs_q1)
                liq_gate_only_ok = bool(
                    np.isfinite(liq_bot_active)
                    and np.isfinite(liq_rest_vs_q1)
                    and liq_bot_active <= -min_gate_short_avoidance
                    and liq_rest_vs_q1 >= liq_q1_floor
                )
                liq_detail = (
                    f", ex_bot{int(round(liquidity_bottom_quantile * 100))}%_liq_active="
                    f"{liq_top_active:+.2%} (min {min_liquid_top_active_excess:+.1%})"
                )
            else:
                liq_ok = False
                liq_gate_only_ok = False
                liq_detail = (
                    f", ex_bot{int(round(liquidity_bottom_quantile * 100))}%_liq_active="
                    "INSUFFICIENT_LIQ_DATA"
                )

        g6_pass = bool(
            np.isfinite(top_active)
            and np.isfinite(ls_spread)
            and np.isfinite(mono)
            and top_active >= min_top_active_excess
            and ls_spread >= min_long_short_spread
            and mono >= min_monotonicity
            and stress_ok
            and inverted_u_ok
            and top_vs_mid_ok
            and liq_ok
        )
        g6 = AdmissionGateCheck(
            name="gate6_long_only_tradability",
            passed=g6_pass,
            metric_value=top_active if np.isfinite(top_active) else float("nan"),
            threshold=min_top_active_excess,
            detail=(
                f"Q{n_groups}_active={top_active:+.2%}, Q1_active={bot_active:+.2%}, "
                f"LS_spread={ls_spread:+.2%}, mono={mono:.2f}{stress_detail}"
                f"{inverted_u_detail}{liq_detail} "
                f"(min_active={min_top_active_excess:+.1%}, min_LS={min_long_short_spread:+.1%}, "
                f"min_mono={min_monotonicity:.2f}, tranches={n_tranches})"
            ),
        )
        gates_list.append(g6)
    else:
        g6_pass = True
        liq_gate_only_ok = True
        stress_gate_only_ok = True
        liq_panel = None

    # Gate 7 (optional): Style + industry neutralization survival
    neutralized_icir = float("nan")
    ic_retention_ratio = float("nan")
    if style_controls or industry is not None:
        f_neut = _neutralize_for_gate7(
            f_oriented,
            e_ic,
            style_controls=style_controls,
            industry=industry,
            min_cross_section=min_cross_section,
            robust_rank=True,
            include_nonlinear_styles=include_nonlinear_styles,
        )
        neut_daily_ic_raw = _daily_rank_ic(
            f_neut, fwd_primary, e_ic, min_cross_section=min_cross_section
        )
        raw_valid_dates = daily_ic.dropna().index
        neut_valid_dates = neut_daily_ic_raw.dropna().index.intersection(raw_valid_dates)
        neut_valid_ratio = (
            float(len(neut_valid_dates)) / float(len(raw_valid_dates))
            if len(raw_valid_dates) > 0
            else 0.0
        )
        # Dates where raw factor had valid IC but style neutralization collapsed to NaN
        # (collinear with style controls) carry 0.0 residual alpha rather than dropping out.
        neut_daily_ic = (
            neut_daily_ic_raw.reindex(raw_valid_dates).fillna(0.0)
            if len(raw_valid_dates) > 0
            else neut_daily_ic_raw
        )
        neut_icir_val, _, _, _, _ = _phase_averaged_non_overlapping_stats(
            neut_daily_ic,
            primary_horizon,
            calendar_index=cal_settled_dates if len(cal_settled_dates) > 0 else active_dates,
            use_student_t=True,
        )
        neutralized_icir = float(neut_icir_val)
        raw_abs_icir = abs(float(no_icir))
        ic_retention_ratio = (
            float(neutralized_icir / raw_abs_icir)
            if raw_abs_icir > 1e-12 and np.isfinite(neutralized_icir)
            else float("nan")
        )
        g7_pass = bool(
            np.isfinite(neutralized_icir)
            and np.isfinite(ic_retention_ratio)
            and neut_valid_ratio >= 0.50
            and neutralized_icir >= min_neutralized_icir
            and ic_retention_ratio >= min_ic_retention
        )
        g7_detail = (
            f"neutralized_ICIR={neutralized_icir:.3f} (min {min_neutralized_icir:.2f}), "
            f"retention={ic_retention_ratio:.1%} (min {min_ic_retention:.0%}), "
            f"neut_cov={neut_valid_ratio:.1%}"
        )
        if is_ha_sparse:
            g7_pass = True
            g7_detail += " [waived: high_attack_sparse]"
        g7 = AdmissionGateCheck(
            name="gate7_style_neutralization",
            passed=g7_pass,
            metric_value=neutralized_icir,
            threshold=min_neutralized_icir,
            detail=g7_detail,
        )
        gates_list.append(g7)

        # Short-horizon Gate 7 for ENTRY_OVERLAY so 5d pure style proxies cannot sneak in
        # and genuine 5d orthogonal timing factors are not falsely rejected by 20d decay.
        if short_h == primary_horizon:
            g7_short_pass = g7_pass
            g7_short_gate: AdmissionGateCheck | None = None
        else:
            neut_short_raw = _daily_rank_ic(
                f_neut, fwd_short, e_ic, min_cross_section=min_cross_section
            )
            short_valid_dates = short_daily_ic.dropna().index
            neut_short_valid = neut_short_raw.dropna().index.intersection(short_valid_dates)
            neut_short_cov = (
                float(len(neut_short_valid)) / float(len(short_valid_dates))
                if len(short_valid_dates) > 0
                else 0.0
            )
            neut_short_ic = (
                neut_short_raw.reindex(short_valid_dates).fillna(0.0)
                if len(short_valid_dates) > 0
                else neut_short_raw
            )
            neut_short_icir_val, _, _, _, _ = _phase_averaged_non_overlapping_stats(
                neut_short_ic,
                short_h,
                calendar_index=cal_settled_short if len(cal_settled_short) > 0 else active_dates,
                use_student_t=True,
            )
            neut_short_icir = float(neut_short_icir_val)
            raw_short_abs = abs(float(raw_short_icir))
            short_retention = (
                float(neut_short_icir / raw_short_abs)
                if raw_short_abs > 1e-12 and np.isfinite(neut_short_icir)
                else float("nan")
            )
            g7_short_pass = bool(
                np.isfinite(neut_short_icir)
                and np.isfinite(short_retention)
                and neut_short_cov >= 0.50
                and neut_short_icir >= min_neutralized_icir
                and short_retention >= min_ic_retention
            )
            g7_short_gate = AdmissionGateCheck(
                name="gate7_overlay_style_neutralization",
                passed=g7_short_pass,
                metric_value=neut_short_icir,
                threshold=min_neutralized_icir,
                detail=(
                    f"short_{short_h}d_neut_ICIR={neut_short_icir:.3f} (min {min_neutralized_icir:.2f}), "
                    f"retention={short_retention:.1%} (min {min_ic_retention:.0%}), "
                    f"neut_cov={neut_short_cov:.1%}"
                ),
            )
    else:
        g7_pass = True
        g7_short_pass = True
        g7_short_gate = None

    # Regime-scoped adaptive significance & 3-segment stability check (when enabled)
    regime_scoped_ok = False
    if allow_regime_scoped and g0_pass and g1_pass and g3_pass and g4_pass and g5_pass and g6_pass and g7_pass:
        min_icir_eff = max(
            min_icir,
            min_regime_tstat * math.sqrt(252.0 / float(primary_horizon * max(no_n, 1))),
        )
        seg_ok = False
        if len(seg_means) == 3:
            oriented_segs = [m * float(effective_direction) for m in seg_means]
            pos_segs = sum(1 for s in oriented_segs if s > 0.0)
            pos_total = sum(max(s, 0.0) for s in oriented_segs)
            max_share = (
                max(max(s, 0.0) for s in oriented_segs) / pos_total
                if pos_total > 1e-12
                else 1.0
            )
            seg_ok = bool(pos_segs >= 2 and max_share <= max_regime_segment_share)
        signed_no_tstat = float(no_tstat * float(effective_direction))
        regime_scoped_ok = bool(
            no_n >= min_regime_nonoverlap
            and signed_no_icir >= min_icir_eff
            and signed_no_tstat >= min_regime_tstat
            and np.isfinite(no_pval)
            and no_pval <= max_regime_pvalue
            and seg_ok
        )
        gates_list.append(
            AdmissionGateCheck(
                name="gate2_regime_scoped",
                passed=regime_scoped_ok,
                metric_value=signed_no_icir,
                threshold=min_icir_eff,
                detail=(
                    f"regime={regime_label or 'scoped'}, n={no_n} (min {min_regime_nonoverlap}), "
                    f"ICIR={signed_no_icir:+.3f} (min_eff={min_icir_eff:.3f}), "
                    f"t={no_tstat:+.2f}, p={no_pval:.3g}, 3seg_ok={seg_ok}"
                ),
            )
        )

    base_5_pass = g0_pass and g1_pass and g2_pass and g3_pass and g4_pass and g5_pass
    # GATE_ONLY requires Q1 to lag BOTH benchmark AND the rest of the universe (Q2..Qn),
    # preventing high-turnover uniform cost drag from masquerading as a landmine filter.
    rest_vs_q1 = (
        float(np.mean(group_cagrs[1:]) - group_cagrs[0])
        if len(group_cagrs) >= 2 and all(np.isfinite(x) for x in group_cagrs)
        else float("nan")
    )
    gate_only_ok = bool(
        require_long_only
        and base_5_pass
        and g7_pass
        and (not g6_pass)
        and liq_gate_only_ok
        and stress_gate_only_ok
        and np.isfinite(bot_active)
        and np.isfinite(rest_vs_q1)
        and bot_active <= -min_gate_short_avoidance
        and rest_vs_q1 >= min_gate_short_avoidance
    )

    short_pval_ok = True if max_pvalue is None else bool(np.isfinite(short_pval) and short_pval <= max_pvalue)
    short_n_ok = bool(short_n >= min_non_overlapping_n)
    short_seg_ok = True
    if max_segment_share is not None and len(short_seg_means) == 3:
        oriented_short_segs = [m * float(effective_direction) for m in short_seg_means]
        pos_short_segs = sum(1 for s in oriented_short_segs if s > 0.0)
        pos_short_tot = sum(max(s, 0.0) for s in oriented_short_segs)
        max_short_sh = (
            max(max(s, 0.0) for s in oriented_short_segs) / pos_short_tot
            if pos_short_tot > 1e-12
            else 1.0
        )
        short_seg_ok = bool(pos_short_segs >= 2 and max_short_sh <= max_segment_share)
    overlay_base_ok = bool(
        g0_pass
        and g1_pass
        and g4_pass
        and g5_pass
        and (not g3_pass)
        and short_icir >= min_icir
        and short_same_sign
        and short_dir_consistent
        and short_pval_ok
        and short_n_ok
        and short_seg_ok
    )
    if overlay_base_ok and g7_short_gate is not None:
        gates_list.append(g7_short_gate)
    overlay_prereq = bool(overlay_base_ok and g7_short_pass)
    overlay_ok = overlay_prereq
    if overlay_prereq and require_long_only and require_overlay_cost_pass:
        _, ovl_top_active, _, _, _, ovl_group_cagrs = _evaluate_long_only_gate(
            f_oriented,
            c_al,
            e_al,
            entry_shift=entry_shift,
            primary_horizon=short_h,
            rebalance_every=short_h,
            n_groups=n_groups,
            buy_cost_bps=buy_cost_bps,
            sell_cost_bps=sell_cost_bps,
            execution_price=exec_al,
            benchmark_returns=benchmark_returns,
            tradable=trad_al,
            sell_tradable=sell_tradable,
            n_tranches=n_tranches,
            precomputed_asset_returns=mtm_full,
        )
        ovl_stress_ok = True
        ovl_stress_detail = ""
        if stress_cost_multiplier is not None:
            _, ovl_stress_active, _, _, _, _ = _evaluate_long_only_gate(
                f_oriented,
                c_al,
                e_al,
                entry_shift=entry_shift,
                primary_horizon=short_h,
                rebalance_every=short_h,
                n_groups=n_groups,
                buy_cost_bps=buy_cost_bps * stress_cost_multiplier,
                sell_cost_bps=sell_cost_bps * stress_cost_multiplier,
                execution_price=exec_al,
                benchmark_returns=benchmark_returns,
                tradable=trad_al,
                sell_tradable=sell_tradable,
                n_tranches=n_tranches,
                precomputed_asset_returns=mtm_full,
            )
            ovl_stress_ok = bool(
                np.isfinite(ovl_stress_active)
                and ovl_stress_active >= min_stress_top_active_excess
            )
            ovl_stress_detail = f", {stress_cost_multiplier:.1f}x_stress={ovl_stress_active:+.2%}"

        ovl_liq_ok = True
        ovl_liq_detail = ""
        if (
            liq_panel is not None
            and min_liquid_top_active_excess is not None
            and liquidity_bottom_quantile > 0.0
        ):
            liq_al_ovl = liq_panel.reindex(index=active_dates, columns=common_assets)
            liq_pct_ovl = liq_al_ovl.where(e_al).rank(axis=1, pct=True)
            e_liq_ovl = e_al & (liq_pct_ovl > liquidity_bottom_quantile)
            if int(e_liq_ovl.sum(axis=1).ge(max(2, n_groups)).sum()) >= max(10, short_h):
                _, ovl_liq_active, _, _, _, _ = _evaluate_long_only_gate(
                    f_oriented,
                    c_al,
                    e_liq_ovl,
                    entry_shift=entry_shift,
                    primary_horizon=short_h,
                    rebalance_every=short_h,
                    n_groups=n_groups,
                    buy_cost_bps=buy_cost_bps,
                    sell_cost_bps=sell_cost_bps,
                    execution_price=exec_al,
                    benchmark_returns=benchmark_returns,
                    tradable=trad_al,
                    sell_tradable=sell_tradable,
                    n_tranches=n_tranches,
                    precomputed_asset_returns=mtm_full,
                )
                ovl_liq_floor = min_liquid_top_active_excess
                if (
                    np.isfinite(ovl_top_active)
                    and ovl_top_active > 0.02
                    and min_liquid_active_retention > 0.0
                ):
                    ovl_liq_floor = max(ovl_liq_floor, min_liquid_active_retention * ovl_top_active)
                ovl_liq_ok = bool(np.isfinite(ovl_liq_active) and ovl_liq_active >= ovl_liq_floor)
                ovl_liq_detail = (
                    f", ex_bot{int(round(liquidity_bottom_quantile * 100))}%_liq_active="
                    f"{ovl_liq_active:+.2%}"
                )
            else:
                ovl_liq_ok = False
                ovl_liq_detail = (
                    f", ex_bot{int(round(liquidity_bottom_quantile * 100))}%_liq_active="
                    "INSUFFICIENT_LIQ_DATA"
                )

        ovl_inverted_u_ok = True
        ovl_inverted_u_detail = ""
        if max_top_group_drop is not None and len(ovl_group_cagrs) >= 2:
            ovl_q_top = ovl_group_cagrs[-1]
            ovl_q_prev = ovl_group_cagrs[-2]
            ovl_inverted_u_ok = bool(
                np.isfinite(ovl_q_top)
                and np.isfinite(ovl_q_prev)
                and ovl_q_top >= ovl_q_prev - max_top_group_drop
            )
            ovl_inverted_u_detail = (
                f", Q{n_groups}-Q{n_groups - 1}={(ovl_q_top - ovl_q_prev):+.2%} "
                f"(min -{max_top_group_drop:.2%})"
            )

        ovl_top_vs_mid_ok = True
        ovl_top_vs_mid_detail = ""
        if min_top_vs_mid_spread is not None and len(ovl_group_cagrs) >= 3:
            ovl_mid_cagr = ovl_group_cagrs[len(ovl_group_cagrs) // 2]
            ovl_top_vs_mid_ok = bool(
                np.isfinite(ovl_group_cagrs[-1])
                and np.isfinite(ovl_mid_cagr)
                and (ovl_group_cagrs[-1] - ovl_mid_cagr) >= min_top_vs_mid_spread
            )
            ovl_top_vs_mid_detail = (
                f", Q{n_groups}-Qmid={(ovl_group_cagrs[-1] - ovl_mid_cagr):+.2%} "
                f"(min {min_top_vs_mid_spread:+.2%})"
            )

        overlay_ok = bool(
            np.isfinite(ovl_top_active)
            and ovl_top_active >= min_overlay_active_excess
            and ovl_stress_ok
            and ovl_liq_ok
            and ovl_inverted_u_ok
            and ovl_top_vs_mid_ok
        )
        gates_list.append(
            AdmissionGateCheck(
                name="gate6_overlay_tradability",
                passed=overlay_ok,
                metric_value=ovl_top_active if np.isfinite(ovl_top_active) else float("nan"),
                threshold=min_overlay_active_excess,
                detail=(
                    f"short_{short_h}d_Q{n_groups}_active={ovl_top_active:+.2%}"
                    f"{ovl_stress_detail}{ovl_inverted_u_detail}{ovl_top_vs_mid_detail}"
                    f"{ovl_liq_detail} (min {min_overlay_active_excess:+.1%})"
                ),
            )
        )

    valid_regime_out = ""
    if allow_regime_scoped and regime_mask is not None:
        if regime_scoped_ok:
            route: FactorRouteDecision = "REGIME_SCOPED"
            admitted = True
            valid_regime_out = regime_label or "custom_regime"
        else:
            route = "REJECT"
            admitted = False
    elif is_ha_sparse:
        if g0_pass and g1_pass and g4_pass and g6_pass:
            route = "MAIN_POOL"
            admitted = True
        else:
            route = "REJECT"
            admitted = False
    elif base_5_pass and g6_pass and g7_pass:
        route = "MAIN_POOL"
        admitted = True
    elif allow_regime_scoped and regime_scoped_ok:
        route = "REGIME_SCOPED"
        admitted = True
        valid_regime_out = regime_label or "short_window"
    elif gate_only_ok:
        route = "GATE_ONLY"
        admitted = True
    elif overlay_ok:
        route = "ENTRY_OVERLAY"
        admitted = True
    else:
        route = "REJECT"
        admitted = False

    return FactorAdmissionResult(
        factor_name=factor_name,
        admitted=admitted,
        route=route,
        gates=tuple(gates_list),
        non_overlapping_icir=float(no_icir),
        first_half_ic=float(first_ic),
        second_half_ic=float(second_ic),
        half_life_days=float(hl_days),
        max_library_corr=float(max_corr),
        lifecycle_state=lc_state,
        effective_direction=effective_direction,
        top_group_cagr=top_cagr,
        top_active_excess=top_active,
        bottom_active_excess=bot_active,
        long_short_spread=ls_spread,
        quantile_monotonicity=mono,
        group_cagrs=group_cagrs,
        non_overlapping_tstat=float(no_tstat),
        non_overlapping_pvalue=float(no_pval),
        stress_top_active_excess=stress_top_active,
        neutralized_icir=neutralized_icir,
        ic_retention_ratio=ic_retention_ratio,
        non_overlapping_n=int(no_n),
        valid_regime=valid_regime_out,
        eval_window_days=int(len(active_dates)),
        short_horizon_pvalue=float(short_pval),
        profile=profile,
    )


_BATCH_SUMMARY_COLS = [
    "factor_name",
    "route",
    "admitted",
    "effective_direction",
    "non_overlapping_icir",
    "non_overlapping_tstat",
    "non_overlapping_n",
    "raw_p",
    "fdr_q",
    "half_life_days",
    "max_library_corr",
    "top_group_cagr",
    "top_active_excess",
    "bottom_active_excess",
    "long_short_spread",
    "quantile_monotonicity",
    "stress_top_active_excess",
    "neutralized_icir",
    "ic_retention_ratio",
    "lifecycle_state",
    "valid_regime",
    "failed_gates",
]


def _summary_row(res: FactorAdmissionResult, q_val: float) -> dict[str, Any]:
    failed = ",".join(g.name for g in res.gates if not g.passed)
    return {
        "factor_name": res.factor_name,
        "route": res.route,
        "admitted": res.admitted,
        "effective_direction": res.effective_direction,
        "non_overlapping_icir": res.non_overlapping_icir,
        "non_overlapping_tstat": res.non_overlapping_tstat,
        "non_overlapping_n": res.non_overlapping_n,
        "raw_p": res.non_overlapping_pvalue,
        "fdr_q": q_val,
        "half_life_days": res.half_life_days,
        "max_library_corr": res.max_library_corr,
        "top_group_cagr": res.top_group_cagr,
        "top_active_excess": res.top_active_excess,
        "bottom_active_excess": res.bottom_active_excess,
        "long_short_spread": res.long_short_spread,
        "quantile_monotonicity": res.quantile_monotonicity,
        "stress_top_active_excess": res.stress_top_active_excess,
        "neutralized_icir": res.neutralized_icir,
        "ic_retention_ratio": res.ic_retention_ratio,
        "lifecycle_state": res.lifecycle_state,
        "valid_regime": res.valid_regime,
        "failed_gates": failed,
    }


def _error_reject_result(
    name: str,
    exc: BaseException,
    direction: Literal[1, -1] | None,
    *,
    profile: AdmissionProfile = "standard",
) -> FactorAdmissionResult:
    eff_d: Literal[1, -1] = direction if direction is not None else 1
    return FactorAdmissionResult(
        factor_name=name,
        admitted=False,
        route="REJECT",
        gates=(
            AdmissionGateCheck(
                name="gate0_data_hygiene",
                passed=False,
                metric_value=float("nan"),
                threshold=0.0,
                detail=f"{type(exc).__name__}: {exc}",
            ),
        ),
        non_overlapping_icir=0.0,
        first_half_ic=0.0,
        second_half_ic=0.0,
        half_life_days=0.0,
        max_library_corr=0.0,
        lifecycle_state="WATCHLIST",
        effective_direction=eff_d,
        non_overlapping_tstat=0.0,
        non_overlapping_pvalue=1.0,
        profile=profile,
    )


def _has_panel_overlap(
    factor: pd.DataFrame,
    close: pd.DataFrame,
    eligible: pd.DataFrame,
    *,
    regime_mask: pd.Series | None = None,
) -> bool:
    """Return True if factor shares at least one (date, asset) with close, eligible, and optional regime_mask."""
    common_dates = factor.index.intersection(close.index).intersection(eligible.index).sort_values()
    common_assets = factor.columns.intersection(close.columns).intersection(eligible.columns)
    if regime_mask is not None and len(common_dates) > 0:
        rm_al = regime_mask.reindex(common_dates, fill_value=False).to_numpy(dtype=bool)
        common_dates = common_dates[rm_al]
    return len(common_dates) > 0 and len(common_assets) > 0


def _no_overlap_reject_result(
    name: str,
    direction: Literal[1, -1] | None,
    *,
    profile: AdmissionProfile = "standard",
    min_coverage: Any = None,
) -> FactorAdmissionResult:
    eff_d: Literal[1, -1] = direction if direction is not None else 1
    default_min_cov = 0.01 if profile == "high_attack_sparse" else 0.70
    thr = float(default_min_cov if min_coverage is None else min_coverage)
    return FactorAdmissionResult(
        factor_name=name,
        admitted=False,
        route="REJECT",
        gates=(
            AdmissionGateCheck(
                name="gate1_coverage",
                passed=False,
                metric_value=0.0,
                threshold=thr,
                detail="no overlapping dates or assets with close/eligible",
            ),
        ),
        non_overlapping_icir=0.0,
        first_half_ic=0.0,
        second_half_ic=0.0,
        half_life_days=0.0,
        max_library_corr=0.0,
        lifecycle_state="WATCHLIST",
        effective_direction=eff_d,
        non_overlapping_tstat=0.0,
        non_overlapping_pvalue=1.0,
        profile=profile,
    )


def audit_factor_batch(
    candidates: Mapping[str, pd.DataFrame],
    close: pd.DataFrame,
    *,
    eligible: pd.DataFrame,
    existing_library: Mapping[str, pd.DataFrame] | None = None,
    directions: Mapping[str, Literal[1, -1]] | None = None,
    truncated_candidates: Mapping[str, pd.DataFrame] | None = None,
    primary_horizon: int = 20,
    entry_shift: int = 1,
    min_cross_section: int = 10,
    max_library_corr: float = 0.75,
    fdr_method: Literal["BH", "BY"] = "BH",
    fdr_alpha: float | None = None,
    total_trials: int | None = None,
    strict_mode: bool = False,
    isolate_candidate_errors: bool = False,
    profile: AdmissionProfile = "standard",
    **audit_kwargs: Any,
) -> BatchAdmissionResult:
    """Audit multiple candidate factors jointly with greedy priority-ordered deduplication.

    Parameters
    ----------
    total_trials : int | None, default None
        Optional global number of hypotheses tested across batches/sweeps passed
        to ``overfit.adjust_pvalues`` to prevent cross-batch FDR p-hacking.
    strict_mode : bool, default False
        When ``True``, enables production gatekeeper defaults if not explicitly
        overridden: ``fdr_alpha=0.05``, ``fdr_method="BY"``,
        ``max_top_group_drop=0.005``, and ``require_overlay_cost_pass=True``.
    isolate_candidate_errors : bool, default False
        When ``True``, dirty candidates raising ``ValueError``/``TypeError``
        (e.g. ``±inf`` or non-numeric frames) are isolated as ``REJECT`` with
        ``gate0_data_hygiene`` instead of aborting the batch.
    """
    if strict_mode:
        if fdr_alpha is None:
            fdr_alpha = 0.05
        if fdr_method == "BH":
            fdr_method = "BY"
        audit_kwargs.setdefault("max_top_group_drop", 0.005)
        audit_kwargs.setdefault("require_overlay_cost_pass", True)

    if not isinstance(profile, str) or profile not in VALID_ADMISSION_PROFILES:
        raise ValueError(
            f"profile must be one of {VALID_ADMISSION_PROFILES}, got {profile!r}"
        )
    if fdr_method not in ("BH", "BY"):
        raise ValueError(f"fdr_method must be 'BH' or 'BY', got {fdr_method!r}")
    if fdr_alpha is not None:
        fdr_alpha = validate_float(fdr_alpha, "fdr_alpha", min_exclusive=0.0, max_inclusive=1.0)
    max_library_corr = validate_float(
        max_library_corr, "max_library_corr", min_exclusive=0.0, max_inclusive=1.0
    )
    primary_horizon = validate_int(primary_horizon, "primary_horizon", min_value=1)
    entry_shift = validate_int(entry_shift, "entry_shift", min_value=0)
    min_cross_section = validate_int(min_cross_section, "min_cross_section", min_value=2)
    if directions is not None:
        for k_dir, v_dir in directions.items():
            validate_sign(v_dir, f"directions[{k_dir!r}]")
    validate_wide_frame_axes(close, "close")
    validate_numeric_frame(close, "close")
    validate_wide_frame_axes(eligible, "eligible")
    if existing_library is not None:
        for lib_name, lib_df in existing_library.items():
            validate_wide_frame_axes(lib_df, f"existing_library[{lib_name!r}]")
            validate_numeric_frame(lib_df, f"existing_library[{lib_name!r}]")
    if not candidates:
        if total_trials is not None:
            validate_int(total_trials, "total_trials", min_value=1)
        return BatchAdmissionResult(
            results={},
            summary=pd.DataFrame(columns=_BATCH_SUMMARY_COLS),
            main_pool=(),
            gate_only=(),
            entry_overlay=(),
            rejected=(),
            regime_scoped=(),
            conditional_regime=(),
        )
    if total_trials is not None:
        total_trials = validate_int(total_trials, "total_trials", min_value=len(candidates))
    if not isolate_candidate_errors:
        for cand_name, cand_df in candidates.items():
            validate_wide_frame_axes(cand_df, f"candidates[{cand_name!r}]")
            for _col, _dt in zip(cand_df.columns, cand_df.dtypes, strict=True):
                validate_real_numeric_dtype(_dt, f"candidates[{cand_name!r}][{_col!r}]")

    global_dir_raw = audit_kwargs.pop("direction", None)
    global_dir: Literal[1, -1] | None = (
        validate_sign(global_dir_raw, "direction") if global_dir_raw is not None else None
    )

    # Precompute MTM returns ONCE for the entire batch (avoids 2*N recomputations in Gate 6)
    exec_px_opt = audit_kwargs.get("execution_price")
    px_for_prescore = exec_px_opt if isinstance(exec_px_opt, pd.DataFrame) else close
    precomputed_mtm = audit_kwargs.pop("precomputed_asset_returns", None)
    if precomputed_mtm is None:
        precomputed_mtm = _build_mtm_returns(px_for_prescore, carry_post_delist_nan=True)

    tradable_opt = audit_kwargs.get("tradable")
    tradable_elig_mask = _build_tradable_eligible_mask(
        eligible,
        tradable_opt if isinstance(tradable_opt, pd.DataFrame) else None,
        px_for_prescore.index,
        entry_shift=entry_shift,
    )
    regime_mask_opt = audit_kwargs.get("regime_mask")
    rm_sorted_opt: pd.Series | None = None
    if regime_mask_opt is not None:
        rm_sorted_opt = validate_and_sort_label_series(regime_mask_opt, "regime_mask")
        if not pd.api.types.is_bool_dtype(rm_sorted_opt.dtype):
            raise TypeError(
                f"Parameter 'regime_mask' must have boolean dtype, got {rm_sorted_opt.dtype}."
            )
        if rm_sorted_opt.isna().any():
            raise ValueError("Parameter 'regime_mask' must not contain NaN/NA values.")

    # Phase 1: Evaluate every candidate independently against pre-existing library only
    # (no tentative intra-batch dedup yet, preventing FDR-rejected factors from ghost-blocking
    # stronger correlated peers).
    base_library: dict[str, pd.DataFrame] = dict(existing_library) if existing_library else {}
    raw_results: dict[str, FactorAdmissionResult] = {}
    actual_pvals: dict[str, float | None] = {}
    no_overlap_names: set[str] = set()
    errored_names: set[str] = set()
    use_abs_daily_corr = bool(audit_kwargs.get("use_abs_daily_corr", True))
    min_overlap_dates = validate_int(
        audit_kwargs.get("min_overlap_dates", 0), "min_overlap_dates", min_value=0
    )
    max_library_r2_raw = audit_kwargs.get("max_library_r2", 0.70)
    max_library_r2_val: float | None = (
        validate_float(max_library_r2_raw, "max_library_r2", min_exclusive=0.0, max_inclusive=1.0)
        if max_library_r2_raw is not None
        else None
    )

    for name, f_df in candidates.items():
        cand_dir = directions.get(name, global_dir) if directions else global_dir
        try:
            if isolate_candidate_errors:
                validate_wide_frame_axes(f_df, f"candidates[{name!r}]")
                for _col, _dt in zip(f_df.columns, f_df.dtypes, strict=True):
                    validate_real_numeric_dtype(_dt, f"candidates[{name!r}][{_col!r}]")
            if not _has_panel_overlap(f_df, close, eligible, regime_mask=rm_sorted_opt):
                no_overlap_names.add(name)
                res = _no_overlap_reject_result(
                    name,
                    cand_dir,
                    profile=profile,
                    min_coverage=audit_kwargs.get("min_coverage"),
                )
            else:
                trunc_df = truncated_candidates.get(name) if truncated_candidates else None
                res = audit_factor_admission(
                    name,
                    f_df,
                    close,
                    eligible=eligible,
                    existing_library=base_library if base_library else None,
                    primary_horizon=primary_horizon,
                    entry_shift=entry_shift,
                    min_cross_section=min_cross_section,
                    max_library_corr=max_library_corr,
                    direction=cand_dir,
                    truncated_factor=trunc_df,
                    precomputed_asset_returns=precomputed_mtm,
                    profile=profile,
                    **audit_kwargs,
                )
        except Exception as exc:
            if not isolate_candidate_errors:
                raise
            errored_names.add(name)
            res = _error_reject_result(name, exc, cand_dir, profile=profile)

        raw_results[name] = res
        actual_pvals[name] = _effective_admission_pvalue(res)

    return _apply_batch_fdr_and_dedup(
        ordered_candidate_names=list(candidates.keys()),
        raw_results=raw_results,
        raw_pvals=actual_pvals,
        candidate_panels=candidates,
        base_library=base_library,
        eligible=eligible,
        directions=directions,
        global_dir=global_dir,
        profile=profile,
        fdr_method=fdr_method,
        fdr_alpha=fdr_alpha,
        total_trials=total_trials,
        min_cross_section=min_cross_section,
        max_library_corr=max_library_corr,
        max_library_r2=max_library_r2_val,
        use_abs_daily_corr=use_abs_daily_corr,
        min_overlap_dates=min_overlap_dates,
        tradable_eligible=tradable_elig_mask,
        deprioritized_names=no_overlap_names | errored_names,
    )


def _effective_admission_pvalue(res: FactorAdmissionResult) -> float:
    """Single source of truth for the raw p-value fed into global batch/stream FDR."""
    eff_p = (
        res.short_horizon_pvalue
        if res.route == "ENTRY_OVERLAY" and math.isfinite(res.short_horizon_pvalue)
        else res.non_overlapping_pvalue
    )
    return float(eff_p) if math.isfinite(eff_p) else 1.0


def _candidate_priority_key(
    fname: str,
    res: FactorAdmissionResult,
    *,
    cand_dir: Literal[1, -1] | None,
    deprioritized: bool,
) -> tuple[int, float, str]:
    """Deterministic descending-ICIR priority key shared by batch and stream dedup."""
    if deprioritized or (
        len(res.gates) == 1
        and (
            res.gates[0].name == "gate0_data_hygiene"
            or res.gates[0].detail == "no overlapping dates or assets with close/eligible"
        )
    ):
        return descending_score_key(float("-inf"), fname)
    sc = (
        float(res.non_overlapping_icir * float(cand_dir))
        if cand_dir is not None
        else abs(float(res.non_overlapping_icir))
    )
    return descending_score_key(sc, fname)


def _apply_batch_fdr_and_dedup(
    *,
    ordered_candidate_names: list[str],
    raw_results: Mapping[str, FactorAdmissionResult],
    raw_pvals: Mapping[str, float | None],
    candidate_panels: Mapping[str, pd.DataFrame],
    base_library: Mapping[str, pd.DataFrame],
    eligible: pd.DataFrame,
    directions: Mapping[str, Literal[1, -1]] | None,
    global_dir: Literal[1, -1] | None,
    profile: AdmissionProfile,
    fdr_method: Literal["BH", "BY"],
    fdr_alpha: float | None,
    total_trials: int | None,
    min_cross_section: int,
    max_library_corr: float,
    max_library_r2: float | None,
    use_abs_daily_corr: bool,
    min_overlap_dates: int,
    tradable_eligible: pd.DataFrame | None,
    deprioritized_names: set[str],
) -> BatchAdmissionResult:
    """Shared Phase 2 (global FDR) and Phase 3 (priority-ordered intra-batch dedup)."""
    m_trials = (
        max(len(ordered_candidate_names), int(total_trials))
        if total_trials is not None
        else len(ordered_candidate_names)
    )
    fdr_df = adjust_pvalues(dict(raw_pvals), method=fdr_method, total_trials=m_trials)
    fdr_q_map = dict(zip(fdr_df["hypothesis_id"], fdr_df["adjusted_p"], strict=True))

    def _prio_key(fname: str) -> tuple[int, float, str]:
        c_dir = directions.get(fname, global_dir) if directions else global_dir
        return _candidate_priority_key(
            fname,
            raw_results[fname],
            cand_dir=c_dir,
            deprioritized=(fname in deprioritized_names),
        )

    ordered_names = sorted(ordered_candidate_names, key=_prio_key)
    active_library: dict[str, pd.DataFrame] = dict(base_library)
    active_gate_library: dict[str, pd.DataFrame] = {}
    active_overlay_library: dict[str, pd.DataFrame] = {}
    final_results: dict[str, FactorAdmissionResult] = {}
    rows: list[dict[str, Any]] = []

    for name in ordered_names:
        res = raw_results[name]
        q_val = float(fdr_q_map.get(name, 1.0))
        if fdr_alpha is not None and profile == "standard" and res.admitted and q_val > fdr_alpha:
            fdr_gate = AdmissionGateCheck(
                name="gate_batch_fdr",
                passed=False,
                metric_value=q_val,
                threshold=fdr_alpha,
                detail=f"{fdr_method}_q={q_val:.4f} (max {fdr_alpha:.3f}, M={m_trials})",
            )
            res = replace(
                res,
                admitted=False,
                route="REJECT",
                gates=res.gates + (fdr_gate,),
            )
        if res.admitted and name in candidate_panels:
            if res.route in ("MAIN_POOL", "REGIME_SCOPED", "CONDITIONAL_REGIME"):
                intra_lib = {k: v for k, v in active_library.items() if k != name}
            elif res.route == "GATE_ONLY":
                intra_lib = {k: v for k, v in active_library.items() if k != name}
                intra_lib.update(active_gate_library)
            elif res.route == "ENTRY_OVERLAY":
                intra_lib = {k: v for k, v in active_library.items() if k != name}
                intra_lib.update(active_overlay_library)
            else:
                intra_lib = {}
            if intra_lib:
                res = _check_peer_library_dedup(
                    candidate_panels[name],
                    res,
                    intra_lib,
                    eligible,
                    min_cross_section=min_cross_section,
                    max_library_corr=max_library_corr,
                    max_library_r2=max_library_r2,
                    use_abs_daily_corr=use_abs_daily_corr,
                    min_overlap_dates=min_overlap_dates,
                    tradable_eligible=tradable_eligible,
                )
        if res.admitted and name in candidate_panels:
            f_panel = candidate_panels[name]
            if res.route in ("MAIN_POOL", "REGIME_SCOPED", "CONDITIONAL_REGIME"):
                active_library[name] = f_panel
            elif res.route == "GATE_ONLY":
                active_gate_library[name] = f_panel
            elif res.route == "ENTRY_OVERLAY":
                active_overlay_library[name] = f_panel

        final_results[name] = res
        rows.append(_summary_row(res, q_val))

    return _build_batch_admission_result(final_results, rows)


def _build_batch_admission_result(
    results: dict[str, FactorAdmissionResult],
    rows: list[dict[str, Any]],
) -> BatchAdmissionResult:
    """Single source of truth for partitioning admitted results into route buckets."""
    buckets: dict[str, list[str]] = {r: [] for r in ALL_ROUTES}
    for name, res in results.items():
        if res.route in buckets:
            buckets[res.route].append(name)
        else:
            raise ValueError(
                f"Factor {name!r} has unrecognized route={res.route!r}; expected one of {ALL_ROUTES}."
            )
    summary_df = pd.DataFrame(rows, columns=_BATCH_SUMMARY_COLS)
    return BatchAdmissionResult(
        results=results,
        summary=summary_df,
        main_pool=tuple(buckets["MAIN_POOL"]),
        gate_only=tuple(buckets["GATE_ONLY"]),
        entry_overlay=tuple(buckets["ENTRY_OVERLAY"]),
        rejected=tuple(buckets["REJECT"]),
        regime_scoped=tuple(buckets["REGIME_SCOPED"]),
        conditional_regime=tuple(buckets["CONDITIONAL_REGIME"]),
    )


def _parse_checkpoint_profile(raw: Any) -> AdmissionProfile:
    if not isinstance(raw, str) or raw not in VALID_ADMISSION_PROFILES:
        raise ValueError(
            f"Invalid checkpoint profile={raw!r}; expected one of {VALID_ADMISSION_PROFILES}."
        )
    return "high_attack_sparse" if raw == "high_attack_sparse" else "standard"


def _deserialize_admission_result(obj: Mapping[str, Any]) -> FactorAdmissionResult:
    if not isinstance(obj, Mapping):
        raise ValueError(f"Checkpoint entry must be a JSON object, got {type(obj).__name__}.")
    if "checkpoint_version" in obj:
        inner = obj.get("result")
        if not isinstance(inner, Mapping):
            raise ValueError("Versioned checkpoint entry must contain a JSON object 'result'.")
        obj = inner
    fname = validate_non_empty_str(obj.get("factor_name"), "checkpoint.factor_name")
    admitted_raw = obj.get("admitted")
    if not isinstance(admitted_raw, bool):
        raise ValueError(f"Checkpoint entry for {fname!r} has non-boolean admitted={admitted_raw!r}.")
    route_raw = obj.get("route")
    if not isinstance(route_raw, str) or route_raw not in ALL_ROUTES:
        raise ValueError(
            f"Checkpoint entry for {fname!r} has invalid route={route_raw!r}; expected one of {ALL_ROUTES}."
        )
    if admitted_raw != (route_raw != "REJECT"):
        raise ValueError(
            f"Checkpoint entry for {fname!r} has contradictory admitted={admitted_raw!r} and route={route_raw!r}."
        )
    eff_dir_val = validate_sign(obj.get("effective_direction", 1), "checkpoint.effective_direction")
    raw_gates = obj.get("gates", [])
    if not isinstance(raw_gates, list):
        raise ValueError(f"Checkpoint entry for {fname!r} has non-list 'gates'.")

    def _strict_float(val: Any, field: str) -> float:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"Checkpoint entry for {fname!r} has non-numeric {field}={val!r}.")
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"Checkpoint entry for {fname!r} has non-finite {field}={val!r}.")
        return fval

    def _strict_int(key: str, default: int = 0) -> int:
        v = obj.get(key)
        if v is None:
            return default
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"Checkpoint entry for {fname!r} has non-integer {key}={v!r}.")
        return v

    gates_list: list[AdmissionGateCheck] = []
    for idx_g, g in enumerate(raw_gates):
        if not isinstance(g, Mapping):
            raise ValueError(f"Checkpoint entry for {fname!r} has non-object gate[{idx_g}]={g!r}.")
        g_name = validate_non_empty_str(g.get("name"), f"checkpoint.gates[{idx_g}].name")
        g_passed = g.get("passed")
        if not isinstance(g_passed, bool):
            raise ValueError(
                f"Checkpoint entry for {fname!r} has non-boolean gate[{g_name!r}].passed={g_passed!r}."
            )
        mv = g.get("metric_value")
        tv = g.get("threshold")
        gates_list.append(
            AdmissionGateCheck(
                name=g_name,
                passed=g_passed,
                metric_value=float("nan") if mv is None else _strict_float(mv, f"gates[{g_name!r}].metric_value"),
                threshold=float("nan") if tv is None else _strict_float(tv, f"gates[{g_name!r}].threshold"),
                detail=str(g.get("detail", "")),
            )
        )
    gates = tuple(gates_list)

    def _f(key: str, default: float = float("nan")) -> float:
        v = obj.get(key)
        return default if v is None else _strict_float(v, key)

    lifecycle_raw = obj.get("lifecycle_state", "WATCHLIST")
    if not isinstance(lifecycle_raw, str) or not lifecycle_raw.strip():
        raise ValueError(
            f"Checkpoint entry for {fname!r} has invalid lifecycle_state={lifecycle_raw!r}; expected non-empty string."
        )
    lifecycle_val: FactorLifecycleState = lifecycle_raw  # type: ignore[assignment]

    return FactorAdmissionResult(
        factor_name=fname,
        admitted=admitted_raw,
        route=route_raw,  # type: ignore[arg-type]
        gates=gates,
        non_overlapping_icir=_f("non_overlapping_icir", 0.0),
        first_half_ic=_f("first_half_ic", 0.0),
        second_half_ic=_f("second_half_ic", 0.0),
        half_life_days=_f("half_life_days", 0.0),
        max_library_corr=_f("max_library_corr", 0.0),
        lifecycle_state=lifecycle_val,
        effective_direction=eff_dir_val,
        top_group_cagr=_f("top_group_cagr"),
        top_active_excess=_f("top_active_excess"),
        bottom_active_excess=_f("bottom_active_excess"),
        long_short_spread=_f("long_short_spread"),
        quantile_monotonicity=_f("quantile_monotonicity"),
        group_cagrs=tuple(
            float("nan") if x is None else _strict_float(x, f"group_cagrs[{i}]")
            for i, x in enumerate(obj.get("group_cagrs", []))
        ),
        non_overlapping_tstat=_f("non_overlapping_tstat"),
        non_overlapping_pvalue=_f("non_overlapping_pvalue", 1.0),
        stress_top_active_excess=_f("stress_top_active_excess"),
        neutralized_icir=_f("neutralized_icir"),
        ic_retention_ratio=_f("ic_retention_ratio"),
        non_overlapping_n=_strict_int("non_overlapping_n", 0),
        valid_regime=str(obj.get("valid_regime", "")),
        target_regimes=tuple(str(x) for x in obj.get("target_regimes", ())),
        regime_affinity=_strict_int("regime_affinity", 0),
        conditional_icir_by_regime=(
            {
                str(k): (
                    float("nan")
                    if v is None
                    else _strict_float(v, f"conditional_icir_by_regime[{k!r}]")
                )
                for k, v in obj["conditional_icir_by_regime"].items()
            }
            if isinstance(obj.get("conditional_icir_by_regime"), Mapping)
            else None
        ),
        off_regime_floor_ic=_f("off_regime_floor_ic"),
        conditional_audit_meta=(
            dict(obj["conditional_audit_meta"])
            if isinstance(obj.get("conditional_audit_meta"), Mapping)
            else None
        ),
        eval_window_days=_strict_int("eval_window_days", 0),
        short_horizon_pvalue=_f("short_horizon_pvalue"),
        profile=_parse_checkpoint_profile(obj.get("profile", "standard")),
    )


_FLOAT32_SAFE_MAX: float = float(np.finfo(np.float32).max) * 0.5


def _compact_panel_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast a numeric panel to float32 unless overflow or cross-sectional rank tie collapse would occur."""
    arr = df.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
    fin_mask = np.isfinite(arr)
    if not bool(fin_mask.any()):
        return df.astype(np.float32, copy=False)
    max_abs = float(np.max(np.abs(arr[fin_mask])))
    if max_abs > _FLOAT32_SAFE_MAX:
        return df.astype(np.float64, copy=False)
    if arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] > 1:
        has_row = fin_mask.any(axis=1)
        r_max = np.where(fin_mask, arr, -np.inf).max(axis=1)
        r_min = np.where(fin_mask, arr, np.inf).min(axis=1)
        r_abs = np.where(fin_mask, np.abs(arr), 0.0).max(axis=1)
        r_spread = np.where(has_row, r_max - r_min, 0.0)
        if bool(np.any((r_spread > 0.0) & (r_abs > 1e4 * r_spread))):
            return df.astype(np.float64, copy=False)
        # Verify float32 cast does not collapse distinct sorted cross-sectional values into artificial ties.
        work64 = np.where(fin_mask, arr, np.inf)
        sorted64 = np.sort(work64, axis=1)
        sorted32 = sorted64.astype(np.float32)
        valid_pairs = np.isfinite(sorted64[:, :-1]) & np.isfinite(sorted64[:, 1:])
        distinct64 = valid_pairs & (sorted64[:, :-1] != sorted64[:, 1:])
        collapsed32 = distinct64 & (sorted32[:, :-1] == sorted32[:, 1:])
        if bool(np.any(collapsed32)):
            return df.astype(np.float64, copy=False)
    else:
        finite = arr[fin_mask]
        spread = float(np.max(finite) - np.min(finite))
        if spread > 0.0 and max_abs > 1e4 * spread:
            return df.astype(np.float64, copy=False)
    return df.astype(np.float32, copy=False)


_AUDIT_DEFAULT_KWARGS: dict[str, Any] = {
    name: param.default
    for name, param in inspect.signature(audit_factor_admission).parameters.items()
    if param.default is not inspect.Parameter.empty
    and name
    not in (
        "existing_library",
        "primary_horizon",
        "entry_shift",
        "min_cross_section",
        "max_library_corr",
        "direction",
        "truncated_factor",
        "precomputed_asset_returns",
        "profile",
    )
}


def _resolve_effective_audit_kwargs(audit_kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Merge audit_factor_admission defaults with explicit overrides for canonical fingerprinting."""
    resolved = dict(_AUDIT_DEFAULT_KWARGS)
    resolved.update(audit_kwargs)
    return resolved


def _parse_checkpoint_jsonl(
    ckpt_file: Path,
) -> tuple[dict[tuple[str, str], FactorAdmissionResult], dict[str, set[str]], int]:
    """Read and strictly validate a JSONL checkpoint file.

    Returns ``(cached_by_key, seen_profiles_by_name, legacy_skipped_count)`` where
    ``cached_by_key`` is keyed by ``(factor_name, computation_fingerprint)``.
    Legacy records lacking ``checkpoint_version`` / ``computation_fingerprint`` are
    strictly validated for corruption/profile mismatch but never placed into
    ``cached_by_key`` (forcing safe recomputation).
    """
    cached_by_key: dict[tuple[str, str], FactorAdmissionResult] = {}
    seen_profiles_by_name: dict[str, set[str]] = {}
    legacy_skipped = 0

    def _reject_ckpt_const(token: str) -> Any:
        raise ValueError(f"Non-standard JSON constant not allowed in checkpoint: {token}")

    def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out_d: dict[str, Any] = {}
        for k, v in pairs:
            if k in out_d:
                raise ValueError(f"Duplicate JSON key in checkpoint: {k!r}")
            out_d[k] = v
        return out_d

    with ckpt_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            line_s = line.strip()
            if not line_s:
                continue
            rec = json.loads(
                line_s,
                parse_constant=_reject_ckpt_const,
                object_pairs_hook=_reject_dup_keys,
            )
            if not isinstance(rec, Mapping):
                raise ValueError(f"Checkpoint line must be a JSON object, got {type(rec).__name__}.")

            if "checkpoint_version" in rec:
                ckpt_ver = rec.get("checkpoint_version")
                if not isinstance(ckpt_ver, str) or not ckpt_ver.strip():
                    raise ValueError(f"Invalid checkpoint_version={ckpt_ver!r}.")
                res_obj = _deserialize_admission_result(rec)
                seen_profiles_by_name.setdefault(res_obj.factor_name, set()).add(res_obj.profile)
                if ckpt_ver != CHECKPOINT_SCHEMA_VERSION:
                    legacy_skipped += 1
                    continue
                fp = rec.get("computation_fingerprint")
                ctx_sha = rec.get("eval_context_sha256")
                if not is_valid_sha256_hex(fp) or not is_valid_sha256_hex(ctx_sha):
                    raise ValueError(
                        f"Checkpoint entry for {res_obj.factor_name!r} has invalid SHA-256 identity proof."
                    )
                rec_name = rec.get("factor_name")
                if rec_name is not None and rec_name != res_obj.factor_name:
                    raise ValueError(
                        f"Checkpoint envelope factor_name={rec_name!r} contradicts result.factor_name={res_obj.factor_name!r}."
                    )
                rec_prof = rec.get("profile")
                if rec_prof is not None and rec_prof != res_obj.profile:
                    raise ValueError(
                        f"Checkpoint envelope profile={rec_prof!r} contradicts result.profile={res_obj.profile!r}."
                    )
                req_dir = rec.get("requested_direction")
                if req_dir is not None:
                    validate_sign(req_dir, "checkpoint.requested_direction")
                cached_by_key[(res_obj.factor_name, str(fp))] = res_obj
            else:
                # Legacy v1 checkpoint record: validate structure so forged/corrupt files fail closed,
                # record profile for mismatch checks, and refuse reuse (force recomputation).
                res_obj = _deserialize_admission_result(rec)
                seen_profiles_by_name.setdefault(res_obj.factor_name, set()).add(res_obj.profile)
                legacy_skipped += 1

    return cached_by_key, seen_profiles_by_name, legacy_skipped


def _serialize_checkpoint_record(
    res: FactorAdmissionResult,
    *,
    eval_context_sha256: str,
    computation_fingerprint: str,
    requested_direction: Literal[1, -1] | None,
) -> str:
    envelope: dict[str, Any] = {
        "checkpoint_version": CHECKPOINT_SCHEMA_VERSION,
        "contract_version": ADMISSION_CONTRACT_VERSION,
        "eval_context_sha256": eval_context_sha256,
        "computation_fingerprint": computation_fingerprint,
        "factor_name": res.factor_name,
        "profile": str(res.profile),
        "requested_direction": int(requested_direction) if requested_direction is not None else None,
        "result": res.to_dict(),
    }
    return json.dumps(envelope, ensure_ascii=False, allow_nan=False)


def audit_factor_stream(
    factor_names: Iterable[str],
    loader: Callable[[str], pd.DataFrame],
    close: pd.DataFrame,
    *,
    eligible: pd.DataFrame,
    existing_library: Mapping[str, pd.DataFrame] | None = None,
    directions: Mapping[str, Literal[1, -1]] | None = None,
    truncated_loader: Callable[[str], pd.DataFrame | None] | None = None,
    primary_horizon: int = 20,
    entry_shift: int = 1,
    min_cross_section: int = 10,
    max_library_corr: float = 0.75,
    fdr_method: Literal["BH", "BY"] = "BY",
    fdr_alpha: float | None = 0.05,
    total_trials: int | None = None,
    strict_mode: bool = False,
    isolate_candidate_errors: bool = True,
    checkpoint_path: str | Path | None = None,
    profile: AdmissionProfile = "standard",
    factor_versions: Mapping[str, str] | Callable[[str], str | None] | None = None,
    **audit_kwargs: Any,
) -> BatchAdmissionResult:
    """Constant-memory streaming admission for large (1,000-3,000+) factor libraries.

    Loads one factor panel at a time via ``loader(name)``, immediately releases
    rejected panels, retains only compact rank-preserving matrices for admitted
    factors (for Gate 4 deduplication), supports versioned computation-identity
    JSONL checkpoint/resume via ``checkpoint_path``, and applies global FDR
    adjustment across all streamed factors (or ``total_trials`` when larger).

    Optional ``factor_versions`` supplies trusted immutable data version tokens
    per factor so cached rejected factors can be verified without calling
    ``loader(name)``; when omitted, each factor panel is streamed one at a time
    and verified by its canonical SHA-256 content digest.
    """
    if strict_mode:
        if fdr_alpha is None:
            fdr_alpha = 0.05
        fdr_method = "BY"
        audit_kwargs.setdefault("max_top_group_drop", 0.005)
        audit_kwargs.setdefault("require_overlay_cost_pass", True)

    if not isinstance(profile, str) or profile not in VALID_ADMISSION_PROFILES:
        raise ValueError(
            f"profile must be one of {VALID_ADMISSION_PROFILES}, got {profile!r}"
        )
    if fdr_method not in ("BH", "BY"):
        raise ValueError(f"fdr_method must be 'BH' or 'BY', got {fdr_method!r}")
    if fdr_alpha is not None:
        fdr_alpha = validate_float(fdr_alpha, "fdr_alpha", min_exclusive=0.0, max_inclusive=1.0)
    max_library_corr = validate_float(
        max_library_corr, "max_library_corr", min_exclusive=0.0, max_inclusive=1.0
    )
    primary_horizon = validate_int(primary_horizon, "primary_horizon", min_value=1)
    entry_shift = validate_int(entry_shift, "entry_shift", min_value=0)
    min_cross_section = validate_int(min_cross_section, "min_cross_section", min_value=2)

    if directions is not None:
        for k_dir, v_dir in directions.items():
            validate_sign(v_dir, f"directions[{k_dir!r}]")
    if existing_library is not None:
        for lib_name, lib_df in existing_library.items():
            validate_wide_frame_axes(lib_df, f"existing_library[{lib_name!r}]")
            validate_numeric_frame(lib_df, f"existing_library[{lib_name!r}]")

    validate_wide_frame_axes(close, "close")
    validate_numeric_frame(close, "close")
    validate_wide_frame_axes(eligible, "eligible")

    names = [validate_non_empty_str(n, "factor_names") for n in factor_names]
    if len(set(names)) != len(names):
        raise ValueError(
            "Duplicate factor names detected in audit_factor_stream; factor_names must be unique."
        )
    if not names:
        if total_trials is not None:
            validate_int(total_trials, "total_trials", min_value=1)
        return BatchAdmissionResult(
            results={},
            summary=pd.DataFrame(columns=_BATCH_SUMMARY_COLS),
            main_pool=(),
            gate_only=(),
            entry_overlay=(),
            rejected=(),
            regime_scoped=(),
            conditional_regime=(),
        )
    if total_trials is not None:
        total_trials = validate_int(total_trials, "total_trials", min_value=len(names))

    global_dir_raw = audit_kwargs.pop("direction", None)
    global_dir: Literal[1, -1] | None = (
        validate_sign(global_dir_raw, "direction") if global_dir_raw is not None else None
    )
    exec_px_opt = audit_kwargs.get("execution_price")
    px_for_mtm = exec_px_opt if isinstance(exec_px_opt, pd.DataFrame) else close
    precomputed_mtm = audit_kwargs.pop("precomputed_asset_returns", None)
    if precomputed_mtm is None:
        precomputed_mtm = _build_mtm_returns(px_for_mtm, carry_post_delist_nan=True)

    ckpt_file = Path(checkpoint_path) if checkpoint_path is not None else None
    cached_by_key: dict[tuple[str, str], FactorAdmissionResult] = {}
    seen_profiles_by_name: dict[str, set[str]] = {}
    eval_context_sha256 = ""
    if ckpt_file is not None:
        resolved_kwargs = _resolve_effective_audit_kwargs(audit_kwargs)
        # Gate 6 consumes this matrix even when close and execution prices
        # are unchanged. Hash it once per evaluation, outside the factor loop.
        resolved_kwargs["precomputed_asset_returns"] = precomputed_mtm
        eval_context_sha256 = compute_eval_context_sha256(
            profile=profile,
            strict_mode=strict_mode,
            primary_horizon=primary_horizon,
            entry_shift=entry_shift,
            min_cross_section=min_cross_section,
            max_library_corr=max_library_corr,
            fdr_method=fdr_method,
            fdr_alpha=fdr_alpha,
            total_trials=total_trials,
            isolate_candidate_errors=isolate_candidate_errors,
            close=close,
            eligible=eligible,
            existing_library=existing_library,
            resolved_audit_kwargs=resolved_kwargs,
        )
        if ckpt_file.exists():
            cached_by_key, seen_profiles_by_name, legacy_skipped = _parse_checkpoint_jsonl(ckpt_file)
            if legacy_skipped > 0:
                warnings.warn(
                    f"Ignoring {legacy_skipped} legacy checkpoint record(s) lacking versioned "
                    "computation identity proof; failing closed and recomputing.",
                    UserWarning,
                    stacklevel=2,
                )

    # Phase 1: Constant-memory streaming evaluation against pre-existing library only
    # (defers intra-stream dedup until after global FDR so FDR-rejected factors cannot
    # ghost-block stronger correlated factors).
    base_library: dict[str, pd.DataFrame] = (
        {k: _compact_panel_frame(v) for k, v in existing_library.items()}
        if existing_library
        else {}
    )
    tentative_panels: dict[str, pd.DataFrame] = {}
    raw_results: dict[str, FactorAdmissionResult] = {}
    raw_pvals: dict[str, float | None] = {}
    use_abs_daily_corr = bool(audit_kwargs.get("use_abs_daily_corr", True))
    min_overlap_dates = validate_int(
        audit_kwargs.get("min_overlap_dates", 0), "min_overlap_dates", min_value=0
    )
    max_library_r2_raw = audit_kwargs.get("max_library_r2", 0.70)
    max_library_r2_val: float | None = (
        validate_float(max_library_r2_raw, "max_library_r2", min_exclusive=0.0, max_inclusive=1.0)
        if max_library_r2_raw is not None
        else None
    )
    tradable_opt = audit_kwargs.get("tradable")
    tradable_elig_mask = _build_tradable_eligible_mask(
        eligible,
        tradable_opt if isinstance(tradable_opt, pd.DataFrame) else None,
        px_for_mtm.index,
        entry_shift=entry_shift,
    )
    regime_mask_opt = audit_kwargs.get("regime_mask")
    rm_sorted_opt: pd.Series | None = None
    if regime_mask_opt is not None:
        rm_sorted_opt = validate_and_sort_label_series(regime_mask_opt, "regime_mask")
        if not pd.api.types.is_bool_dtype(rm_sorted_opt.dtype):
            raise TypeError(
                f"Parameter 'regime_mask' must have boolean dtype, got {rm_sorted_opt.dtype}."
            )
        if rm_sorted_opt.isna().any():
            raise ValueError("Parameter 'regime_mask' must not contain NaN/NA values.")

    if ckpt_file is not None:
        ckpt_file.parent.mkdir(parents=True, exist_ok=True)

    stream_no_overlap_names: set[str] = set()
    stream_errored_names: set[str] = set()

    def _resolve_version_token(fname: str) -> str | None:
        if factor_versions is None:
            return None
        raw_v = factor_versions(fname) if callable(factor_versions) else factor_versions.get(fname)
        if raw_v is None:
            return None
        return validate_non_empty_str(raw_v, f"factor_versions[{fname!r}]")

    for name in names:
        cand_dir = directions.get(name, global_dir) if directions else global_dir
        if name in seen_profiles_by_name and profile not in seen_profiles_by_name[name]:
            other_prof = sorted(seen_profiles_by_name[name])[0]
            raise ValueError(
                f"Checkpoint entry for {name!r} has profile={other_prof!r}, "
                f"which does not match requested profile={profile!r}."
            )

        f_df: pd.DataFrame | None = None
        trunc_df: pd.DataFrame | None = None
        trunc_loaded = False
        fp: str | None = None
        load_exc: BaseException | None = None

        if ckpt_file is not None:
            ver_token = _resolve_version_token(name)
            trunc_mode: str | None = None
            trunc_digest: str | None = None
            if truncated_loader is not None:
                try:
                    trunc_df = truncated_loader(name)
                    trunc_loaded = True
                    if trunc_df is not None:
                        trunc_mode = "content_sha256"
                        trunc_digest = hash_frame_canonical(trunc_df)
                    else:
                        trunc_mode = "none"
                        trunc_digest = ""
                except Exception as exc:
                    if not isolate_candidate_errors:
                        raise
                    load_exc = exc

            if load_exc is None:
                if ver_token is not None:
                    fp = compute_factor_checkpoint_fingerprint(
                        eval_context_sha256=eval_context_sha256,
                        factor_name=name,
                        requested_direction=cand_dir,
                        factor_data_mode="version_id",
                        factor_data_digest=hash_version_token(ver_token),
                        truncated_data_mode=trunc_mode,
                        truncated_data_digest=trunc_digest,
                    )
                else:
                    try:
                        f_df = loader(name)
                        fp = compute_factor_checkpoint_fingerprint(
                            eval_context_sha256=eval_context_sha256,
                            factor_name=name,
                            requested_direction=cand_dir,
                            factor_data_mode="content_sha256",
                            factor_data_digest=hash_frame_canonical(f_df),
                            truncated_data_mode=trunc_mode,
                            truncated_data_digest=trunc_digest,
                        )
                    except Exception as exc:
                        if not isolate_candidate_errors:
                            raise
                        load_exc = exc

            if load_exc is None and fp is not None and (name, fp) in cached_by_key:
                res = cached_by_key[(name, fp)]
                raw_results[name] = res
                raw_pvals[name] = _effective_admission_pvalue(res)
                if res.admitted:
                    try:
                        if f_df is None:
                            f_df = loader(name)
                        tentative_panels[name] = _compact_panel_frame(f_df)
                    except Exception as exc:
                        if not isolate_candidate_errors:
                            raise
                        warnings.warn(
                            f"Failed to reload checkpointed admitted factor {name!r} for Gate 4 dedup; failing closed: {exc}",
                            UserWarning,
                            stacklevel=2,
                        )
                        stream_errored_names.add(name)
                        res = _error_reject_result(name, exc, cand_dir, profile=profile)
                        raw_results[name] = res
                        raw_pvals[name] = 1.0
                del f_df, trunc_df
                continue

        if load_exc is not None:
            stream_errored_names.add(name)
            res = _error_reject_result(name, load_exc, cand_dir, profile=profile)
        else:
            try:
                if f_df is None:
                    f_df = loader(name)
                validate_wide_frame_axes(f_df, f"factor[{name!r}]")
                for _col, _dt in zip(f_df.columns, f_df.dtypes, strict=True):
                    validate_real_numeric_dtype(_dt, f"factor[{name!r}][{_col!r}]")
                if not _has_panel_overlap(f_df, close, eligible, regime_mask=rm_sorted_opt):
                    stream_no_overlap_names.add(name)
                    res = _no_overlap_reject_result(
                        name,
                        cand_dir,
                        profile=profile,
                        min_coverage=audit_kwargs.get("min_coverage"),
                    )
                else:
                    if not trunc_loaded and truncated_loader is not None:
                        trunc_df = truncated_loader(name)
                        trunc_loaded = True
                    res = audit_factor_admission(
                        name,
                        f_df,
                        close,
                        eligible=eligible,
                        existing_library=base_library if base_library else None,
                        primary_horizon=primary_horizon,
                        entry_shift=entry_shift,
                        min_cross_section=min_cross_section,
                        max_library_corr=max_library_corr,
                        direction=cand_dir,
                        truncated_factor=trunc_df,
                        precomputed_asset_returns=precomputed_mtm,
                        profile=profile,
                        **audit_kwargs,
                    )
            except Exception as exc:
                if not isolate_candidate_errors:
                    raise
                stream_errored_names.add(name)
                res = _error_reject_result(name, exc, cand_dir, profile=profile)

        raw_results[name] = res
        raw_pvals[name] = _effective_admission_pvalue(res)

        if res.admitted and f_df is not None:
            tentative_panels[name] = _compact_panel_frame(f_df)
        del f_df, trunc_df

        if ckpt_file is not None and fp is not None:
            line_out = _serialize_checkpoint_record(
                res,
                eval_context_sha256=eval_context_sha256,
                computation_fingerprint=fp,
                requested_direction=cand_dir,
            )
            with ckpt_file.open("a", encoding="utf-8") as fh:
                fh.write(line_out + "\n")
                fh.flush()

    return _apply_batch_fdr_and_dedup(
        ordered_candidate_names=names,
        raw_results=raw_results,
        raw_pvals=raw_pvals,
        candidate_panels=tentative_panels,
        base_library=base_library,
        eligible=eligible,
        directions=directions,
        global_dir=global_dir,
        profile=profile,
        fdr_method=fdr_method,
        fdr_alpha=fdr_alpha,
        total_trials=total_trials,
        min_cross_section=min_cross_section,
        max_library_corr=max_library_corr,
        max_library_r2=max_library_r2_val,
        use_abs_daily_corr=use_abs_daily_corr,
        min_overlap_dates=min_overlap_dates,
        tradable_eligible=tradable_elig_mask,
        deprioritized_names=stream_no_overlap_names | stream_errored_names,
    )

def _evaluation_commit(explicit: str) -> str:
    """Resolve only this package's checkout, never the caller's repository."""
    if not isinstance(explicit, str):
        raise TypeError("factor_evaluation_commit must be a string")
    if explicit.strip():
        return explicit.strip()
    root = Path(__file__).resolve().parents[2]
    if (root / ".git").exists():
        try:
            return subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "--verify", "HEAD"],
                text=True, timeout=5,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    raise ValueError("Provide factor_evaluation_commit when exporting outside a Git checkout")


def export_admitted_factors_manifest(
    batch: BatchAdmissionResult,
    output_path: str | Path | None = None,
    *,
    factor_compute_commit: str = "",
    factor_evaluation_commit: str = "",
    generated_at: str | None = None,
    default_horizon: int = 20,
    factor_evaluation_version: str = "",
    eval_universe: str = "",
    eval_window: str = "",
    source_repo: str = "",
    include_metrics: bool = False,
) -> dict[str, Any]:
    """Export admitted factors (MAIN_POOL / GATE_ONLY / ENTRY_OVERLAY / REGIME_SCOPED) as ``factor_manifest/1.0``.

    Consumed read-only by ``strategy-evaluation`` Gate 1 whitelist validation.
    Always embeds a canonical ``manifest_sha256`` tamper-detection digest.
    """
    fallback_horizon = validate_int(default_horizon, "default_horizon", min_value=1)

    q_map: dict[str, float] = {}
    if isinstance(batch.summary, pd.DataFrame) and not batch.summary.empty:
        if "factor_name" in batch.summary.columns and "fdr_q" in batch.summary.columns:
            for fn, fq in zip(
                batch.summary["factor_name"], batch.summary["fdr_q"], strict=False
            ):
                if fq is not None and np.isfinite(float(fq)):
                    q_map[str(fn)] = float(fq)

    factors_map: dict[str, dict[str, Any]] = {}
    for name, res in sorted(batch.results.items(), key=lambda kv: str(kv[0])):
        if not res.admitted or res.route == "REJECT":
            continue
        if res.route not in ADMITTED_ROUTES:
            raise ValueError(
                f"Factor {name!r} has invalid admitted route={res.route!r}; expected {ADMITTED_ROUTES}."
            )
        raw_dir = 1 if res.effective_direction is None else res.effective_direction
        if (
            isinstance(raw_dir, (bool, np.bool_))
            or not isinstance(raw_dir, (int, np.integer))
            or raw_dir not in (-1, 1)
        ):
            raise ValueError(
                f"Factor {name!r} has invalid effective_direction={raw_dir!r}; expected 1 or -1."
            )
        if res.route == "ENTRY_OVERLAY":
            ovl_g6 = [g for g in res.gates if g.name == "gate6_overlay_tradability"]
            gate6_ok = bool(ovl_g6) and all(g.passed for g in ovl_g6)
        else:
            g6_checks = [
                g for g in res.gates if "gate6" in g.name.lower() or "tradab" in g.name.lower()
            ]
            gate6_ok = bool(g6_checks) and all(g.passed for g in g6_checks)
        if (
            res.half_life_days is not None
            and np.isfinite(res.half_life_days)
            and res.half_life_days >= 1.0
        ):
            best_h = int(round(float(res.half_life_days)))
        else:
            best_h = fallback_horizon

        entry: dict[str, Any] = {
            "route": str(res.route),
            "direction": int(raw_dir),
            "best_horizon": best_h,
            "gate6_pass": bool(gate6_ok),
        }
        if res.profile != "standard":
            entry["profile"] = str(res.profile)
        if res.route == "REGIME_SCOPED":
            if res.valid_regime:
                entry["valid_regime"] = str(res.valid_regime)
            if res.eval_window_days > 0:
                entry["eval_window_days"] = int(res.eval_window_days)

        if include_metrics:
            entry["icir"] = _json_float(res.non_overlapping_icir)
            entry["tstat"] = _json_float(res.non_overlapping_tstat)
            eff_raw_p = (
                res.short_horizon_pvalue
                if res.route == "ENTRY_OVERLAY" and math.isfinite(res.short_horizon_pvalue)
                else res.non_overlapping_pvalue
            )
            entry["raw_p"] = _json_float(eff_raw_p)
            entry["q_value"] = _json_float(q_map[str(name)]) if str(name) in q_map else None
            entry["half_life_days"] = _json_float(res.half_life_days)
            entry["gate6_excess_1x"] = _json_float(res.top_active_excess)
            entry["gate6_excess_2x"] = _json_float(res.stress_top_active_excess)
            entry["gate7_retention"] = _json_float(res.ic_retention_ratio)
            if res.valid_regime:
                entry["valid_regime"] = str(res.valid_regime)
            if res.eval_window_days > 0:
                entry["eval_window_days"] = int(res.eval_window_days)

        if res.route == "CONDITIONAL_REGIME" or res.target_regimes:
            entry["target_regimes"] = list(res.target_regimes)
            if (
                isinstance(res.regime_affinity, (bool, np.bool_))
                or not isinstance(res.regime_affinity, (int, np.integer))
                or res.regime_affinity not in (-1, 0, 1)
            ):
                raise ValueError(
                    f"Factor {name!r} has invalid regime_affinity={res.regime_affinity!r}; expected -1, 0, or 1."
                )
            entry["regime_affinity"] = int(res.regime_affinity)
            if res.conditional_icir_by_regime is not None:
                entry["conditional_icir_by_regime"] = {
                    str(k): _json_float(v) for k, v in res.conditional_icir_by_regime.items()
                }
            if math.isfinite(res.off_regime_floor_ic):
                entry["off_regime_floor_ic"] = _json_float(res.off_regime_floor_ic)
            if res.conditional_audit_meta is not None:
                entry["conditional_audit_meta"] = dict(res.conditional_audit_meta)
        factors_map[str(name)] = entry

    manifest: dict[str, Any] = {
        "schema_version": "factor_manifest/1.0",
        "factor_compute_commit": factor_compute_commit,
        "factor_evaluation_commit": _evaluation_commit(factor_evaluation_commit),
        "generated_at": datetime.now(UTC).isoformat() if generated_at is None else generated_at,
        "factors": factors_map,
    }
    if factor_evaluation_version:
        manifest["factor_evaluation_version"] = str(factor_evaluation_version)
    if eval_universe:
        manifest["eval_universe"] = str(eval_universe)
    if eval_window:
        manifest["eval_window"] = str(eval_window)
    if source_repo:
        manifest["source_repo"] = str(source_repo)

    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)
    manifest_errors = validate_factor_manifest(manifest)
    if manifest_errors:
        raise ValueError(f"Generated manifest failed self-validation: {'; '.join(manifest_errors)}")

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{out.name}.", suffix=".tmp", dir=str(out.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_name, out)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
    return manifest


__all__ = [
    "ADMITTED_ROUTES",
    "ALL_ROUTES",
    "ALLOWED_MANIFEST_SCHEMAS",
    "AdmissionGateCheck",
    "BatchAdmissionResult",
    "FactorAdmissionResult",
    "FactorRouteDecision",
    "audit_factor_admission",
    "audit_factor_batch",
    "audit_factor_stream",
    "compute_manifest_sha256",
    "export_admitted_factors_manifest",
    "validate_factor_manifest",
]
