"""Conditional Regime Admission Protocol (C1-C6 Gates) for Alpha-Governor v11.

Pure NumPy/Pandas implementation (zero SciPy dependency, 100% deterministic).
Admits regime-specialist factors that fail unconditional full-sample ICIR gates
but deliver statistically verified, economically robust, and off-regime-safe
alpha inside their target market regimes.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from factor_evaluation._validate import (
    validate_and_sort_label_series,
    validate_and_sort_time_series,
    validate_float,
    validate_int,
    validate_non_empty_str,
)
from factor_evaluation.admission import AdmissionGateCheck, FactorRouteDecision


@dataclass(frozen=True, slots=True)
class ConditionalRegimeConfig:
    """Thresholds for the C1-C6 Conditional Regime Admission Protocol."""

    target_icir_min: float = 0.65
    interaction_tstat_min: float = 2.50
    min_active_days: int = 250
    min_distinct_episodes: int = 4
    min_episode_gap_days: int = 10
    loeo_min_icir: float = 0.40
    off_regime_mean_ic_min: float = -0.015
    off_regime_floor_ic_min: float = -0.040
    lag_stress_days: int = 5
    lag_stress_icir_min: float = 0.45
    lag_stress_retention_min: float = 0.60
    permutation_trials: int = 2000
    permutation_block_size: int = 20
    permutation_pvalue_max: float = 0.01
    hac_lags: int = 5
    random_seed: int = 20261221
    annualization_factor: float = 252.0
    horizon: int = 1

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate all numeric/integer bounds (rejecting booleans and NaNs)."""
        validate_float(self.target_icir_min, "target_icir_min")
        validate_float(self.interaction_tstat_min, "interaction_tstat_min")
        validate_int(self.min_active_days, "min_active_days", min_value=2)
        validate_int(self.min_distinct_episodes, "min_distinct_episodes", min_value=1)
        validate_int(self.min_episode_gap_days, "min_episode_gap_days", min_value=0)
        validate_float(self.loeo_min_icir, "loeo_min_icir")
        validate_float(self.off_regime_mean_ic_min, "off_regime_mean_ic_min")
        validate_float(self.off_regime_floor_ic_min, "off_regime_floor_ic_min")
        validate_int(self.lag_stress_days, "lag_stress_days", min_value=1)
        validate_float(self.lag_stress_icir_min, "lag_stress_icir_min")
        validate_float(
            self.lag_stress_retention_min, "lag_stress_retention_min", min_value=0.0
        )
        validate_int(self.permutation_trials, "permutation_trials", min_value=1)
        validate_int(self.permutation_block_size, "permutation_block_size", min_value=1)
        validate_float(
            self.permutation_pvalue_max,
            "permutation_pvalue_max",
            min_exclusive=0.0,
            max_inclusive=1.0,
        )
        validate_int(self.hac_lags, "hac_lags", min_value=0)
        validate_int(self.random_seed, "random_seed", min_value=0)
        validate_float(self.annualization_factor, "annualization_factor", min_exclusive=0.0)
        validate_int(self.horizon, "horizon", min_value=1)


@dataclass(frozen=True, slots=True)
class ConditionalRegimeResult:
    """Full audit result for a conditional-regime factor candidate."""

    factor_name: str
    admitted: bool
    route: FactorRouteDecision
    target_regimes: tuple[str, ...]
    regime_affinity: int
    gates: tuple[AdmissionGateCheck, ...]
    target_icir_oos: float
    interaction_tstat: float
    active_days: int
    distinct_episodes: int
    loeo_min_icir: float
    off_regime_mean_ic: float
    off_regime_floor_ic: float
    lag5_icir: float
    permutation_pvalue: float
    conditional_icir_by_regime: dict[str, float]
    conditional_audit_meta: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_name": self.factor_name,
            "admitted": bool(self.admitted),
            "route": self.route,
            "target_regimes": list(self.target_regimes),
            "regime_affinity": int(self.regime_affinity),
            "target_icir_oos": _safe_json_float(self.target_icir_oos),
            "interaction_tstat": _safe_json_float(self.interaction_tstat),
            "active_days": int(self.active_days),
            "distinct_episodes": int(self.distinct_episodes),
            "loeo_min_icir": _safe_json_float(self.loeo_min_icir),
            "off_regime_mean_ic": _safe_json_float(self.off_regime_mean_ic),
            "off_regime_floor_ic": _safe_json_float(self.off_regime_floor_ic),
            "lag5_icir": _safe_json_float(self.lag5_icir),
            "permutation_pvalue": _safe_json_float(self.permutation_pvalue),
            "conditional_icir_by_regime": {
                k: _safe_json_float(v) for k, v in self.conditional_icir_by_regime.items()
            },
            "conditional_audit_meta": dict(self.conditional_audit_meta),
            "gates": [g.to_dict() for g in self.gates],
        }


def _safe_json_float(val: float) -> float | None:
    f = float(val)
    return f if math.isfinite(f) else None


def _annualized_icir(values: np.ndarray, ann_factor: float = 252.0) -> float:
    finite = values[np.isfinite(values)]
    if finite.size < 2:
        return float("nan")
    std = float(np.std(finite, ddof=1))
    if not math.isfinite(std) or std <= 1e-12:
        return float("nan")
    return float(np.mean(finite) / std * math.sqrt(ann_factor))


def _newey_west_interaction_tstat(
    ic: np.ndarray,
    active_mask: np.ndarray,
    max_lags: int = 5,
) -> tuple[float, float]:
    """OLS regression IC_t = alpha + beta * D_t + eps_t with Newey-West HAC SE.

    Returns ``(beta, t_stat_beta)``.
    """
    valid = np.isfinite(ic)
    y = ic[valid].astype(np.float64)
    d = active_mask[valid].astype(np.float64)
    n = y.size
    if n < 10:
        return float("nan"), float("nan")
    n1 = float(np.sum(d))
    n0 = float(n) - n1
    if n1 < 5 or n0 < 5:
        return float("nan"), float("nan")

    X = np.column_stack([np.ones(n, dtype=np.float64), d])
    xtx = X.T @ X
    det = float(xtx[0, 0] * xtx[1, 1] - xtx[0, 1] * xtx[1, 0])
    if abs(det) <= 1e-15:
        return float("nan"), float("nan")
    xtx_inv = np.array(
        [[xtx[1, 1], -xtx[0, 1]], [-xtx[1, 0], xtx[0, 0]]],
        dtype=np.float64,
    ) / det
    beta_hat = xtx_inv @ (X.T @ y)
    resid = y - X @ beta_hat

    # Newey-West Bartlett kernel covariance S = sum_{l=-L}^L w_l * Gamma_l
    xu = X * resid[:, None]
    S = xu.T @ xu
    L = min(max(0, int(max_lags)), n - 1)
    for lag in range(1, L + 1):
        w = 1.0 - lag / float(L + 1)
        gamma = xu[lag:].T @ xu[:-lag]
        S = S + w * (gamma + gamma.T)

    cov = xtx_inv @ S @ xtx_inv
    var_beta = float(cov[1, 1])
    if not math.isfinite(var_beta) or var_beta <= 1e-18:
        return float(beta_hat[1]), float("nan")
    t_stat = float(beta_hat[1] / math.sqrt(var_beta))
    return float(beta_hat[1]), t_stat


def _segment_episodes(active_mask: np.ndarray, min_gap: int = 10) -> list[np.ndarray]:
    """Split boolean active_mask into distinct contiguous episodes.

    Gaps shorter than ``min_gap`` days are bridged into the same episode so brief
    chatter does not inflate episode count.
    """
    idx = np.flatnonzero(active_mask)
    if idx.size == 0:
        return []
    episodes: list[list[int]] = [[int(idx[0])]]
    for pos in idx[1:]:
        if int(pos) - episodes[-1][-1] > min_gap:
            episodes.append([int(pos)])
        else:
            episodes[-1].append(int(pos))
    return [np.array(ep, dtype=np.int64) for ep in episodes]


def _circular_block_permutation_pvalue(
    ic: np.ndarray,
    active_mask: np.ndarray,
    observed_icir: float,
    *,
    n_trials: int = 2000,
    block_size: int = 20,
    seed: int = 20261221,
    ann_factor: float = 252.0,
) -> float:
    """One-sided empirical p-value via circular-block shifts of the regime mask."""
    valid = np.isfinite(ic)
    y = ic[valid].astype(np.float64)
    m = active_mask[valid].astype(bool)
    n = y.size
    if n < 20 or not math.isfinite(observed_icir) or int(np.sum(m)) < 5:
        return 1.0

    rng = np.random.default_rng(int(seed))
    bs = max(1, min(int(block_size), n // 2))
    n_blocks = int(math.ceil(n / float(bs)))
    blocks = [m[i * bs : min((i + 1) * bs, n)] for i in range(n_blocks)]
    sqrt_ann = math.sqrt(ann_factor)

    exceed = 0
    trials = max(1, int(n_trials))
    for _ in range(trials):
        # Randomly permute blocks and apply a random circular offset
        order = rng.permutation(n_blocks)
        perm_mask = np.concatenate([blocks[k] for k in order])[:n]
        shift = int(rng.integers(0, n))
        if shift > 0:
            perm_mask = np.roll(perm_mask, shift)
        sub = y[perm_mask]
        if sub.size < 2:
            continue
        std = float(np.std(sub, ddof=1))
        if std <= 1e-12:
            continue
        icir_sim = float(np.mean(sub) / std * sqrt_ann)
        if icir_sim >= observed_icir:
            exceed += 1
    return float((exceed + 1) / (trials + 1))


def _infer_regime_affinity(target_regimes: Collection[str]) -> int:
    upper = {str(r).upper() for r in target_regimes}
    has_on = bool(upper & {"RISK_ON", "BULL", "HIGH_VOL_EXPANSION"})
    has_off = bool(upper & {"RISK_OFF", "STRESS", "BEAR", "DEFENSIVE"})
    if has_on and not has_off:
        return 1
    if has_off and not has_on:
        return -1
    return 0


def evaluate_conditional_regime(
    factor_name: str,
    ic_series: pd.Series,
    regime_series: pd.Series,
    target_regimes: Sequence[str],
    *,
    config: ConditionalRegimeConfig | None = None,
    regime_affinity_override: int | None = None,
) -> ConditionalRegimeResult:
    """Run the 6-gate (C1-C6) Conditional Regime Admission Protocol on a factor's OOS IC series.

    Parameters
    ----------
    factor_name : str
        Canonical factor identifier.
    ic_series : pd.Series
        Daily cross-sectional Rank-IC series indexed by trading date.
    regime_series : pd.Series
        Strictly causal point-in-time discrete regime labels aligned by date
        (e.g., ``"RISK_ON"``, ``"NEUTRAL"``, ``"RISK_OFF"``, ``"STRESS"``).
    target_regimes : Sequence[str]
        Target regime labels where the factor is hypothesized to fire.
    config : ConditionalRegimeConfig, optional
        Threshold configuration for C1-C6 gates.
    regime_affinity_override : int, optional
        Explicit affinity in ``{-1, 0, 1}``; inferred from ``target_regimes`` when omitted.
    """
    factor_name = validate_non_empty_str(factor_name, "factor_name")
    cfg = config or ConditionalRegimeConfig()
    cfg.validate()
    if isinstance(target_regimes, (str, bytes)):
        raise TypeError("target_regimes must be a sequence of regime strings, not a bare string.")
    targets = tuple(sorted({str(r).strip().upper() for r in target_regimes if str(r).strip()}))
    if not targets:
        raise ValueError("target_regimes must contain at least one non-empty regime label.")

    if regime_affinity_override is not None:
        if isinstance(regime_affinity_override, (bool, np.bool_)) or regime_affinity_override not in (
            -1,
            0,
            1,
        ):
            raise ValueError(
                f"regime_affinity_override must be in {{-1, 0, 1}}; got {regime_affinity_override!r}"
            )
        affinity = int(regime_affinity_override)
    else:
        affinity = _infer_regime_affinity(targets)

    # Validate unique timestamps, sort chronologically, and guard None/NA BEFORE str coercion
    ic_sorted = validate_and_sort_time_series(ic_series, "ic_series")
    reg_sorted = validate_and_sort_label_series(regime_series, "regime_series")
    ic_clean = pd.to_numeric(ic_sorted, errors="coerce").astype(np.float64)
    reg_notna = reg_sorted.notna()
    reg_clean = reg_sorted.where(reg_notna, "").astype(str).str.strip().str.upper()
    common_idx = ic_clean.index.intersection(reg_clean.index).sort_values()

    ic_aligned = ic_clean.reindex(common_idx).to_numpy(dtype=np.float64)
    reg_notna_aligned = reg_notna.reindex(common_idx, fill_value=False).to_numpy(dtype=bool)
    reg_aligned = reg_clean.reindex(common_idx).to_numpy(dtype=object)
    valid_mask = (
        np.isfinite(ic_aligned)
        & reg_notna_aligned
        & (reg_aligned != "")
        & (reg_aligned != "NAN")
        & (reg_aligned != "NONE")
        & (reg_aligned != "<NA>")
    )
    eff_ann = float(cfg.annualization_factor) / float(cfg.horizon)
    ic_arr = ic_aligned[valid_mask]
    reg_arr = reg_aligned[valid_mask]

    target_set = set(targets)
    active_cal = np.array(
        [
            bool(reg_notna_aligned[i]) and (reg_aligned[i] in target_set)
            for i in range(len(reg_aligned))
        ],
        dtype=bool,
    )
    active_mask = np.array([r in target_set for r in reg_arr], dtype=bool)
    off_mask = ~active_mask

    # Per-regime ICIR map
    icir_by_regime: dict[str, float] = {}
    for label in sorted(set(reg_arr.tolist())):
        lbl_mask = reg_arr == label
        icir_by_regime[str(label)] = _annualized_icir(ic_arr[lbl_mask], eff_ann)

    # C1: Target OOS ICIR
    target_icir = _annualized_icir(ic_arr[active_mask], eff_ann)
    c1_pass = math.isfinite(target_icir) and target_icir >= cfg.target_icir_min

    # C2: HAC interaction t-stat (enforce >= horizon - 1 lags for overlapping multi-day IC)
    eff_hac_lags = max(int(cfg.hac_lags), int(cfg.horizon) - 1)
    beta_diff, t_stat = _newey_west_interaction_tstat(ic_arr, active_mask, max_lags=eff_hac_lags)
    c2_pass = math.isfinite(t_stat) and t_stat >= cfg.interaction_tstat_min

    # C3: Sample breadth + distinct episodes on calendar grid + Leave-One-Episode-Out (LOEO)
    active_days = int(np.sum(active_mask))
    cal_episodes = _segment_episodes(active_cal & valid_mask, min_gap=cfg.min_episode_gap_days)
    n_episodes = len(cal_episodes)
    loeo_icirs: list[float] = []
    if n_episodes >= 2:
        for drop_i in range(n_episodes):
            keep_idx = np.concatenate([ep for j, ep in enumerate(cal_episodes) if j != drop_i])
            loeo_icirs.append(_annualized_icir(ic_aligned[keep_idx], eff_ann))
        loeo_min = (
            float(min(loeo_icirs))
            if loeo_icirs and all(math.isfinite(x) for x in loeo_icirs)
            else float("nan")
        )
    else:
        loeo_min = float("nan")
    c3_pass = (
        active_days >= cfg.min_active_days
        and n_episodes >= cfg.min_distinct_episodes
        and math.isfinite(loeo_min)
        and loeo_min >= cfg.loeo_min_icir
    )

    # C4: Off-regime safety floor (mean + worst individual off-regime bucket)
    if int(np.sum(off_mask)) >= 5:
        off_mean_ic = float(np.mean(ic_arr[off_mask]))
        off_bucket_means = [
            float(np.mean(ic_arr[reg_arr == lbl]))
            for lbl in sorted(set(reg_arr[off_mask].tolist()))
            if int(np.sum(reg_arr == lbl)) >= 5
        ]
        off_floor_ic = min(off_bucket_means) if off_bucket_means else off_mean_ic
    else:
        off_mean_ic = float("nan")
        off_floor_ic = float("nan")
    c4_pass = (
        math.isfinite(off_mean_ic)
        and math.isfinite(off_floor_ic)
        and off_mean_ic >= cfg.off_regime_mean_ic_min
        and off_floor_ic >= cfg.off_regime_floor_ic_min
    )

    # C5: +lag_stress_days lag stress test on UNCOMPRESSED calendar grid (so masking
    # post-regime transition days as NaN cannot bypass lag stress).
    lag = max(1, int(cfg.lag_stress_days))
    if active_cal.size > lag:
        lagged_cal = np.zeros_like(active_cal)
        lagged_cal[lag:] = active_cal[:-lag]
        lag_vals = ic_aligned[lagged_cal]
        n_lag_tot = int(lag_vals.size)
        n_lag_fin = int(np.isfinite(lag_vals).sum())
        trans_mask = lagged_cal & (~active_cal)
        n_trans = int(trans_mask.sum())
        trans_fin_ok = True
        if n_trans > 0:
            trans_fin_ok = (int(np.isfinite(ic_aligned[trans_mask]).sum()) / float(n_trans)) >= 0.75
        if n_lag_tot >= 2 and trans_fin_ok and (n_lag_fin / float(n_lag_tot)) >= 0.90:
            lag5_icir = _annualized_icir(np.where(np.isfinite(lag_vals), lag_vals, 0.0), eff_ann)
        else:
            lag5_icir = float("nan")
    else:
        lag5_icir = float("nan")
    retention_floor = (
        cfg.lag_stress_retention_min * target_icir
        if math.isfinite(target_icir) and target_icir > 0.0
        else cfg.lag_stress_icir_min
    )
    base_c5_floor = max(cfg.lag_stress_icir_min, 0.0)
    c5_threshold = (
        max(base_c5_floor, retention_floor)
        if math.isfinite(target_icir) and target_icir > 0.0 and math.isfinite(retention_floor)
        else base_c5_floor
    )
    c5_pass = math.isfinite(lag5_icir) and lag5_icir >= c5_threshold

    # C6: Circular-block permutation null
    perm_p = _circular_block_permutation_pvalue(
        ic_arr,
        active_mask,
        target_icir,
        n_trials=cfg.permutation_trials,
        block_size=cfg.permutation_block_size,
        seed=cfg.random_seed,
        ann_factor=eff_ann,
    )
    c6_pass = math.isfinite(perm_p) and perm_p < cfg.permutation_pvalue_max

    gates = (
        AdmissionGateCheck(
            name="C1_target_icir_oos",
            passed=c1_pass,
            metric_value=target_icir,
            threshold=cfg.target_icir_min,
            detail=f"target_icir_oos={target_icir:.3f} vs >= {cfg.target_icir_min:.2f}",
        ),
        AdmissionGateCheck(
            name="C2_hac_interaction_tstat",
            passed=c2_pass,
            metric_value=t_stat,
            threshold=cfg.interaction_tstat_min,
            detail=f"beta={beta_diff:.4f}, hac_t={t_stat:.2f} vs >= {cfg.interaction_tstat_min:.2f}",
        ),
        AdmissionGateCheck(
            name="C3_episodes_and_loeo",
            passed=c3_pass,
            metric_value=loeo_min,
            threshold=cfg.loeo_min_icir,
            detail=(
                f"active_days={active_days}>={cfg.min_active_days}, "
                f"episodes={n_episodes}>={cfg.min_distinct_episodes}, "
                f"loeo_min_icir={loeo_min:.3f}>={cfg.loeo_min_icir:.2f}"
            ),
        ),
        AdmissionGateCheck(
            name="C4_off_regime_safety",
            passed=c4_pass,
            metric_value=off_floor_ic,
            threshold=cfg.off_regime_floor_ic_min,
            detail=(
                f"off_mean_ic={off_mean_ic:.4f}>={cfg.off_regime_mean_ic_min:.3f}, "
                f"off_floor_ic={off_floor_ic:.4f}>={cfg.off_regime_floor_ic_min:.3f}"
            ),
        ),
        AdmissionGateCheck(
            name="C5_lag5_stress",
            passed=c5_pass,
            metric_value=lag5_icir,
            threshold=c5_threshold,
            detail=f"lag+{lag}d_icir={lag5_icir:.3f} vs min={cfg.lag_stress_icir_min:.2f}",
        ),
        AdmissionGateCheck(
            name="C6_block_permutation_null",
            passed=c6_pass,
            metric_value=perm_p,
            threshold=cfg.permutation_pvalue_max,
            detail=f"B={cfg.permutation_trials}, block={cfg.permutation_block_size}, p={perm_p:.4f}",
        ),
    )

    admitted = all(g.passed for g in gates)
    route: FactorRouteDecision = "CONDITIONAL_REGIME" if admitted else "REJECT"
    audit_meta: dict[str, Any] = {
        "active_days": active_days,
        "distinct_episodes": n_episodes,
        "loeo_min_icir": _safe_json_float(loeo_min),
        "interaction_tstat": _safe_json_float(t_stat),
        "off_regime_mean_ic": _safe_json_float(off_mean_ic),
        "lag5_icir": _safe_json_float(lag5_icir),
        "permutation_pvalue": _safe_json_float(perm_p),
        "permutation_trials": int(cfg.permutation_trials),
    }

    return ConditionalRegimeResult(
        factor_name=str(factor_name),
        admitted=admitted,
        route=route,
        target_regimes=targets,
        regime_affinity=affinity,
        gates=gates,
        target_icir_oos=target_icir,
        interaction_tstat=t_stat,
        active_days=active_days,
        distinct_episodes=n_episodes,
        loeo_min_icir=loeo_min,
        off_regime_mean_ic=off_mean_ic,
        off_regime_floor_ic=off_floor_ic,
        lag5_icir=lag5_icir,
        permutation_pvalue=perm_p,
        conditional_icir_by_regime=icir_by_regime,
        conditional_audit_meta=audit_meta,
    )


__all__ = [
    "ConditionalRegimeConfig",
    "ConditionalRegimeResult",
    "evaluate_conditional_regime",
]
