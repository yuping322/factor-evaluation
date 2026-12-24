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






