"""Versioned checkpoint computation-identity contract for streaming factor admission.

Provides streaming-friendly, canonical SHA-256 fingerprinting of all evaluation inputs
and parameters so stale checkpoints can never contaminate new admission decisions when
any material input (factor content/version, direction, profile, dates, prices, masks,
costs, library, exposures, gate thresholds, or multiple-testing config) changes.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from factor_evaluation.results import METHOD_VERSION

CHECKPOINT_SCHEMA_VERSION: str = "admission_checkpoint/2.0"
ADMISSION_CONTRACT_VERSION: str = "2.0"


def _update_index_hash(idx: pd.Index, h: Any) -> None:
    """Stream canonical index representation into a SHA-256 hasher."""
    h.update(f"idx_len:{len(idx)}:".encode())
    if isinstance(idx, pd.DatetimeIndex):
        h.update(b"dt64ns:")
        h.update(np.ascontiguousarray(idx.asi8, dtype=np.int64).tobytes())
    else:
        h.update(b"gen:")
        for item in idx:
            s = str(item).encode()
            h.update(f"{len(s)}:".encode())
            h.update(s)


def _update_1d_values_hash(arr_obj: pd.Series | pd.Index | np.ndarray, h: Any) -> None:
    """Stream canonical 1D values into a SHA-256 hasher with O(T) temporary memory."""
    dtype = arr_obj.dtype
    if pd.api.types.is_bool_dtype(dtype):
        if isinstance(arr_obj, pd.Series) and isinstance(dtype, pd.BooleanDtype):
            na_mask = arr_obj.isna().to_numpy(dtype=np.bool_, copy=False)
            vals = arr_obj.fillna(False).to_numpy(dtype=np.bool_, copy=False)
            h.update(b"nbool:")
            h.update(np.ascontiguousarray(na_mask, dtype=np.bool_).tobytes())
            h.update(np.ascontiguousarray(vals, dtype=np.bool_).tobytes())
        else:
            vals = np.asarray(arr_obj, dtype=np.bool_)
            h.update(b"bool:")
            h.update(np.ascontiguousarray(vals, dtype=np.bool_).tobytes())
        return

    if pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_complex_dtype(dtype):
        vals_f = np.asarray(arr_obj, dtype=np.float64)
        # Canonicalize -0.0 -> +0.0 and all NaN payloads -> single canonical NaN
        norm = np.where(np.isnan(vals_f), np.nan, np.where(vals_f == 0.0, 0.0, vals_f))
        h.update(b"f64:")
        h.update(np.ascontiguousarray(norm, dtype="<f8").tobytes())
        return

    h.update(b"obj:")
    for item in arr_obj:
        if pd.isna(item):
            h.update(b"\x00")
        else:
            s = str(item).encode()
            h.update(b"\x01")
            h.update(f"{len(s)}:".encode())
            h.update(s)


def hash_frame_canonical(df: pd.DataFrame) -> str:
    """Compute a canonical SHA-256 digest of a DataFrame (index, columns, and values).

    Processes one column at a time (O(T) temporary memory) and sorts columns by
    canonical string name so column permutation does not cause false cache misses
    while any value, NaN position, date, or column change alters the digest.
    """
    h = hashlib.sha256()
    h.update(b"df_v2:")
    _update_index_hash(df.index, h)
    # Sort columns deterministically by string label
    col_pairs = sorted(enumerate(df.columns), key=lambda kv: str(kv[1]))
    h.update(f"ncols:{len(col_pairs)}:".encode())
    for col_pos, col_label in col_pairs:
        cs = str(col_label).encode()
        h.update(f"col:{len(cs)}:".encode())
        h.update(cs)
        _update_1d_values_hash(df.iloc[:, col_pos], h)
    return h.hexdigest()


def hash_series_canonical(s: pd.Series) -> str:
    """Compute a canonical SHA-256 digest of a Series (index and values)."""
    h = hashlib.sha256()
    h.update(b"series_v2:")
    _update_index_hash(s.index, h)
    _update_1d_values_hash(s, h)
    return h.hexdigest()


def canonicalize_for_hash(val: Any) -> Any:
    """Recursively convert arbitrary evaluation parameters into canonical JSON-safe structures."""
    if val is None or isinstance(val, bool):
        return val
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if math.isnan(fv):
            return {"__float__": "NaN"}
        if math.isinf(fv):
            return {"__float__": "Inf" if fv > 0.0 else "-Inf"}
        return 0.0 if fv == 0.0 else fv
    if isinstance(val, str):
        return val
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, pd.Timestamp):
        if pd.isna(val):
            return {"__ts__": "NaT"}
        return {"__ts__": int(val.value), "tz": str(val.tz) if val.tz is not None else None}
    if isinstance(val, pd.DataFrame):
        return {"__df_sha256__": hash_frame_canonical(val)}
    if isinstance(val, pd.Series):
        return {"__series_sha256__": hash_series_canonical(val)}
    if isinstance(val, np.ndarray):
        h = hashlib.sha256()
        h.update(f"ndarray:{val.shape}:{val.dtype}:".encode())
        if np.issubdtype(val.dtype, np.floating):
            arr_f = np.asarray(val, dtype=np.float64)
            norm = np.where(np.isnan(arr_f), np.nan, np.where(arr_f == 0.0, 0.0, arr_f))
            h.update(np.ascontiguousarray(norm, dtype="<f8").tobytes())
        else:
            h.update(np.ascontiguousarray(val).tobytes())
        return {"__ndarray_sha256__": h.hexdigest()}
    if isinstance(val, Mapping):
        return {str(k): canonicalize_for_hash(v) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))}
    if isinstance(val, (tuple, list)):
        return [canonicalize_for_hash(x) for x in val]
    if is_dataclass(val) and not isinstance(val, type):
        return {
            "__dataclass__": type(val).__qualname__,
            "fields": {f.name: canonicalize_for_hash(getattr(val, f.name)) for f in fields(val)},
        }
    return {"__repr__": f"{type(val).__qualname__}:{val!r}"}


def _sha256_canonical_json(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def compute_eval_context_sha256(
    *,
    profile: str,
    strict_mode: bool,
    primary_horizon: int,
    entry_shift: int,
    min_cross_section: int,
    max_library_corr: float,
    fdr_method: str,
    fdr_alpha: float | None,
    total_trials: int | None,
    isolate_candidate_errors: bool,
    close: pd.DataFrame,
    eligible: pd.DataFrame,
    existing_library: Mapping[str, pd.DataFrame] | None,
    resolved_audit_kwargs: Mapping[str, Any],
) -> str:
    """Compute canonical SHA-256 digest of all shared evaluation inputs and parameters."""
    payload: dict[str, Any] = {
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "admission_contract_version": ADMISSION_CONTRACT_VERSION,
        "method_version": METHOD_VERSION,
        "profile": str(profile),
        "strict_mode": bool(strict_mode),
        "primary_horizon": int(primary_horizon),
        "entry_shift": int(entry_shift),
        "min_cross_section": int(min_cross_section),
        "max_library_corr": canonicalize_for_hash(max_library_corr),
        "fdr_method": str(fdr_method),
        "fdr_alpha": canonicalize_for_hash(fdr_alpha),
        "total_trials": canonicalize_for_hash(total_trials),
        "isolate_candidate_errors": bool(isolate_candidate_errors),
        "close_sha256": hash_frame_canonical(close),
        "eligible_sha256": hash_frame_canonical(eligible),
        "existing_library_sha256": (
            {
                str(k): hash_frame_canonical(v)
                for k, v in sorted(existing_library.items(), key=lambda kv: str(kv[0]))
            }
            if existing_library
            else {}
        ),
        "audit_kwargs": canonicalize_for_hash(resolved_audit_kwargs),
    }
    return _sha256_canonical_json(payload)


def compute_factor_checkpoint_fingerprint(
    *,
    eval_context_sha256: str,
    factor_name: str,
    requested_direction: int | None,
    factor_data_mode: str,
    factor_data_digest: str,
    truncated_data_mode: str | None = None,
    truncated_data_digest: str | None = None,
) -> str:
    """Compute canonical per-factor checkpoint identity fingerprint."""
    payload: dict[str, Any] = {
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "eval_context_sha256": eval_context_sha256,
        "factor_name": factor_name,
        "requested_direction": requested_direction,
        "factor_data_mode": factor_data_mode,
        "factor_data_digest": factor_data_digest,
        "truncated_data_mode": truncated_data_mode,
        "truncated_data_digest": truncated_data_digest,
    }
    return _sha256_canonical_json(payload)


def hash_version_token(token: str) -> str:
    """Hash a caller-supplied immutable factor version token."""
    return hashlib.sha256(f"version_v2:{token}".encode()).hexdigest()


def is_valid_sha256_hex(val: Any) -> bool:
    """Return True if val is a 64-character lowercase hexadecimal SHA-256 string."""
    return (
        isinstance(val, str)
        and len(val) == 64
        and all(c in "0123456789abcdef" for c in val)
    )
