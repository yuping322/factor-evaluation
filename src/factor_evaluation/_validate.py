"""Strict input validation for parameters, axes, and panel data."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import pandas as pd


def validate_int(value: Any, name: str, *, min_value: int) -> int:
    """Validate an integer parameter (rejecting booleans) with a lower bound."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"Parameter '{name}' must be an integer, got {type(value).__name__}.")
    result = int(value)
    if result < min_value:
        raise ValueError(f"Parameter '{name}' must be >= {min_value}, got {result}.")
    return result


def validate_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    min_exclusive: float | None = None,
    max_inclusive: float | None = None,
    max_exclusive: float | None = None,
) -> float:
    """Validate a finite real parameter (rejecting booleans, NaN, inf, and complex numbers)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"Parameter '{name}' must be a real number, got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Parameter '{name}' must be finite, got {result}.")
    if min_value is not None and result < min_value:
        raise ValueError(f"Parameter '{name}' must be >= {min_value}, got {result}.")
    if min_exclusive is not None and result <= min_exclusive:
        raise ValueError(f"Parameter '{name}' must be > {min_exclusive}, got {result}.")
    if max_inclusive is not None and result > max_inclusive:
        raise ValueError(f"Parameter '{name}' must be <= {max_inclusive}, got {result}.")
    if max_exclusive is not None and result >= max_exclusive:
        raise ValueError(f"Parameter '{name}' must be < {max_exclusive}, got {result}.")
    return result


def validate_unique_axes(frame: Any, name: str) -> None:
    """Validate that a DataFrame has unique index and column labels."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"Parameter '{name}' must be a pandas DataFrame, got {type(frame).__name__}.")
    if not frame.index.is_unique:
        raise ValueError(f"Parameter '{name}' index must not contain duplicate labels.")
    if not frame.columns.is_unique:
        raise ValueError(f"Parameter '{name}' columns must not contain duplicate labels.")


def validate_method(value: Any) -> Literal["rank", "pearson"]:
    """Validate the cross-sectional IC method parameter."""
    if not isinstance(value, str):
        raise TypeError(f"Parameter 'method' must be a string, got {type(value).__name__}.")
    if value not in ("rank", "pearson"):
        raise ValueError(f"Parameter 'method' must be 'rank' or 'pearson', got {value!r}.")
    return value  # type: ignore[return-value]


def validate_direction(value: Any) -> Literal["high", "low"]:
    """Validate the portfolio selection direction parameter."""
    if not isinstance(value, str):
        raise TypeError(f"Parameter 'direction' must be a string, got {type(value).__name__}.")
    if value not in ("high", "low"):
        raise ValueError(f"Parameter 'direction' must be 'high' or 'low', got {value!r}.")
    return value  # type: ignore[return-value]


_NS_MIN = pd.Timestamp.min
_NS_MAX = pd.Timestamp.max


def _check_ns_bounds(index: pd.DatetimeIndex, name: str) -> None:
    """Reject timestamps outside int64 nanosecond range before converting to datetime64[ns]."""
    if len(index) == 0:
        return
    # Compare safely using Python/object timestamps or unit-aware Timestamp bounds.
    # For coarse units (s, ms, us), pandas compares directly without ns wraparound.
    unit = index.unit
    if unit == "ns":
        return
    min_val = index.min()
    max_val = index.max()
    # Convert endpoints to Python datetime for overflow-proof comparison when needed.
    if min_val < _NS_MIN or max_val > _NS_MAX:
        raise ValueError(
            f"Parameter '{name}' contains out-of-bounds timestamps for nanosecond resolution "
            f"(allowed [{_NS_MIN.date().isoformat()}, {_NS_MAX.date().isoformat()}])."
        )


def validate_date_index(index: Any, name: str) -> pd.DatetimeIndex:
    """Validate a non-empty, tz-naive, unique, strictly increasing daily DatetimeIndex."""
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError(
            f"Parameter '{name}' must have a DatetimeIndex, got {type(index).__name__}."
        )
    if len(index) == 0:
        raise ValueError(f"Parameter '{name}' must not have an empty date index.")
    if index.tz is not None:
        raise ValueError(f"Parameter '{name}' must have a timezone-naive date index.")
    if index.isna().any():
        raise ValueError(f"Parameter '{name}' date index must not contain NaT values.")
    if not index.is_unique:
        raise ValueError(f"Parameter '{name}' date index must not contain duplicate dates.")
    if not index.is_monotonic_increasing:
        raise ValueError(f"Parameter '{name}' date index must be strictly increasing.")
    if not (index == index.normalize()).all():
        raise ValueError(
            f"Parameter '{name}' date index must be daily (zero time-of-day components)."
        )
    _check_ns_bounds(index, name)
    return pd.DatetimeIndex(index.to_numpy(dtype="datetime64[ns]", copy=True), name="date")


def _validate_symbol_columns(columns: pd.Index, name: str) -> pd.Index:
    """Validate non-empty, unique, non-blank string symbol columns."""
    if len(columns) == 0:
        raise ValueError(f"Parameter '{name}' must not have empty columns.")
    for col in columns:
        if not isinstance(col, str):
            raise TypeError(
                f"Parameter '{name}' columns must be strings, got {type(col).__name__}."
            )
        if col.strip() == "":
            raise ValueError(f"Parameter '{name}' columns must not contain empty or blank names.")
    if not columns.is_unique:
        raise ValueError(f"Parameter '{name}' columns must not contain duplicate symbols.")
    return columns


def validate_wide_frame_axes(frame: Any, name: str) -> tuple[pd.DatetimeIndex, pd.Index]:
    """Validate that a value is a non-empty wide DataFrame with valid date/symbol axes."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"Parameter '{name}' must be a pandas DataFrame, got {type(frame).__name__}.")
    dates = validate_date_index(frame.index, name)
    symbols = _validate_symbol_columns(frame.columns, name)
    return dates, symbols


def validate_aligned_axes(
    reference: pd.DataFrame,
    other: pd.DataFrame,
    ref_name: str,
    other_name: str,
) -> None:
    """Verify exact index and column alignment (including order) between two DataFrames."""
    ref_idx = (
        validate_date_index(reference.index, ref_name)
        if isinstance(reference.index, pd.DatetimeIndex)
        else reference.index
    )
    oth_idx = (
        validate_date_index(other.index, other_name)
        if isinstance(other.index, pd.DatetimeIndex)
        else other.index
    )
    if not ref_idx.equals(oth_idx):
        raise ValueError(
            f"Parameter '{other_name}' index must match '{ref_name}' index in labels and order."
        )
    if not reference.columns.equals(other.columns):
        raise ValueError(
            f"Parameter '{other_name}' columns must match '{ref_name}' columns in labels and order."
        )


def validate_numeric_frame(
    frame: pd.DataFrame,
    name: str,
    *,
    min_value: float | None = None,
) -> np.ndarray:
    """Validate dtypes, finiteness, and optional lower bound, returning a fresh float64 array."""
    for col, dtype in zip(frame.columns, frame.dtypes, strict=True):
        if (
            pd.api.types.is_bool_dtype(dtype)
            or pd.api.types.is_complex_dtype(dtype)
            or not pd.api.types.is_numeric_dtype(dtype)
        ):
            raise TypeError(
                f"Parameter '{name}' column {col!r} has non-real numeric dtype {dtype}."
            )
    arr = frame.to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
    if np.isinf(arr).any():
        raise ValueError(f"Parameter '{name}' must not contain infinite values.")
    if min_value is not None:
        valid = ~np.isnan(arr)
        if np.any(arr[valid] < min_value):
            raise ValueError(
                f"Parameter '{name}' contains values below minimum allowed bound {min_value}."
            )
    return arr


def validate_eligible_frame(frame: pd.DataFrame, name: str = "eligible") -> np.ndarray:
    """Validate boolean mask with no missing values, returning a fresh bool array."""
    for col, dtype in zip(frame.columns, frame.dtypes, strict=True):
        if not pd.api.types.is_bool_dtype(dtype):
            raise TypeError(
                f"Parameter '{name}' column {col!r} must have boolean dtype, got {dtype}."
            )
    if frame.isna().any().any():
        raise ValueError(f"Parameter '{name}' must not contain missing values.")
    return frame.to_numpy(dtype=bool, copy=True)


def validate_benchmark_series(
    series: Any,
    expected_index: pd.DatetimeIndex,
    name: str = "benchmark_returns",
) -> np.ndarray:
    """Validate benchmark return Series aligned to the calendar with values > -1."""
    if not isinstance(series, pd.Series):
        raise TypeError(f"Parameter '{name}' must be a pandas Series, got {type(series).__name__}.")
    norm_series_idx = validate_date_index(series.index, name)
    norm_expected_idx = validate_date_index(expected_index, "expected_index")
    if not norm_series_idx.equals(norm_expected_idx):
        raise ValueError(
            f"Parameter '{name}' index must match 'factor' index in labels and order."
        )
    dtype = series.dtype
    if (
        pd.api.types.is_bool_dtype(dtype)
        or pd.api.types.is_complex_dtype(dtype)
        or not pd.api.types.is_numeric_dtype(dtype)
    ):
        raise TypeError(f"Parameter '{name}' must have a real numeric dtype, got {dtype}.")
    arr = series.to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
    if np.isinf(arr).any():
        raise ValueError(f"Parameter '{name}' must not contain infinite values.")
    valid = ~np.isnan(arr)
    if np.any(arr[valid] <= -1.0):
        raise ValueError(f"Parameter '{name}' non-missing values must be strictly greater than -1.")
    return arr


def validate_decision_dates(
    decision_dates: Any,
    calendar: pd.DatetimeIndex,
    name: str = "decision_dates",
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Validate decision_dates as a non-empty subset of calendar, returning normalized dates and positions."""
    if not isinstance(decision_dates, pd.DatetimeIndex):
        raise TypeError(
            f"Parameter '{name}' must be a pandas DatetimeIndex, got {type(decision_dates).__name__}."
        )
    normalized = validate_date_index(decision_dates, name)
    norm_cal = validate_date_index(calendar, "calendar")
    positions = norm_cal.get_indexer(normalized)
    if np.any(positions < 0):
        missing = normalized[positions < 0]
        raise ValueError(
            f"Parameter '{name}' must be a subset of the input calendar; "
            f"missing dates include {missing[0].date().isoformat()}."
        )
    return normalized, positions


def validate_real_numeric_dtype(dtype: Any, name: str) -> None:
    """Reject boolean, complex, and non-numeric dtypes consistently across all modules."""
    if (
        pd.api.types.is_bool_dtype(dtype)
        or pd.api.types.is_complex_dtype(dtype)
        or not pd.api.types.is_numeric_dtype(dtype)
    ):
        raise TypeError(f"Parameter '{name}' must have a real numeric dtype, got {dtype}.")


def validate_and_sort_time_series(
    obj: pd.Series | pd.DataFrame,
    name: str,
    *,
    allow_inf: bool = False,
    expected_type: Literal["any", "series", "dataframe"] = "any",
) -> pd.Series | pd.DataFrame:
    """Validate unique index/columns, real numeric dtypes, finite values, tz-naive/non-NaT dates, and sort chronologically."""
    if expected_type == "series":
        if not isinstance(obj, pd.Series):
            raise TypeError(
                f"Parameter '{name}' must be a pandas Series, got {type(obj).__name__}."
            )
    elif expected_type == "dataframe":
        if not isinstance(obj, pd.DataFrame):
            raise TypeError(
                f"Parameter '{name}' must be a pandas DataFrame, got {type(obj).__name__}."
            )
    elif not isinstance(obj, (pd.Series, pd.DataFrame)):
        raise TypeError(
            f"Parameter '{name}' must be a pandas Series or DataFrame, got {type(obj).__name__}."
        )
    idx = obj.index
    if not idx.is_unique:
        raise ValueError(f"Parameter '{name}' index must not contain duplicate labels.")
    if isinstance(obj, pd.DataFrame):
        if not obj.columns.is_unique:
            raise ValueError(f"Parameter '{name}' columns must not contain duplicate labels.")
        for col, dtype in zip(obj.columns, obj.dtypes, strict=True):
            validate_real_numeric_dtype(dtype, f"{name}[{col!r}]")
    else:
        validate_real_numeric_dtype(obj.dtype, name)
    if not allow_inf:
        arr = obj.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
        if arr.size > 0 and np.isinf(arr).any():
            raise ValueError(f"Parameter '{name}' must not contain infinite (+/-inf) values.")
    if isinstance(idx, pd.DatetimeIndex):
        if idx.tz is not None:
            raise ValueError(f"Parameter '{name}' must have a timezone-naive date index.")
        if idx.isna().any():
            raise ValueError(f"Parameter '{name}' date index must not contain NaT values.")
        _check_ns_bounds(idx, name)
    if len(idx) > 1 and not idx.is_monotonic_increasing:
        return obj.sort_index()
    return obj



def validate_and_sort_label_series(
    obj: pd.Series,
    name: str,
) -> pd.Series:
    """Validate unique index, tz-naive/non-NaT dates, and sort chronologically for label/regime Series."""
    if not isinstance(obj, pd.Series):
        raise TypeError(
            f"Parameter '{name}' must be a pandas Series, got {type(obj).__name__}."
        )
    idx = obj.index
    if not idx.is_unique:
        raise ValueError(f"Parameter '{name}' index must not contain duplicate labels.")
    if isinstance(idx, pd.DatetimeIndex):
        if idx.tz is not None:
            raise ValueError(f"Parameter '{name}' must have a timezone-naive date index.")
        if idx.isna().any():
            raise ValueError(f"Parameter '{name}' date index must not contain NaT values.")
        _check_ns_bounds(idx, name)
    if len(idx) > 1 and not idx.is_monotonic_increasing:
        return obj.sort_index()
    return obj


def validate_sign(value: Any, name: str = "direction") -> Literal[1, -1]:
    """Validate a strict integer sign (+1 or -1), rejecting booleans."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"Parameter '{name}' must be 1 or -1, got {value!r}.")
    iv = int(value)
    if iv not in (1, -1):
        raise ValueError(f"Parameter '{name}' must be 1 or -1, got {value!r}.")
    return iv  # type: ignore[return-value]


def validate_and_reindex_eligible(
    eligible: pd.DataFrame,
    index: pd.Index,
    columns: pd.Index,
    name: str = "eligible",
) -> np.ndarray:
    """Validate an eligibility mask has boolean dtype and no NaN, then reindex safely.

    Missing (date, symbol) entries introduced strictly by reindexing onto a superset
    become ``False``; any ``NaN`` / ``pd.NA`` actually present in ``eligible`` raises
    ``ValueError`` instead of silently coercing to ``True`` via ``.astype(bool)``.
    """
    validate_unique_axes(eligible, name)
    for col, dtype in zip(eligible.columns, eligible.dtypes, strict=True):
        if not pd.api.types.is_bool_dtype(dtype):
            raise TypeError(
                f"Parameter '{name}' column {col!r} must have boolean dtype, got {dtype}."
            )
    if eligible.isna().any().any():
        raise ValueError(f"Parameter '{name}' must not contain missing values.")
    reindexed = eligible.reindex(index=index, columns=columns, fill_value=False)
    if reindexed.isna().any().any():
        raise ValueError(f"Parameter '{name}' must not contain missing values.")
    return reindexed.to_numpy(dtype=bool, copy=True)


def validate_non_empty_str(value: Any, name: str) -> str:
    """Validate a non-empty, non-blank string identifier."""
    if not isinstance(value, str):
        raise TypeError(f"Parameter '{name}' must be a string, got {type(value).__name__}.")
    if not value.strip():
        raise ValueError(f"Parameter '{name}' must be a non-empty string.")
    return value


def descending_score_key(score: float, name: str) -> tuple[int, float, str]:
    """Deterministic descending sort key: +inf first, finite desc, -inf next, NaN last."""
    if math.isnan(score):
        return (1, 0.0, name)
    return (0, -float(score), name)


def validate_naive_timestamp(value: Any, name: str) -> pd.Timestamp:
    """Parse and validate a non-NaT, timezone-naive pandas Timestamp."""
    if isinstance(value, (bool, int, float, np.bool_, np.integer, np.floating)):
        raise ValueError(
            f"Parameter '{name}' must be a timestamp or date string, not {type(value).__name__}: {value!r}."
        )
    try:
        ts = pd.Timestamp(value)
    except Exception as exc:
        raise ValueError(f"Parameter '{name}' is not a valid timestamp: {value!r}.") from exc
    if pd.isna(ts):
        raise ValueError(f"Parameter '{name}' must not be NaT.")
    if ts.tzinfo is not None:
        raise ValueError(f"Parameter '{name}' must be timezone-naive.")
    return ts


def parse_datetime_index(index: pd.Index, name: str) -> pd.DatetimeIndex:
    """Parse and validate a non-NaT, timezone-naive DatetimeIndex from an index."""
    if isinstance(index, pd.DatetimeIndex):
        dt_idx = index
    else:
        if pd.api.types.is_numeric_dtype(index.dtype) or pd.api.types.is_bool_dtype(index.dtype):
            raise ValueError(
                f"Index of '{name}' must be datetime or date-like strings, not numeric/boolean ({index.dtype})."
            )
        try:
            dt_idx = pd.DatetimeIndex(pd.to_datetime(index, errors="raise"))
        except Exception as exc:
            raise ValueError(f"Index of '{name}' cannot be parsed as datetimes: {exc}") from exc
    if dt_idx.isna().any():
        raise ValueError(f"Index of '{name}' must not contain NaT values.")
    if dt_idx.tz is not None:
        raise ValueError(f"Index of '{name}' must be timezone-naive.")
    return dt_idx
