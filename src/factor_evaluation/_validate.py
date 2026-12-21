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
    if not reference.index.equals(other.index):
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
    validate_date_index(series.index, name)
    if not series.index.equals(expected_index):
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
    positions = calendar.get_indexer(normalized)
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
) -> pd.Series | pd.DataFrame:
    """Validate unique index/columns, real numeric dtypes, tz-naive/non-NaT dates, and sort chronologically."""
    if not isinstance(obj, (pd.Series, pd.DataFrame)):
        raise TypeError(
            f"Parameter '{name}' must be a pandas Series or DataFrame, got {type(obj).__name__}."
        )
    idx = obj.index
    if not idx.is_unique:
        raise ValueError(f"Parameter '{name}' index must not contain duplicate labels.")
    if isinstance(obj, pd.DataFrame):
        if not obj.columns.is_unique:
            raise ValueError(f"Parameter '{name}' columns must not contain duplicate labels.")
        if len(obj) > 0:
            for col, dtype in zip(obj.columns, obj.dtypes, strict=True):
                validate_real_numeric_dtype(dtype, f"{name}[{col!r}]")
    elif len(obj) > 0 or pd.api.types.is_bool_dtype(obj.dtype):
        validate_real_numeric_dtype(obj.dtype, name)
    if isinstance(idx, pd.DatetimeIndex):
        if idx.tz is not None:
            raise ValueError(f"Parameter '{name}' must have a timezone-naive date index.")
        if idx.isna().any():
            raise ValueError(f"Parameter '{name}' date index must not contain NaT values.")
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
