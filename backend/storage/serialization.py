"""Robust JSON Serialization and CSV Sanitization for QML Benchmark Studio.

Provides deterministic, type-safe serialization for Python, NumPy, dataclasses,
enums, and datetime objects into JSON envelopes without using pickle.
Also provides CSV formula injection prevention.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from enum import Enum
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union
import uuid

import numpy as np


def _sanitize_for_json(val: Any) -> Any:
    """Preprocess nested structures replacing NaN/Inf floats with None and converting NumPy types."""
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if math.isnan(fval) or math.isinf(fval):
            return None
        return fval
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, np.ndarray):
        return [_sanitize_for_json(x) for x in val.tolist()]
    if isinstance(val, dict):
        return {str(k): _sanitize_for_json(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_for_json(x) for x in val]
    return val


class QMLJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder supporting NumPy scalars/arrays, enums, dates, and UUIDs."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            val = float(obj)
            if math.isnan(val) or math.isinf(val):
                return None
            return val
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (datetime, date)):
            return obj.isoformat()
        if isinstance(obj, uuid.UUID):
            return str(obj)
        if isinstance(obj, Enum):
            return obj.value
        if isinstance(obj, Path):
            return str(obj)
        if is_dataclass(obj) and not isinstance(obj, type):
            return asdict(obj)
        if hasattr(obj, "to_dict") and callable(getattr(obj, "to_dict")):
            return obj.to_dict()

        raise TypeError(
            f"Object of type {type(obj).__name__} is not JSON serializable. "
            "Arbitrary binary objects (including pickle) are strictly disallowed."
        )


def serialize_json(obj: Any, sort_keys: bool = False, indent: Optional[int] = None) -> str:
    """Serialize any supported QML data structure into a JSON string.
    
    Raises:
        TypeError: If an unsupported object type is encountered.
    """
    sanitized = _sanitize_for_json(obj)
    return json.dumps(sanitized, cls=QMLJSONEncoder, sort_keys=sort_keys, indent=indent)


def deserialize_json(json_str: Optional[Union[str, bytes]]) -> Any:
    """Safely parse a JSON string, returning None if input is empty or None."""
    if json_str is None:
        return None
    if isinstance(json_str, bytes):
        json_str = json_str.decode("utf-8")
    stripped = json_str.strip()
    if not stripped:
        return None
    return json.loads(stripped)


def sanitize_csv_cell(value: Any) -> Any:
    """Sanitize a cell value to prevent CSV formula injection in spreadsheet applications.
    
    Spreadsheets (Excel, Calc, Google Sheets) execute cells starting with '=', '+', '-',
    '@', tab, or carriage return as dynamic formulas or macros.
    Prepends a single quote "'" to neutralize execution while preserving visual text.
    """
    if value is None:
        return ""
    if isinstance(value, (int, float, bool)):
        return value

    str_val = str(value)
    if str_val and str_val[0] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{str_val}"
    return str_val
