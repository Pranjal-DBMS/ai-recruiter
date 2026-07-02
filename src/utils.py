"""
Small shared utilities.

Why this file exists
---------------------
Candidate rows start life as plain Python dicts/lists (parsed straight
from JSON in data_loader.py). But after `precompute.py` saves the
enriched DataFrame to disk and `rank.py` reads it back (parquet, or the
pickle fallback), pandas/pyarrow round-trips list-valued columns
(`career_history`, `skills`, `education`, ...) into numpy object arrays
instead of plain Python lists. `numpy_array or []` then raises
`ValueError: truth value of an array... is ambiguous` wherever code
written against the "fresh from JSON" shape does a truthiness check —
exactly the kind of bug that only shows up after the precompute/rank
split, not during initial development against raw JSON. These two
helpers normalize either shape back to plain Python containers so
downstream code doesn't need to care which stage produced the row.
"""

from __future__ import annotations

import math
from typing import Any


def safe_list(value: Any) -> list:
    """Normalize a possibly-numpy-array, possibly-None field to a plain list."""
    if value is None:
        return []
    if isinstance(value, float) and math.isnan(value):
        return []
    if isinstance(value, list):
        return value
    try:
        return list(value)
    except TypeError:
        return []


def safe_dict(value: Any) -> dict:
    """Normalize a possibly-None/NaN field to a plain dict."""
    if value is None:
        return {}
    if isinstance(value, float) and math.isnan(value):
        return {}
    if isinstance(value, dict):
        return value
    try:
        return dict(value)
    except (TypeError, ValueError):
        return {}
