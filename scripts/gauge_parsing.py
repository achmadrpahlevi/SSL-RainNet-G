"""Gauge workbook cell parsing helpers."""

from __future__ import annotations

import math
from numbers import Real

import numpy as np


_MISSING_TEXT = {"", "nan", "na", "n/a", "none", "null", "-"}


def parse_rainfall_cell(value) -> float:
    """Parse one gauge rainfall cell, preserving true zeros.

    The Auckland workbook contains a mix of numeric cells and numeric strings.
    Blank/missing-like values become NaN; valid numeric strings remain values.
    """
    if value is None:
        return float("nan")

    if isinstance(value, str):
        text = value.strip()
        if text.lower() in _MISSING_TEXT:
            return float("nan")
        try:
            parsed = float(text)
        except ValueError:
            return float("nan")
    elif isinstance(value, (Real, np.integer, np.floating)):
        parsed = float(value)
    else:
        return float("nan")

    return parsed if math.isfinite(parsed) else float("nan")
