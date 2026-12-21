"""Normalize multi-cell ``canonical_department`` strings for reporting.

Splits on comma and ``|``, strips whitespace, deduplicates case-insensitively
(keeping first-seen spelling), joins with ``" | "``.
"""
from __future__ import annotations

import math
import re
from typing import Iterable

_DEP_SPLIT = re.compile(r"\s*\|\s*|\s*,\s*")
_NA = {"", "N/A", "NA", "nan", "NaN", "None"}


def _norm_cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    s = str(value).strip()
    return "" if s in _NA else s


def normalize_department_list(values: Iterable) -> str:
    """Return a single pipe-joined string of unique department tokens."""
    seen: dict[str, str] = {}
    order: list[str] = []
    for raw in values:
        s = _norm_cell(raw)
        if not s:
            continue
        for part in _DEP_SPLIT.split(s):
            t = part.strip()
            if not t or t in _NA:
                continue
            key = t.lower()
            if key not in seen:
                seen[key] = t
                order.append(t)
    return " | ".join(order)
