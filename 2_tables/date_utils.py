"""One parser for `clean_deployment_date`, shared by every script and figure.

Values in census are "YYYY-MM", "YYYY-MM-DD" or, where the source
gave only a year, "YYYY" (an Excel cell may hold that as the number 2020).
A year-only date is placed at 1 July, the midpoint of the year, so an unknown
month is not systematically early (January) or late (December). How
year-only dates are recorded in the census is in guides/census_changes.md.
"""
from __future__ import annotations

import re

import pandas as pd

YEAR_ONLY_MONTH = 7


def parse_clean_date(val) -> pd.Timestamp:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return pd.NaT
    if isinstance(val, pd.Timestamp):
        return val
    if isinstance(val, (int, float)):
        if float(val).is_integer() and 1990 <= val <= 2100:
            return pd.Timestamp(year=int(val), month=YEAR_ONLY_MONTH, day=1)
        return pd.NaT
    text = str(val).strip()
    if re.fullmatch(r"(19|20)\d\d(\.0)?", text):
        return pd.Timestamp(year=int(float(text)), month=YEAR_ONLY_MONTH, day=1)
    m = re.fullmatch(r"((?:19|20)\d\d)-(\d{2})(?:-(\d{2}))?(?: 00:00:00)?", text)
    if m:
        try:
            return pd.Timestamp(year=int(m[1]), month=int(m[2]), day=int(m[3] or 1))
        except ValueError:
            return pd.NaT
    return pd.NaT
