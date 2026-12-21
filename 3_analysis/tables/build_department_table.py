"""Supplementary table of the department (specialty) categories.

Each AI instance in the curated list has one or more canonical departments
(``canonical_department``, comma- or pipe-separated). This tabulates every
department category with the number of instances, deployed instances and
organisations with a deployed instance, grouped as:

- Clinical specialty
- Virtual wards (remote monitoring platforms, not a specialty)
- Organisation-wide (the whole organisation, or clinical use across
  several specialties, e.g. ambient scribes)
- Corporate (non-clinical functions)
- Unknown

An instance with several departments counts once in each, so the columns sum
to more than the totals.

The non-specialty groups match ``NOT_A_SERVICE`` in build_adoption_index.py,
which keeps them out of service coverage.

Writes 3_analysis/tables/output/department_categories.csv.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import sys  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
from department_utils import _DEP_SPLIT

ROOT = paths.ROOT
SRC = paths.CENSUS
OUT = paths.PAPER_TABLES_OUT / "department_categories"

GROUPS = {
    "Virtual wards": {"Virtual wards"},
    "Organisation-wide": {"Organisation-wide"},
    "Corporate": {"Administrative", "Human Resources", "Education",
                  "Research and development", "Clinical Administration", "Clinical coding"},
    "Unknown": {"Unknown", "Other", "Clinical"},
}
GROUP_ORDER = ["Clinical specialty", "Virtual wards", "Organisation-wide", "Corporate", "Unknown"]
# Former "service setting" categories, recoded on 19 Nov 2026 to a specialty,
# Administrative or Organisation-wide. Fail rather than count them as specialties.
RETIRED = {"Outpatient services", "Inpatient service", "Acute services", "Elective care"}


def group_of(dep: str) -> str:
    return next((g for g, s in GROUPS.items() if dep in s), "Clinical specialty")


def main() -> None:
    d = pd.read_excel(SRC)
    d = d[d["exclude"].fillna("").astype(str).str.strip().isin(["", "0", "False", "false"])].copy()
    d["dep"] = d["canonical_department"].fillna("Unknown").astype(str).map(
        lambda s: sorted({t.strip() for t in _DEP_SPLIT.split(s) if t.strip()}) or ["Unknown"])
    long = d.explode("dep")
    retired = sorted(set(long["dep"]) & RETIRED)
    if retired:
        raise ValueError(f"retired department categories still in use: {retired}")
    dep = long["canonical_status"].eq("deployed")
    t = pd.DataFrame({
        "instances": long.groupby("dep").size(),
        "deployed_instances": long[dep].groupby("dep").size(),
        "organisations_deployed": long[dep].groupby("dep")["org_name"].nunique(),
    }).fillna(0).astype(int).reset_index().rename(columns={"dep": "department"})
    t["group"] = t["department"].map(group_of)
    t["_g"] = t["group"].map(GROUP_ORDER.index)
    t = t.sort_values(["_g", "instances", "department"], ascending=[True, False, True]).drop(columns="_g")
    t = t[["group", "department", "instances", "deployed_instances", "organisations_deployed"]]
    t.to_csv(OUT.with_suffix(".csv"), index=False)

    n_all, n_dep = len(d), int(d["canonical_status"].eq("deployed").sum())
    counts = t["group"].value_counts()
    print(t.to_string(index=False))
    print(counts.to_string())
    print(f"{len(t)} categories; {n_all} instances, {n_dep} deployed")


if __name__ == "__main__":
    main()
