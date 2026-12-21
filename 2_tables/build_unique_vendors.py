"""Build the unique vendors table from the census.

Reads ``2_tables/inputs/census.xlsx`` and produces:

* ``2_tables/output/unique_vendors.csv`` — one row per unique
  ``canonical_vendor`` with deployment counts, trust counts, product counts,
  and the list of products and creator_types it covers.

Also runs a consistency check: every ``canonical_ai_name`` must map to a single
``(canonical_vendor, creator_type)`` pair across the dataset. Any conflicts are
printed to stdout and saved to ``2_tables/output/unique_entity_conflicts.csv``.

Run with:

    python 2_tables/build_unique_vendors.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import sys  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
from date_utils import parse_clean_date

ROOT = paths.ROOT
DEFAULT_INPUT = paths.CENSUS
DEFAULT_OUTDIR = paths.TABLES_OUT
# Hand-curated vendor headquarters country, joined on every build so that
# regenerating the vendor table never discards it.
VENDOR_COUNTRIES = paths.VENDOR_COUNTRIES

NA_TOKENS = {"", "N/A", "NA", "nan", "NaN", "None"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    return p.parse_args()


def _clean(series: pd.Series) -> pd.Series:
    """Coerce a column to strings, strip whitespace, normalise N/A tokens."""
    s = series.fillna("N/A").astype(str).str.strip()
    return s.where(~s.isin(NA_TOKENS), "N/A")



def build_vendor_table(df: pd.DataFrame) -> pd.DataFrame:
    # "unknown" is a placeholder for a withheld vendor, not a vendor.
    sub = df[(df["v"] != "N/A") & (df["v"].str.lower() != "unknown")]
    res = (
        sub.groupby("v", sort=False)
        .agg(
            n_total=("v", "size"),
            n_deployments=("_is_deployed", "sum"),
            n_pilots=("_is_pilot", "sum"),
            first_deployment_date=("_deployed_dt", "min"),
            first_pilot_date=("_pilot_dt", "min"),
            unique_trusts=("org_name", "nunique"),
            unique_products=("n", "nunique"),
            products=("n", lambda s: " | ".join(sorted(set(s)))),
            creator_types=("ct", lambda s: " | ".join(sorted(set(s)))),
        )
        .sort_values("n_total", ascending=False)
        .reset_index()
        .rename(columns={"v": "canonical_vendor"})
    )
    res["first_deployment_date"] = res["first_deployment_date"].dt.strftime("%Y-%m-%d").fillna("")
    res["first_pilot_date"] = res["first_pilot_date"].dt.strftime("%Y-%m-%d").fillna("")
    return res


def find_conflicts(df: pd.DataFrame) -> pd.DataFrame:
    """Return rows where a canonical_ai_name maps to >1 vendor or creator_type."""
    sub = df[df["n"] != "N/A"]
    grouped = sub.groupby("n").agg(
        n_vendors=("v", "nunique"),
        vendors=("v", lambda s: " | ".join(sorted(set(s)))),
        n_creators=("ct", "nunique"),
        creators=("ct", lambda s: " | ".join(sorted(set(s)))),
    )
    return grouped[(grouped.n_vendors > 1) | (grouped.n_creators > 1)].reset_index()


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    print(f"Reading {args.input}")
    df = pd.read_excel(args.input)
    # Any non-blank `exclude` (e.g. "no clear AI component") drops the row.
    if "exclude" in df.columns:
        df = df[df["exclude"].fillna("").astype(str).str.strip().isin(["", "0", "False", "false"])]

    df = df.copy()
    df["n"] = _clean(df["canonical_ai_name"])
    df["v"] = _clean(df["canonical_vendor"])
    df["ct"] = _clean(df["creator_type"])
    df["org_name"] = df["org_name"].astype(str).str.strip()

    df["_is_deployed"] = df["canonical_status"].isin(["deployed", "live", "operational"])
    df["_is_pilot"] = df["canonical_status"].isin(["in-development", "in development", "dev", "pilot", "trial", "planned"])
    
    if "clean_deployment_date" in df.columns:
        df["_dt"] = df["clean_deployment_date"].map(parse_clean_date)
    else:
        df["_dt"] = pd.NaT

    df["_deployed_dt"] = df["_dt"].where(df["_is_deployed"])
    df["_pilot_dt"] = df["_dt"].where(df["_is_pilot"])

    conflicts = find_conflicts(df)
    if conflicts.empty:
        print("Consistency check: PASS (every canonical_ai_name maps to one vendor & creator_type)")
    else:
        print(f"Consistency check: FAIL ({len(conflicts)} conflicting canonical_ai_name(s))")
        print(conflicts.to_string(index=False))
        conflicts.to_csv(args.outdir / "unique_entity_conflicts.csv", index=False)
        print(f"  -> {args.outdir / 'unique_entity_conflicts.csv'}")

    vendor_table = build_vendor_table(df)
    countries = pd.read_csv(VENDOR_COUNTRIES)
    vendor_table = vendor_table.merge(countries, on="canonical_vendor", how="left")
    missing = vendor_table.loc[vendor_table["country"].isna(), "canonical_vendor"].tolist()
    if missing:
        print(f"WARNING: {len(missing)} vendors have no country in {VENDOR_COUNTRIES.name}; "
              f"add them there: {missing}")
        vendor_table["country"] = vendor_table["country"].fillna("Unknown")
    stale = sorted(set(countries["canonical_vendor"]) - set(vendor_table["canonical_vendor"]))
    if stale:
        print(f"Note: {len(stale)} vendors in {VENDOR_COUNTRIES.name} no longer appear: {stale}")

    vendor_csv = args.outdir / "unique_vendors.csv"
    vendor_table.to_csv(vendor_csv, index=False)
    print(f"Wrote {len(vendor_table):>4} rows to {vendor_csv}")


    print()
    print("Summary")
    print("-------")
    print(f"  total deployment rows:   {len(df)}")
    print(f"  unique canonical_vendors:  {len(vendor_table)} (+ {(df['v'] == 'N/A').sum()} N/A rows)")
    print()
    print("  creator_type distribution:")
    for k, v in df["ct"].value_counts().items():
        print(f"    {k:<10} {v}")


if __name__ == "__main__":
    main()
