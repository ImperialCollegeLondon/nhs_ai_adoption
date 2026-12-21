"""Build ai_system_inventory: one row per AI system in the census.

Joins, on canonical_ai_name:

* the census (2_tables/inputs/census.xlsx): vendor, creator type, setting,
  instance and organisation counts, first deployment date, departments;
* NICE ESF group, OECD model type and task, with the confidence and note of each call (2_tables/inputs/nice_oecd_classifications.csv, one row per system);
* regulatory status and register evidence (2_tables/inputs/regulation.csv,
  validated by regulation.load); blank for in-house and withheld systems.

Writes 2_tables/output/ai_system_inventory.csv.

    python 2_tables/build_ai_system_inventory.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import sys  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
from date_utils import parse_clean_date

from department_utils import normalize_department_list

import regulation  # noqa: E402
from regulation import _norm  # noqa: E402  (blank for NA tokens)

ROOT = paths.ROOT

CENSUS_XLSX = paths.CENSUS
NICE_OECD_CSV = paths.NICE_OECD_CLASSIFICATIONS
CLASSIFICATION_COLUMNS = ["nice_esf_group", "oecd_model_type", "oecd_task"]
CLASSIFICATION_VALUES = {
    "nice_esf_group": {"Tier A: system service", "Tier C: inform clinical management",
                       "Tier C: drive clinical management", "Tier C: diagnose", "Tier C: treat",
                       "Outside ESF scope", "Not classifiable"},
    "oecd_model_type": {"Statistical: discriminative", "Statistical: generative",
                        "Symbolic (rule-based)", "Hybrid", "No clear AI component", "Unknown"},
    "oecd_task": {"Recognition", "Event detection", "Forecasting", "Interaction support",
                  "Goal-driven optimisation", "Reasoning with knowledge structures", "Not assigned"},
    "classification_confidence": {"high", "medium", "low"},
}

OUT_CSV = paths.TABLES_OUT / "ai_system_inventory.csv"


REG_COLUMNS = [
    "hari_uuid",
    "hari_register_match",
    "register_status",
    "hari_note",
    "register_class",
    "register_first_registered",
    "named_us",
    "named_eu",
    "named_ca",
    "named_au",
]

OUTPUT_COLUMNS = [
    "canonical_ai_name",
    "canonical_vendor",
    "creator_type",
    *CLASSIFICATION_COLUMNS,
    "setting",
    "n_total",
    "n_deployments",
    "n_pilots",
    "unique_trusts",
    "first_deployment_date",
    "departments",
    "classification_confidence",
    "classification_note",
] + REG_COLUMNS


def synthesis_aggregates() -> pd.DataFrame:
    """Aggregate the deployment table per canonical_ai_name."""
    syn = pd.read_excel(CENSUS_XLSX)
    if "exclude" in syn.columns:
        syn = syn[syn["exclude"].fillna("").astype(str).str.strip().isin(["", "0", "False", "false"])]
    for c in ["canonical_ai_name", "canonical_vendor", "creator_type",
              "canonical_status", "canonical_department", "setting", "clean_deployment_date"]:
        if c not in syn.columns:
            syn[c] = ""
        syn[c] = syn[c].apply(_norm)

    syn["canonical_status"] = syn["canonical_status"].str.lower()
    syn["_is_deployed"] = syn["canonical_status"].isin(["deployed", "live", "operational"])
    syn["_is_pilot"] = syn["canonical_status"].isin(["in-development", "in development", "dev", "pilot", "trial", "planned"])
    deployed = syn["_is_deployed"]

    def first_date(values: pd.Series) -> str:
        dates = []
        for v in values:
            if not v or v.lower() == "dev":
                continue
            parsed = parse_clean_date(v)
            if pd.notna(parsed):
                dates.append(parsed)
        return min(dates).strftime("%Y-%m") if dates else ""

    def setting_summary(values: pd.Series) -> str:
        s = {v.lower() for v in values if v}
        s.discard("")
        if not s:
            return "unknown"
        if len(s) == 1:
            return next(iter(s))
        return "mixed"

    grouped = syn.groupby("canonical_ai_name", as_index=False).agg(
        canonical_vendor=("canonical_vendor", lambda x: " | ".join(sorted({v for v in x if v}))),
        creator_type=("creator_type", lambda x: " | ".join(sorted({v for v in x if v}))),
        n_total=("canonical_ai_name", "size"),
        n_deployments=("_is_deployed", "sum"),
        n_pilots=("_is_pilot", "sum"),
        departments=("canonical_department", lambda s: normalize_department_list(s)),
        setting=("setting", setting_summary),
    )


    deployed_dates = (
        syn[deployed]
        .groupby("canonical_ai_name")["clean_deployment_date"]
        .agg(first_date)
        .rename("first_deployment_date")
        .reset_index()
    )
    org_count = (
        syn.assign(_org=syn.get("org_name", "").apply(_norm) if "org_name" in syn.columns else "")
        .groupby("canonical_ai_name")["_org"]
        .nunique()
        .rename("unique_trusts")
        .reset_index()
    )

    grouped = grouped.merge(org_count, on="canonical_ai_name", how="left")
    grouped = grouped.merge(deployed_dates, on="canonical_ai_name", how="left")
    grouped["first_deployment_date"] = grouped["first_deployment_date"].fillna("")
    grouped["unique_trusts"] = grouped["unique_trusts"].fillna(0).astype(int)

    grouped = grouped[grouped["canonical_ai_name"].apply(_norm) != ""]
    return grouped


def load_classification() -> pd.DataFrame:
    df = pd.read_csv(NICE_OECD_CSV, dtype=str, keep_default_na=False)
    df["canonical_ai_name"] = df["canonical_ai_name"].str.strip()
    if df["canonical_ai_name"].duplicated().any():
        raise SystemExit(f"{NICE_OECD_CSV.name}: duplicate rows: "
                         f"{sorted(df.loc[df['canonical_ai_name'].duplicated(), 'canonical_ai_name'])}")
    for col, allowed in CLASSIFICATION_VALUES.items():
        bad = df.loc[~df[col].isin(allowed), ["canonical_ai_name", col]]
        if len(bad):
            raise SystemExit(f"{NICE_OECD_CSV.name}: '{col}' not in {sorted(allowed)}:\n{bad.to_string()}")
    return df[["canonical_ai_name", *CLASSIFICATION_COLUMNS, "classification_confidence",
               "classification_note"]]


def load_regulation() -> pd.DataFrame:
    df = regulation.load()
    return df[["canonical_ai_name", *REG_COLUMNS]]


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()

    base = synthesis_aggregates()

    regulation = load_regulation()

    classification = load_classification()

    out = base.merge(classification, on="canonical_ai_name", how="left")
    missing = sorted(out.loc[out["nice_esf_group"].isna(), "canonical_ai_name"])
    if missing:
        raise SystemExit(f"systems without a row in {NICE_OECD_CSV.name}: {missing}")
    extra = sorted(set(classification["canonical_ai_name"]) - set(out["canonical_ai_name"]))
    if extra:
        raise SystemExit(f"{NICE_OECD_CSV.name} rows for systems not in the census: {extra}")
    out = out.merge(regulation, on="canonical_ai_name", how="left")

    for col in OUTPUT_COLUMNS:
        if col not in out.columns:
            out[col] = ""

    out = out.fillna("")
    out["n_total"] = pd.to_numeric(out["n_total"], errors="coerce").fillna(0).astype(int)
    out["n_deployments"] = pd.to_numeric(out["n_deployments"], errors="coerce").fillna(0).astype(int)
    out["n_pilots"] = pd.to_numeric(out["n_pilots"], errors="coerce").fillna(0).astype(int)
    out["unique_trusts"] = pd.to_numeric(out["unique_trusts"], errors="coerce").fillna(0).astype(int)

    out = out[OUTPUT_COLUMNS].sort_values("n_total", ascending=False).reset_index(drop=True)

    out.to_csv(OUT_CSV, index=False)
    print(f"Wrote {len(out)} rows to {OUT_CSV}")

    print()
    print("Coverage:")
    for col in [*CLASSIFICATION_COLUMNS, "register_status", "register_class",
                "first_deployment_date"]:
        if col in out.columns:
            filled = (out[col].astype(str).str.strip() != "").sum()
            print(f"  {col:<25} {filled} / {len(out)} populated")


if __name__ == "__main__":
    main()
