"""The regulation table: 2_tables/inputs/regulation.csv.

One row per commercial product with a named vendor (in-house tools and
withheld names are not regulated products). Register evidence from HARI
(guides/hari_search_guide.md): hari_uuid, hari_register_match, register_status
and hari_note by hand, then register_class, register_first_registered and
named_us/eu/ca/au filled from the saved HARI records by
fetch_hari_registers.py.

Subcommands:

    python 2_tables/regulation.py prepare   # add rows for new qualifying products
    python 2_tables/regulation.py check     # validate (part of the pipeline)

build_ai_system_inventory.py calls load(), which validates and returns the
table; its columns go into ai_system_inventory.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402

REGULATION_CSV = paths.REGULATION
NA_TOKENS = {"", "N/A", "NA", "nan", "NaN", "None"}

COLUMNS = [
    "canonical_ai_name",
    "canonical_vendor",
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

ENUMS = {
    "register_status": {"registered", "vendor_only", "abroad_only", "not_found"},
    "register_class": {"I", "IIa", "IIb", "III", "other", "not_applicable"},
}


def _norm(value) -> str:
    if pd.isna(value):
        return ""
    s = str(value).strip()
    return "" if s in NA_TOKENS else s


def qualifying_products() -> pd.DataFrame:
    """Commercial, named-vendor products in the census."""
    syn = pd.read_excel(paths.CENSUS)
    df = syn[["canonical_ai_name", "canonical_vendor", "creator_type"]].copy()
    for c in df.columns:
        df[c] = df[c].fillna("").astype(str).str.strip()
    df = df[df["canonical_ai_name"] != ""].drop_duplicates("canonical_ai_name")
    keep = (~df["canonical_ai_name"].str.contains("_withheld_")
            & (df["creator_type"] == "commercial")
            & ~df["canonical_vendor"].isin(NA_TOKENS))
    return df.loc[keep, ["canonical_ai_name", "canonical_vendor"]].reset_index(drop=True)


def cmd_prepare() -> None:
    """Add a blank row for each qualifying product not yet in the table."""
    existing = pd.read_csv(REGULATION_CSV, dtype=str).fillna("") if REGULATION_CSV.exists() \
        else pd.DataFrame(columns=COLUMNS)
    new = qualifying_products()
    new = new[~new["canonical_ai_name"].isin(existing["canonical_ai_name"])]
    out = pd.concat([existing, new], ignore_index=True)[COLUMNS].fillna("")
    out.sort_values("canonical_ai_name").to_csv(REGULATION_CSV, index=False)
    print(f"{len(new)} new rows to search on HARI; {len(out)} in {REGULATION_CSV.name}")


def validate(df: pd.DataFrame) -> list[str]:
    errors = []
    qualifying = set(qualifying_products()["canonical_ai_name"])
    missing = sorted(qualifying - set(df["canonical_ai_name"]))
    extra = sorted(set(df["canonical_ai_name"]) - qualifying)
    if missing:
        errors.append(f"no row for {len(missing)} qualifying product(s): {missing[:5]}")
    if extra:
        errors.append(f"rows for {len(extra)} product(s) not in the census as commercial: {extra[:5]}")
    if df["canonical_ai_name"].duplicated().any():
        errors.append(f"duplicate rows: {sorted(df.loc[df['canonical_ai_name'].duplicated(), 'canonical_ai_name'])}")
    for _, row in df.iterrows():
        name = row["canonical_ai_name"]
        for col, allowed in ENUMS.items():
            v = _norm(row[col])
            if v == "":
                errors.append(f"{name!r}: '{col}' is blank")
            elif v not in allowed:
                errors.append(f"{name!r}: '{col}' = {v!r} not in {sorted(allowed)}")
    return errors


def load() -> pd.DataFrame:
    df = pd.read_csv(REGULATION_CSV, dtype=str, keep_default_na=False)[COLUMNS]
    df["canonical_ai_name"] = df["canonical_ai_name"].str.strip()
    errors = validate(df)
    if errors:
        raise SystemExit(f"{REGULATION_CSV.name}: {len(errors)} problem(s):\n  - "
                         + "\n  - ".join(errors[:50]))
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=["prepare", "check"])
    args = parser.parse_args()
    if args.cmd == "prepare":
        cmd_prepare()
    else:
        print(f"{REGULATION_CSV.name}: {len(load())} rows, valid")


if __name__ == "__main__":
    main()
