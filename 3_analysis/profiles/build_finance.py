"""Organisation income for 2024/25, as a measure of resources.

    England   NHS England, TAC data published in NHS trusts' and NHS foundation
              trusts' 2024/25 accounts: total operating income = operating
              income from patient care activities (SCI0100A) + other operating
              income (SCI0110A), current year (A02CY01), in GBP thousands.
              Joined on ODS code.
    Scotland  Public Health Scotland, Scottish Health Service Costs 2024/25
              (R100T): hospital sector operating costs (report line 20), so
              that a board's primary care, community services and social care
              transfers are left out and the figure is comparable with an
              English acute trust's. GBP thousands.
    Wales, NI Not included. Health boards and HSC trusts also run primary,
              community and (in NI) social care, and their accounts do not
              separate hospital spending in a comparable way.

The two measures are not identical (income versus hospital costs; English
trusts with community services include them), so analyses that use them say
which nations they cover. England is the cleanest tier.

Writes 3_analysis/output/organisation_finance.csv.

    python 3_analysis/profiles/build_finance.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
ROOT = paths.ROOT
import data_loading as dl  # noqa: E402

FIN = paths.EXTERNAL / "finance"
OUT_CSV = paths.OUTPUT / "organisation_finance.csv"
TAC_FILES = ["TAC-data-published-in-NHS-trusts-accounts-for-2024-25.xlsx",
             "TAC-data-published-in-NHS-foundation-trusts-accounts-for-2024-25.xlsx"]
INCOME_CODES = {"SCI0100A", "SCI0110A"}
# Croydon, University Hospitals Birmingham, Birmingham Women's and Children's.
TAC_EXCLUDED = {"RJ6", "RRK", "RQ3"}
SCOTLAND_BOARDS = {
    "Ayrshire & Arran": "NHS Ayrshire and Arran", "Borders": "NHS Borders",
    "Dumfries & Galloway": "NHS Dumfries and Galloway", "Fife": "NHS Fife",
    "Forth Valley": "NHS Forth Valley", "Grampian": "NHS Grampian",
    "Greater Glasgow & Clyde": "NHS Greater Glasgow and Clyde", "Highland": "NHS Highland",
    "Lanarkshire": "NHS Lanarkshire", "Lothian": "NHS Lothian", "Orkney": "NHS Orkney",
    "Shetland": "NHS Shetland", "Tayside": "NHS Tayside", "Western Isles": "NHS Western Isles",
}


@dl.disk_cache(*(FIN / f for f in TAC_FILES))
def england() -> pd.DataFrame:
    frames = []
    for f in TAC_FILES:
        x = pd.ExcelFile(FIN / f)
        providers = pd.read_excel(x, "List of providers")
        providers.columns = [c.strip() for c in providers.columns]
        d = pd.read_excel(x, "All data")
        d = d[(d["WorkSheetName"] == "TAC02 SoCI") & (d["MainCode"] == "A02CY01")
              & d["SubCode"].isin(INCOME_CODES)]
        inc = d.groupby("OrganisationName")["Total"].sum().rename("income_2024_25_k").reset_index()
        inc = inc.merge(providers[["Full name of Provider", "NHS code"]],
                        left_on="OrganisationName", right_on="Full name of Provider", how="left")
        frames.append(inc)
    e = pd.concat(frames)
    if e["NHS code"].isna().any():
        raise ValueError(f"TAC providers without a code: {e.loc[e['NHS code'].isna(), 'OrganisationName'].tolist()}")
    return e.rename(columns={"NHS code": "ods_code", "OrganisationName": "finance_name"})[
        ["ods_code", "finance_name", "income_2024_25_k"]]


@dl.disk_cache(FIN / "r100t_24_25.xlsx")
def scotland() -> pd.DataFrame:
    d = pd.read_excel(FIN / "r100t_24_25.xlsx", "Data")
    d = d[d["repline"] == 20].copy()
    # Labels are the report line followed by the board: "2NHS Ayrshire & Arran".
    d["board"] = d["org_loc"].str.replace(r"^\d+(NHS )?", "", regex=True).str.strip()
    d["org_name"] = d["board"].map(SCOTLAND_BOARDS)
    d["income_2024_25_k"] = pd.to_numeric(d["totalcost_24_25"]) / 1000
    return d.dropna(subset=["org_name"])[["org_name", "board", "income_2024_25_k"]]


def build() -> pd.DataFrame:
    org = dl.build_ods_crosswalk()[["org_name", "location", "ods_code"]]
    e = england()
    out = org.merge(e, on="ods_code", how="left")
    out["finance_measure"] = out["income_2024_25_k"].notna().map(
        {True: "England: total operating income (TAC 2024/25)", False: ""})
    s = scotland().set_index("org_name")
    scot = out["org_name"].isin(s.index)
    out.loc[scot, "income_2024_25_k"] = out.loc[scot, "org_name"].map(s["income_2024_25_k"])
    out.loc[scot, "finance_name"] = out.loc[scot, "org_name"].map(s["board"])
    out.loc[scot, "finance_measure"] = "Scotland: hospital sector operating costs (R100T 2024/25)"
    # NHS England left these out of the 2024/25 TAC publication (accounts not
    # finalised at the time); anything else missing is a join failure.
    missing = out[(out["location"] == "England") & out["income_2024_25_k"].isna()]
    unexpected = set(missing["ods_code"]) - TAC_EXCLUDED
    if unexpected:
        raise ValueError(f"English organisations with no TAC income: {sorted(unexpected)}")
    out.loc[out["ods_code"].isin(TAC_EXCLUDED), "finance_measure"] = (
        "England: excluded from TAC 2024/25 publication")
    return out[["org_name", "location", "ods_code", "finance_name", "income_2024_25_k",
                "finance_measure"]]


def main() -> None:
    out = build()
    out.to_csv(OUT_CSV, index=False)
    print(f"wrote {OUT_CSV.relative_to(ROOT)}: income for "
          f"{out['income_2024_25_k'].notna().sum()} of {len(out)} organisations")
    print(out.groupby("location")["income_2024_25_k"].describe()[["count", "min", "50%", "max"]].round(0))


if __name__ == "__main__":
    main()
