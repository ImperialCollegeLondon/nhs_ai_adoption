"""Build 4_external/beds/devolved_nations_beds.csv from each nation's published bed data.

One row per Scottish board, Welsh health board and NI HSC trust: the average
daily number of available beds, all specialties, for the latest period each
nation publishes in full. England's KH03 measure is the same in kind (average
available overnight beds, all sectors), Q3 2025/26.

* Scotland: Public Health Scotland, "NHS Beds information in Scotland"
  (quarterly), Beds by Board of Treatment and Specialty; AverageAvailableStaffedBeds,
  All Specialties, quarter ending 31 December 2025 (2025Q4). Resource last
  modified 26 May 2026.
  phs/beds/beds_by_nhs_board_of_treatment_and_specialty.csv
* Wales: StatsWales HLTH0310, "NHS Beds by measure, specialty, organisation and
  month, March 2014 onwards" (figures revised January 2025; the series ends March
  2024 and moved to DHCW); Average daily available beds, All Specialties, mean of
  April 2023 to March 2024. Wales total 10,447, as in the Welsh Government
  release "NHS beds: April 2023 to March 2024" (28 August 2024).
  wales/beds/HLTH0310.zip
* Northern Ireland: Department of Health, Hospital Statistics: inpatient and day
  case activity 2024/25, pre-encompass tables; Average Available Beds summed over
  hospitals and programmes of care, mean of the four quarters of 2022/23 -- the
  last year all five trusts report before moving to encompass.
  ni/hs-inpatient-pre-encompass-hts-tables-24-25.xlsx

    python 4_external/beds/prepare_devolved_beds.py
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]   # 4_external
OUT = HERE / "beds" / "devolved_nations_beds.csv"

SCOTLAND = {  # NHS board codes -> the stems our organisation names use
    "S08000015": "Ayrshire and Arran", "S08000016": "Borders",
    "S08000017": "Dumfries and Galloway", "S08000029": "Fife",
    "S08000019": "Forth Valley", "S08000020": "Grampian",
    "S08000031": "Greater Glasgow and Clyde", "S08000022": "Highland",
    "S08000032": "Lanarkshire", "S08000024": "Lothian", "S08000025": "Orkney",
    "S08000026": "Shetland", "S08000030": "Tayside", "S08000028": "Western Isles",
}
WALES = {
    "7A6": "Aneurin Bevan", "7A1": "Betsi Cadwaladr", "7A4": "Cardiff and Vale",
    "7A5": "Cwm Taf Morgannwg", "7A2": "Hywel Dda", "7A7": "Powys",
    "7A3": "Swansea Bay",
}
NI = ["Belfast", "Northern", "South Eastern", "Southern", "Western"]


def scotland() -> pd.DataFrame:
    d = pd.read_csv(HERE / "phs/beds/beds_by_nhs_board_of_treatment_and_specialty.csv")
    d = d[(d["Quarter"] == "2025Q4") & (d["Location"] == d["HB"])
          & (d["SpecialtyName"] == "All Specialties") & d["HB"].isin(SCOTLAND)]
    assert len(d) == len(SCOTLAND), len(d)
    return pd.DataFrame({
        "org_name": d["HB"].map(SCOTLAND), "nation": "Scotland",
        "beds": d["AverageAvailableStaffedBeds"].round(1),
        "period": "Oct-Dec 2025",
        "source": "PHS NHS Beds information in Scotland, quarterly (resource modified 2026-05-26)",
    })


def wales() -> pd.DataFrame:
    cols = ["Data_DEC", "Month_Code_DEC", "Measure_ItemName_ENG_STR",
            "Organisation_Code_STR", "Specialty_Code_DEC"]
    with zipfile.ZipFile(HERE / "wales/beds/HLTH0310.zip") as z:
        d = pd.read_csv(z.open("HLTH0310.csv"), encoding="cp1252", usecols=cols)
    d = d[(d["Measure_ItemName_ENG_STR"] == "Average daily available beds")
          & (d["Specialty_Code_DEC"] == 0) & d["Month_Code_DEC"].between(202304, 202403)
          & d["Organisation_Code_STR"].isin(WALES)]
    g = d.groupby("Organisation_Code_STR")["Data_DEC"].agg(["mean", "size"])
    assert (g["size"] == 12).all() and len(g) == len(WALES), g
    return pd.DataFrame({
        "org_name": g.index.map(WALES), "nation": "Wales", "beds": g["mean"].round(1).values,
        "period": "Apr 2023-Mar 2024",
        "source": "StatsWales HLTH0310 (figures revised January 2025)",
    })


def northern_ireland() -> pd.DataFrame:
    d = pd.read_excel(HERE / "ni/hs-inpatient-pre-encompass-hts-tables-24-25.xlsx", sheet_name=1)
    d = d[d["Financial Year"] == "2022-2023"]
    q = d.groupby(["HSC Trust", "Quarter Ending*"])["Average Available Beds"].sum()
    g = q.groupby(level=0).agg(["mean", "size"])
    assert set(g.index) == set(NI) and (g["size"] == 4).all(), g
    return pd.DataFrame({
        "org_name": g.index, "nation": "Northern Ireland", "beds": g["mean"].round(1).values,
        "period": "Apr 2022-Mar 2023",
        "source": "DoH NI Hospital Statistics inpatient and day case activity 2024/25, pre-encompass tables",
    })


def main() -> None:
    out = pd.concat([northern_ireland(), scotland(), wales()], ignore_index=True)
    out = out.sort_values(["nation", "org_name"]).reset_index(drop=True)
    out.to_csv(OUT, index=False)
    print(out.to_string())


if __name__ == "__main__":
    main()
