"""Download the 2024/25 outpatient sources and reduce each to a small extract.

Outpatient activity is used alongside admitted-patient activity in
build_service_profile.py: a specialty group counts as provided if the
organisation admits patients in it OR runs outpatient clinics in it.

No single outpatient measure is published by provider and specialty in all
four nations, so each nation uses the closest available one:

    England   NHS England, Consultant-led Referral to Treatment (RTT) waiting
              times 2024-25, full CSV extracts, April 2024 to March 2025.
              Completed non-admitted pathways (Part_1B) by provider and
              treatment function, summed over the 12 months. HES publishes
              outpatient treatment specialty nationally only, and by provider
              for 10 selected main specialties, so RTT is the only public
              provider-by-specialty outpatient count. It has 18 named
              treatment functions plus grouped "Other" categories (paediatrics
              is X04).
              https://www.england.nhs.uk/statistics/statistical-work-areas/rtt-waiting-times/rtt-data-2024-25/
    Scotland  Public Health Scotland, Outpatient Activity, "Activity by Board
              of Treatment and Specialty": attendances, quarters 2024Q2 to
              2025Q1 (financial year 2024/25).
              https://www.opendata.nhs.scot/dataset/outpatient-activity
    Wales     StatsWales / DHCW, "Outpatient referrals, April 2012 onwards"
              (Outpatient Referral Dataset), dataset 9e8f6f1d: referrals by
              provider health board and specialty, April 2024 to March 2025,
              all residences and all referral sources. Wales publishes no
              outpatient attendances by specialty and board; referrals are
              the closest measure.
              https://stats.gov.wales/en-GB/9e8f6f1d-d4aa-457a-a675-cc0e2caef3a5/start
    N Ireland Department of Health, "Statistics on Outpatient Activity by HSC
              Trust and Specialty 2024/25": new + review attendances seen
              (face-to-face and virtual), pre-encompass and encompass rows.
              https://www.health-ni.gov.uk/publications/hospital-statistics-outpatient-activity-statistics-202425

Writes 4_external/outpatient/outpatient_{england,scotland,wales,ni}_2024-25.csv
with columns org_code_or_name, specialty_code, specialty_name, count.
Raw downloads go to 4_external/outpatient/raw/ (not committed).

    python 4_external/outpatient/prepare_outpatient_extracts.py
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

import sys  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
ROOT = paths.ROOT
OUT = paths.EXTERNAL / "outpatient"
RAW = OUT / "raw"

RTT_BASE = "https://www.england.nhs.uk/statistics/wp-content/uploads/sites/2/"
RTT_MONTHS = ["2025/02/Full-CSV-data-file-Apr24", "2025/02/Full-CSV-data-file-May24",
              "2025/02/Full-CSV-data-file-Jun24", "2025/02/Full-CSV-data-file-Jul24",
              "2025/02/Full-CSV-data-file-Aug24", "2025/02/Full-CSV-data-file-Sep24",
              "2025/07/Full-CSV-data-file-Oct24", "2025/07/Full-CSV-data-file-Nov24",
              "2025/07/Full-CSV-data-file-Dec24", "2025/07/Full-CSV-data-file-Jan25",
              "2025/07/Full-CSV-data-file-Feb25", "2025/07/Full-CSV-data-file-Mar25"]
PHS_URL = ("https://www.opendata.nhs.scot/dataset/40c82960-c148-4cb8-b780-addddff6e07c/resource/"
           "ff1207f8-1f44-4554-94c8-a47625fc3a0d/download/outpatients_by_nhs_board_of_treatment_and_specialty.csv")
WALES_URL = "https://api.stats.gov.wales/v1/9e8f6f1d-d4aa-457a-a675-cc0e2caef3a5/download/csv"
NI_URL = "https://www.health-ni.gov.uk/sites/default/files/2025-08/hs-outpatient-hts-tables-24-25.xlsx"


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "research-data-download"})
        with urllib.request.urlopen(req, timeout=600) as r:
            dest.write_bytes(r.read())
    return dest


def england() -> pd.DataFrame:
    parts = []
    for m in RTT_MONTHS:
        z = fetch(f"{RTT_BASE}{m}-ZIP-4M-revised.zip", RAW / "rtt" / f"{m.split('/')[-1]}.zip")
        d = pd.read_csv(z, dtype=str, usecols=["Provider Org Code", "RTT Part Type",
                                               "Treatment Function Code", "Treatment Function Name",
                                               "Total"])
        d = d[d["RTT Part Type"] == "Part_1B"]
        parts.append(d.assign(count=pd.to_numeric(d["Total"], errors="coerce")))
    d = pd.concat(parts)
    d["specialty_code"] = d["Treatment Function Code"].str.replace("C_", "", regex=False)
    out = (d.groupby(["Provider Org Code", "specialty_code", "Treatment Function Name"])["count"]
           .sum().reset_index())
    return out.set_axis(["org_code_or_name", "specialty_code", "specialty_name", "count"], axis=1)


def scotland() -> pd.DataFrame:
    d = pd.read_csv(fetch(PHS_URL, RAW / "phs_outpatients_board_of_treatment_specialty.csv"), dtype=str)
    d = d[d["Quarter"].isin(["2024Q2", "2024Q3", "2024Q4", "2025Q1"]) & (d["AppointmentType"] == "All")]
    d["count"] = pd.to_numeric(d["Attendances"], errors="coerce")
    out = d.groupby(["HB", "Specialty", "SpecialtyName"])["count"].sum().reset_index()
    return out.set_axis(["org_code_or_name", "specialty_code", "specialty_name", "count"], axis=1)


def wales() -> pd.DataFrame:
    d = pd.read_csv(fetch(WALES_URL, RAW / "statswales_outpatient_referrals.csv"), dtype=str,
                    encoding="utf-8-sig")
    months = ([f"{m} 2024" for m in ["April", "May", "June", "July", "August", "September",
                                      "October", "November", "December"]]
              + [f"{m} 2025" for m in ["January", "February", "March"]])
    d = d[d["Date"].isin(months) & (d["Local health board of residence"] == "All residences")
          & (d["Source of referral"] == "All referrals")]
    d["count"] = pd.to_numeric(d["Data values"], errors="coerce")
    out = d.groupby(["Local health board provider", "Specialty"])["count"].sum().reset_index()
    out.insert(1, "specialty_code", "")
    return out.set_axis(["org_code_or_name", "specialty_code", "specialty_name", "count"], axis=1)


def northern_ireland() -> pd.DataFrame:
    path = fetch(NI_URL, RAW / "hs-outpatient-hts-tables-24-25.xlsx")
    parts = []
    for sheet in ["Outpatient Activity", "Virtual Outpatient Activity"]:
        d = pd.read_excel(path, sheet)
        d = d[d["Financial Year"].astype(str) == "2024/25"]
        parts.append(d.assign(count=pd.to_numeric(d["New Seen"], errors="coerce").fillna(0)
                              + pd.to_numeric(d["Review Seen"], errors="coerce").fillna(0)))
    d = pd.concat(parts)
    out = d.groupby(["HSC Trust", "Specialty"])["count"].sum().reset_index()
    out.insert(1, "specialty_code", "")
    return out.set_axis(["org_code_or_name", "specialty_code", "specialty_name", "count"], axis=1)


def main() -> None:
    for name, fn in [("england", england), ("scotland", scotland), ("wales", wales),
                     ("ni", northern_ireland)]:
        d = fn()
        d.to_csv(OUT / f"outpatient_{name}_2024-25.csv", index=False)
        print(f"{name}: {len(d)} rows, {d['org_code_or_name'].nunique()} organisations, "
              f"{d['specialty_name'].nunique()} specialties, total {d['count'].sum():,.0f}")


if __name__ == "__main__":
    main()
