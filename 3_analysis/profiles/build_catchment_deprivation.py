"""Catchment-level deprivation for each organisation, on the mySociety composite UK
IMD scale (England-anchored), as an alternative to the deprivation of the local
authority containing the organisation's registered address.

    England   OHID, "NHS acute (hospital) trust catchment populations", April 2026
              release, catchment year 2024 (HES 2022/23 to 2024/25), all
              admissions. Each trust's catchment is apportioned over MSOAs
              (2021) by proportional flow; the trust score is the mean of MSOA
              scores weighted by the trust's catchment population in each MSOA.
              MSOA scores are population-weighted means of the composite score of
              their LSOAs. For English LSOAs the composite score equals the IMD
              2019 score, which is published for 2011 LSOAs, so 2011 scores are
              carried to 2021 LSOAs with the ONS LSOA11->LSOA21 lookup (a split
              2011 LSOA passes its score to each part, with its mid-2015
              population divided equally; merged 2011 LSOAs are averaged by
              population) and then to MSOA21 with the ONS OA21 lookup.
    Scotland  Health board area: mean composite score of its 2011 data zones,
              weighted by 2019 data zone population (PHS).
    Wales     Health board area: mean composite score of its 2011 LSOAs in the
              board's local authorities, unweighted (LSOAs have similar
              populations; no population is published with the composite file).
    N Ireland HSC trust area: mean composite score of its Super Output Areas,
              unweighted. SOA codes carry the pre-2015 district (95AA..95ZZ),
              and the five trusts are exact unions of those 26 districts.
    Velindre  National specialist trust; keeps the registered-address value.

Writes 3_analysis/output/catchment_deprivation.csv. England also gets OHID's own
catchment IMD 2025 score (ohid_imd2025) as a check.

    python 3_analysis/profiles/build_catchment_deprivation.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
ROOT = paths.ROOT
CATCH = paths.EXTERNAL / "catchment"
GEO = CATCH / "geo"
OUT = paths.OUTPUT
import data_loading as dl  # noqa: E402

WALES_LHB = {
    "Aneurin Bevan Health Board": ["W06000018", "W06000019", "W06000020", "W06000021", "W06000022"],
    "Betsi Cadwaladr University Health Board": ["W06000001", "W06000002", "W06000003",
                                                "W06000004", "W06000005", "W06000006"],
    "Cardiff & Vale University Health Board": ["W06000014", "W06000015"],
    "Cwm Taf Morgannwg University Health Board": ["W06000013", "W06000016", "W06000024"],
    "Hywel Dda Health Board": ["W06000008", "W06000009", "W06000010"],
    "Powys Teaching Health Board": ["W06000023"],
    "Swansea Bay University Health Board": ["W06000011", "W06000012"],
}
# Pre-2015 NI districts (SOA code letters) -> HSC trust
NI_TRUST = {
    "Belfast Health and Social Care Trust": ["GG", "II"],                    # Belfast, Castlereagh
    "Northern Health and Social Care Trust": ["AA", "DD", "EE", "HH", "JJ", "KK",
                                              "QQ", "TT", "UU", "WW"],
    "South Eastern Health and Social Care Trust": ["BB", "NN", "SS", "XX"],  # Ards, Down, Lisburn, N Down
    "Southern Health and Social Care Trust": ["CC", "FF", "LL", "OO", "VV"],
    "Western Health and Social Care Trust": ["MM", "PP", "RR", "YY", "ZZ"],
}


def ohid(sheet: str) -> pd.DataFrame:
    d = pd.read_csv(CATCH / "ohid" / f"{sheet}.csv", skiprows=2)
    d.columns = [c.replace("\n", " ") for c in d.columns]
    return d


def wmean(g: pd.DataFrame, x: str, w: str) -> float:
    return float(np.average(g[x], weights=g[w]))


def england(small: pd.DataFrame) -> pd.DataFrame:
    imd = pd.read_csv(GEO / "imd2019_file7.csv", usecols=[0, 55])
    imd.columns = ["LSOA11CD", "pop"]
    s = small[small["nation"] == "E"][["lsoa", "UK_IMD_E_score"]].rename(
        columns={"lsoa": "LSOA11CD", "UK_IMD_E_score": "score"}).merge(imd, on="LSOA11CD")
    lk = pd.read_csv(GEO / "lsoa11_lsoa21_lad22.csv")
    lk = lk[lk["LSOA11CD"].str.startswith("E")].merge(s, on="LSOA11CD")
    lk["pop"] = lk["pop"] / lk.groupby("LSOA11CD")["LSOA21CD"].transform("size")
    l21 = lk.groupby("LSOA21CD").apply(lambda g: pd.Series(
        {"score": wmean(g, "score", "pop"), "pop": g["pop"].sum()}), include_groups=False).reset_index()
    m = pd.read_csv(GEO / "lsoa21_msoa21.csv").merge(l21, on="LSOA21CD")
    msoa = m.groupby("MSOA21CD").apply(lambda g: pd.Series({"score": wmean(g, "score", "pop")}),
                                       include_groups=False).reset_index()
    a = ohid("All_admissions")
    a = a[(a["Catchment year"] == 2024) & (a["Admission type"] == "All Admissions")]
    a = a.merge(msoa, on="MSOA21CD", how="left")
    cov = a.groupby("Trust code").apply(
        lambda g: g.loc[g["score"].notna(), "MSOA21 total catchment"].sum() / g["MSOA21 total catchment"].sum(),
        include_groups=False)
    a = a.dropna(subset=["score"])
    out = a.groupby("Trust code").apply(lambda g: pd.Series({
        "catchment_deprivation": wmean(g, "score", "MSOA21 total catchment"),
        "catchment_population": g["MSOA21 total catchment"].sum(),
        "n_areas": len(g)}), include_groups=False).reset_index()
    out["coverage"] = out["Trust code"].map(cov)
    dep = ohid("Deprivation")
    dep = dep[(dep["Catchment year"] == 2024) & (dep["Admission type"] == "All Admissions")]
    out = out.merge(dep[["Trust code", "IMD score"]].rename(columns={"IMD score": "ohid_imd2025"}),
                    on="Trust code", how="left")
    return out.rename(columns={"Trust code": "ods_code"})


def scotland(small: pd.DataFrame) -> pd.DataFrame:
    dz = pd.read_csv(GEO / "dz2011_codes_and_labels.csv", usecols=["DataZone", "HBName"])
    pop = pd.read_csv(GEO / "dz2011_pop_est.csv", usecols=["Year", "DataZone", "Sex", "AllAges"])
    pop = pop[(pop["Year"] == 2019) & (pop["Sex"] == "All")][["DataZone", "AllAges"]]
    s = small[small["nation"] == "S"].rename(columns={"lsoa": "DataZone"}).merge(dz, on="DataZone").merge(pop, on="DataZone")
    return s.groupby("HBName").apply(lambda g: pd.Series({
        "catchment_deprivation": wmean(g, "UK_IMD_E_score", "AllAges"),
        "catchment_population": g["AllAges"].sum(), "n_areas": len(g)}),
        include_groups=False).reset_index().rename(columns={"HBName": "org_name"})


def grouped(small: pd.DataFrame, key: pd.Series, groups: dict[str, list[str]]) -> pd.DataFrame:
    rows = []
    for org, codes in groups.items():
        g = small[key.isin(codes)]
        rows.append({"org_name": org, "catchment_deprivation": g["UK_IMD_E_score"].mean(),
                     "n_areas": len(g)})
    return pd.DataFrame(rows)


def main() -> None:
    small = pd.read_csv(paths.EXTERNAL / "mysociety" / "uk_imd_small_area_E.csv")
    panel = dl.attach_uk_la_context(dl.org_latlon(dl.assign_org_lads(dl.uk_bed_panel())))
    panel = panel[["org_name", "ods_code", "nation", "uk_deprivation"]].rename(
        columns={"uk_deprivation": "hq_deprivation"})

    eng = england(small).assign(method="OHID trust catchment (MSOA21, 2024)")
    sco = scotland(small).assign(method="Health board area (data zones, population-weighted)")
    w = small[small["nation"] == "W"]
    wal = grouped(w, w["lsoa"].map(pd.read_csv(GEO / "lsoa11_lsoa21_lad22.csv")
                                   .drop_duplicates("LSOA11CD").set_index("LSOA11CD")["LAD22CD"]),
                  WALES_LHB).assign(method="Health board area (LSOAs, unweighted)")
    n = small[small["nation"] == "N"]
    ni = grouped(n, n["lsoa"].str[2:4], NI_TRUST).assign(method="HSC trust area (SOAs, unweighted)")

    e = panel[panel["nation"] == "England"].merge(eng, on="ods_code", how="left")
    dv = panel[panel["nation"] != "England"].merge(pd.concat([sco, wal, ni]), on="org_name", how="left")
    out = pd.concat([e, dv], ignore_index=True)
    hq = out["catchment_deprivation"].isna()
    out.loc[hq, "method"] = "Registered address (national specialist)"
    out.loc[hq, "catchment_deprivation"] = out.loc[hq, "hq_deprivation"]
    out = out[["org_name", "ods_code", "nation", "method", "catchment_deprivation", "hq_deprivation",
               "ohid_imd2025", "catchment_population", "n_areas", "coverage"]]
    out.to_csv(OUT / "catchment_deprivation.csv", index=False)

    print(out.groupby(["nation", "method"]).size().to_string())
    print(f"\nmissing catchment score: {out['catchment_deprivation'].isna().sum()}")
    c = out[["catchment_deprivation", "hq_deprivation", "ohid_imd2025"]]
    print("\nPearson r:\n", c.corr().round(3).to_string())
    print("\nSpearman rho:\n", c.corr("spearman").round(3).to_string())
    print("\nby nation (mean, sd):")
    print(out.groupby("nation")[["catchment_deprivation", "hq_deprivation"]].agg(["mean", "std"]).round(1).to_string())


if __name__ == "__main__":
    main()
