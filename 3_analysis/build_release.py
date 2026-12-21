"""Write the data release, the files deposited on figshare, into 3_analysis/release.

    python 3_analysis/build_release.py

final_census.csv    one row per AI system per organisation: census.xlsx without
                    its excluded rows, with nation, classification and registration
ai_products.csv     one row per unique AI system, with its classification and UK registration
vendors.csv         one row per vendor, with its country
organisations.csv   one row per surveyed organisation: FOI outcome, yes/no answers, PSAI
data_dictionary.csv every column of these files
README.md           is written by hand

The original response letters are not included; free-text answers are in the
repository (1_extraction/json/), not in these files.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402

ROOT = Path(paths.__file__).resolve().parent
OUT = ROOT / "3_analysis" / "release"

SYSTEMS = {
    "org_name": "Organisation using or developing the AI system",
    "nation": "England, Scotland, Wales or Northern Ireland",
    "ai_system": "Harmonised name; names containing 'withheld' are systems the organisation would not name",
    "vendor": "Harmonised vendor; blank if not known",
    "creator_type": "commercial, in-house, university or unknown",
    "department": "Department category or categories of use",
    "setting": "clinical, operational or unknown",
    "status": "deployed or in-development (including pilots)",
    "reported_date": "Date reported, YYYY-MM or YYYY where only a year was given; blank if none. For systems in "
                     "development this is the date reported for the pilot or project",
    "nice_esf_group": "NICE Evidence Standards Framework group",
    "oecd_model_type": "OECD model type",
    "uk_registration": "UK medical device registration of the product, commercial products with a named vendor only: "
                       "registered; vendor_only (vendor registered for other products); abroad_only; not_found",
    "uk_device_class": "Highest UK device class held, if registered",
    "evidence": "FOI (response to our request), Public source, or Both",
    "public_source_url": "Public source, where one was used",
}
COUNTS = {
    "n_organisations": "Organisations with at least one system deployed or in development",
    "n_deployed": "Deployed instances (one per organisation and system)",
    "n_in_development": "Instances in development, including pilots",
}
PRODUCTS = {k: SYSTEMS[k] for k in ("ai_system", "vendor", "creator_type", "nice_esf_group", "oecd_model_type")} | {
    "oecd_task": "OECD task",
    "uk_registration": SYSTEMS["uk_registration"], "uk_device_class": SYSTEMS["uk_device_class"]} | COUNTS
VENDORS = {
    "vendor": "Harmonised vendor", "country": "Country of the vendor's headquarters",
    "creator_types": "Creator types of its systems", "n_products": "Unique AI systems",
    "products": "Names of its systems"} | COUNTS
INDEX = {
    "psai": ("ai_adoption_index", "Public-Source AI Adoption Index, 0-100; responders only"),
    "psai_rank": ("rank", "Rank on the PSAI, 1 highest"),
    "domain_integration": ("domain_integration", "PSAI domain score: AI integration"),
    "domain_development": ("domain_development", "PSAI domain score: development capability"),
    "domain_governance": ("domain_governance", "PSAI domain score: governance and engagement"),
    "imputed_domains": ("imputed_domains", "Domain whose score was imputed by regression, if any"),
}
# Survey columns, named by item of the published questionnaire (Supplementary Table 5)
# in organisation_all_data; here they move after the system counts.
ITEMS = [
    "q4_patient_data_used_for_training", "q5_patient_data_collected_for_training",
    "q6_patient_data_shared_with_third_parties", "q8_ppi_before_deployment", "q9_ppi_ongoing",
    "q10_named_responsibility_for_ai", "q11a_policy_ai_use", "q11b_policy_performance_evaluation",
    "q11c_policy_bias_monitoring",
]


def main() -> None:
    org = pd.read_csv(ROOT / "3_analysis/output/organisation_all_data.csv")
    dictionary = pd.read_csv(ROOT / "3_analysis/output/organisation_all_data_dictionary.csv",
                             index_col="column")["description"]
    rest = [k for k in org.columns if k not in ITEMS]
    at = rest.index("num_ai_in_development") + 1
    org = org[rest[:at] + ITEMS + rest[at:]]
    dictionary = pd.concat([dictionary.drop(ITEMS), dictionary[ITEMS]])
    dictionary = dictionary[org.columns].rename_axis("column").rename("description").reset_index()
    idx = pd.read_csv(ROOT / "3_analysis/output/ai_adoption_index.csv")
    inv = pd.read_csv(ROOT / "2_tables/output/ai_system_inventory.csv")

    c = pd.read_excel(ROOT / "2_tables/inputs/census.xlsx")
    c = c[c["exclude"].isna()].copy()
    date = c["clean_deployment_date"].astype(str).str.strip()
    c["reported_date"] = date.where(date.str.match(r"^20\d\d(-\d\d)?$"))
    vendor = c["canonical_vendor"].str.strip()
    c["canonical_vendor"] = vendor.where(vendor.str.lower() != "unknown")
    n = len(c)
    c = (c.merge(org[["org_name", "nation"]], on="org_name", how="left", validate="m:1")
          .merge(inv[["canonical_ai_name", "nice_esf_group", "oecd_model_type", "register_status",
                      "register_class"]], on="canonical_ai_name", how="left", validate="m:1"))
    if len(c) != n or c[["nation", "nice_esf_group"]].isna().any().any():
        raise ValueError("a census row has no organisation or no classification")
    c = c.rename(columns={
        "canonical_ai_name": "ai_system", "canonical_vendor": "vendor", "canonical_department": "department",
        "canonical_status": "status", "register_status": "uk_registration", "register_class": "uk_device_class",
        "source": "evidence", "reference": "public_source_url"})[list(SYSTEMS)]
    c = c.sort_values(["org_name", "ai_system"])

    def counts(by: str) -> pd.DataFrame:
        g = c.assign(dep=c["status"].eq("deployed")).groupby(by)
        return pd.DataFrame({"n_organisations": g["org_name"].nunique(), "n_deployed": g["dep"].sum(),
                             "n_in_development": g["dep"].size() - g["dep"].sum()})

    products = (c.drop_duplicates("ai_system")
                 .merge(inv[["canonical_ai_name", "oecd_task"]],
                        left_on="ai_system", right_on="canonical_ai_name", validate="1:1")
                 .merge(counts("ai_system"), left_on="ai_system", right_index=True)[list(PRODUCTS)]
                 .sort_values("ai_system"))
    ven = pd.read_csv(ROOT / "2_tables/output/unique_vendors.csv").rename(
        columns={"canonical_vendor": "vendor", "unique_products": "n_products"})
    ven["vendor"] = ven["vendor"].str.strip()
    ven = (ven[["vendor", "country", "creator_types", "n_products", "products"]]
           .merge(counts("vendor"), left_on="vendor", right_index=True, how="outer", validate="1:1")[list(VENDORS)]
           .sort_values("vendor"))
    if ven.isna().any().any():
        raise ValueError("vendor table does not match the census")

    x = idx[["org_name"] + [src for src, _ in INDEX.values()]].rename(
        columns={src: new for new, (src, _) in INDEX.items()})
    o = org.merge(x, on="org_name", how="left", validate="1:1")

    d = pd.concat([
        pd.DataFrame([("final_census.csv", k, v) for k, v in SYSTEMS.items()]),
        pd.DataFrame([("ai_products.csv", k, v) for k, v in PRODUCTS.items()]),
        pd.DataFrame([("vendors.csv", k, v) for k, v in VENDORS.items()]),
        dictionary[["column", "description"]].assign(f="organisations.csv")[["f", "column", "description"]]
        .set_axis([0, 1, 2], axis=1),
        pd.DataFrame([("organisations.csv", k, v) for k, (_, v) in INDEX.items()]),
    ]).set_axis(["file", "column", "description"], axis=1)
    undocumented = set(o.columns) - set(d.loc[d["file"] == "organisations.csv", "column"])
    if undocumented:
        raise ValueError(f"columns missing from the dictionary: {undocumented}")

    OUT.mkdir(exist_ok=True)
    c.to_csv(OUT / "final_census.csv", index=False, encoding="utf-8-sig")
    products.to_csv(OUT / "ai_products.csv", index=False, encoding="utf-8-sig")
    ven.to_csv(OUT / "vendors.csv", index=False, encoding="utf-8-sig")
    o.to_csv(OUT / "organisations.csv", index=False, encoding="utf-8-sig")
    d.to_csv(OUT / "data_dictionary.csv", index=False, encoding="utf-8-sig")
    dep = c["status"].eq("deployed")
    print(f"{len(c)} rows: {dep.sum()} deployed, {(~dep).sum()} in development; "
          f"{c['ai_system'].nunique()} systems, {c.loc[c['vendor'].notna(), 'vendor'].nunique()} vendors, "
          f"{c.loc[dep, 'org_name'].nunique()} organisations with a deployed system; "
          f"{len(o)} organisations, {o['psai'].notna().sum()} with a PSAI")
    print("FOI outcome:", o["foi_outcome"].value_counts().to_dict())


if __name__ == "__main__":
    main()
