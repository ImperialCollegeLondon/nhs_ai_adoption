"""Build one organisation-level table with everything the paper reports per trust.

One row per organisation surveyed (161), with:

* identity: organisation, nation, ODS code, organisation type
* adoption: AI systems deployed and in development (the counts the paper
  uses, num_*_observed), and the departments those deployed systems sit in
* the questionnaire's yes/no items, as the paper labels them (1 yes, 0 no,
  blank unanswered) and the governance score
* context: beds, league-table score (England), 2025 digital maturity score
  (England)

Departments with AI count the curated department categories of each
organisation's deployed systems, counting Organisation-wide as one and leaving
out the labels that are not a department (Clinical, Other, Unknown).
ai_per_department_with_ai leaves organisation-wide use out of both sides:
deployed systems tied to a specific department, over the number of specific
departments.

Writes 3_analysis/output/organisation_all_data.csv and, describing each column,
organisation_all_data_dictionary.csv.

    python 3_analysis/index/build_organisation_all_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402
ROOT = paths.ROOT
import data_loading as dl  # noqa: E402

OUT_CSV = dl.OUT / "organisation_all_data.csv"
OUT_DICT = dl.OUT / "organisation_all_data_dictionary.csv"

NOT_A_DEPARTMENT = {"clinical", "other", "unknown"}
ORG_WIDE = "organisation-wide"

# organisation_data.csv refusal_reason of non-responders -> foi_outcome
NON_RESPONSE = {
    "S12 (Cost Limit)": "refused: cost limit",
    "Cybersecurity": "refused: cybersecurity",
    "No response": "no reply",
}

# organisation_data label column -> name here, with the question it answers.
SURVEY_ITEMS = {  # numbered as in the published questionnaire (Supplementary Table 5)
    "patient_data_used_for_training_label": (
        "q4_patient_data_used_for_training", "Item 4. Local patient data used to train or fine-tune AI"),
    "patient_data_collected_for_training_label": (
        "q5_patient_data_collected_for_training", "Item 5. Patient data collected specifically to train AI"),
    "patient_data_shared_with_third_parties_label": (
        "q6_patient_data_shared_with_third_parties",
        "Item 6. Patient data shared, or planned to be shared, with third-party developers"),
    "public_engagement_before_deployment_label": (
        "q8_ppi_before_deployment", "Item 8. Patient or public engagement before deployment"),
    "public_engagement_ongoing_label": ("q9_ppi_ongoing", "Item 9. Ongoing patient or public engagement"),
    "ai_system_responsibility_label": (
        "q10_named_responsibility_for_ai", "Item 10. A named role, team or committee responsible for AI"),
    "ai_policy_use_label": ("q11a_policy_ai_use", "Item 11a. Governance policy covering AI use"),
    "ai_policy_evaluation_label": (
        "q11b_policy_performance_evaluation", "Item 11b. Governance policy covering evaluation after deployment"),
    "ai_policy_bias_monitoring_label": (
        "q11c_policy_bias_monitoring", "Item 11c. Governance policy covering monitoring for bias"),
}



def _departments_with_ai() -> pd.DataFrame:
    syn = dl.load_synthesis()
    dep = syn[dl.deployed_mask(syn)].copy()
    dep["_depts"] = dep["canonical_department"].map(
        lambda v: {d.strip() for d in str(v).split(",") if d.strip() and str(v) != "nan"})
    rows = []
    def specific(depts):
        return {d for d in depts if d.lower() not in NOT_A_DEPARTMENT | {ORG_WIDE}}

    for org, g in dep.groupby("_org_norm"):
        depts = sorted(d for d in set().union(*g["_depts"]) if d.lower() not in NOT_A_DEPARTMENT)
        org_wide = g["_depts"].map(lambda s: any(d.lower() == ORG_WIDE for d in s))
        rows.append({
            "_org_norm": org,
            "n_departments_with_ai": len(depts),
            "departments_with_ai": " | ".join(depts),
            "n_ai_organisation_wide": int(org_wide.sum()),
            # Tied to a department: not organisation-wide, and has a department.
            "n_ai_department_specific": int((~org_wide & g["_depts"].map(
                lambda s: bool(specific(s)))).sum()),
            "_n_specific_departments": len(specific(depts)),
            "_n_deployed_synthesis": len(g),
        })
    return pd.DataFrame(rows)


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    org = dl.uk_bed_panel()
    types = dl.load_devolved_types().set_index("_org_norm")["trust_type"]
    org["trust_type"] = org["trust_type"].fillna(org["_org_norm"].map(types))
    org = dl.attach_league_scores(org)

    out = pd.DataFrame({
        "org_name": org["org_name"],
        "_org_norm": org["_org_norm"],
        "nation": org["location"],
        "ods_code": org["ods_code"],
        "org_type": org["trust_type"],
        "responded": dl._bool_series(org["response_received"]).astype(int),
    })
    resp = out["responded"] == 1
    # A responder may also have a refusal reason (part of the reply withheld); it still counts as responded.
    out["foi_outcome"] = org["refusal_reason"].map(NON_RESPONSE).mask(resp, "responded")
    if out["foi_outcome"].isna().any():
        raise ValueError(f"no FOI outcome for {out.loc[out['foi_outcome'].isna(), 'org_name'].tolist()}")
    for col, name in [("num_deployed_observed", "num_ai_deployed"),
                      ("num_dev_observed", "num_ai_in_development")]:
        out[name] = pd.to_numeric(org[col], errors="coerce").where(resp)
    for src, (name, _q) in SURVEY_ITEMS.items():
        out[name] = pd.to_numeric(org[src], errors="coerce").where(resp)
    # Count of the three item 11 policies in place; blank (not 0) when none of the
    # three was answered, so that a skipped question is not scored as "no".
    q5 = out[["q11a_policy_ai_use", "q11b_policy_performance_evaluation",
              "q11c_policy_bias_monitoring"]]
    out["governance_score"] = q5.sum(axis=1, min_count=1).where(resp)

    out["beds"] = org["beds_available"]
    out["beds_source"] = org["beds_source"].replace("", np.nan)
    out["league_score"] = org["league_score"]
    out["league_rank"] = org["league_rank"]
    out["league_segment"] = org["segment"]
    out["dma_2025"] = dl.attach_dma(org, ["dma_2025"])["dma_2025"].values

    out = out.merge(_departments_with_ai(), on="_org_norm", how="left")
    deployed = out["num_ai_deployed"]
    out["n_departments_with_ai"] = out["n_departments_with_ai"].where(
        deployed.notna()).fillna(0).where(deployed.notna())
    for c in ["n_ai_organisation_wide", "n_ai_department_specific"]:
        out[c] = out[c].fillna(0).where(deployed.notna())
    # Non-responders have curated records from other sources but no counts here.
    out["departments_with_ai"] = out["departments_with_ai"].where(deployed.notna())
    out["ai_per_department_with_ai"] = np.where(
        out["_n_specific_departments"] > 0,
        out["n_ai_department_specific"] / out["_n_specific_departments"], np.nan)

    check = out[resp].fillna({"_n_deployed_synthesis": 0})
    off = check[check["_n_deployed_synthesis"] != check["num_ai_deployed"]]
    if len(off):
        print(f"note: {len(off)} organisations' deployed count differs from their "
              f"deployed census rows: {off['org_name'].tolist()}")
    out = out.drop(columns=["_n_deployed_synthesis", "_n_specific_departments"])
    return out.drop(columns="_org_norm"), _dictionary(out)


def _dictionary(out: pd.DataFrame) -> pd.DataFrame:
    desc = {
        "org_name": "Organisation surveyed",
        "nation": "England, Scotland, Wales or Northern Ireland",
        "ods_code": "NHS ODS code (England; most devolved organisations have none)",
        "org_type": "NHS England acute typology (Small/Medium/Large/Teaching/Specialist/"
                    "Multi-Service); devolved organisations assigned by the authors on the same scheme",
        "responded": "1 if the organisation answered the FOI request",
        "foi_outcome": "Outcome of the FOI request: responded (including partial replies); refused: cost limit "
                       "(section 12 of the FOI Act); refused: cybersecurity; no reply",
        "num_ai_deployed": "AI systems deployed, from the FOI response and public sources; blank for non-responders",
        "num_ai_in_development": "AI systems in development, including pilots; blank for non-responders",
        "governance_score": "Number of the three AI governance policies in place, 0-3 (items 11a-c); blank if none was answered",
        "beds": "Average daily available overnight beds (England KH03 Q3 2025/26) or the "
                "devolved nation's published count; see beds_source",
        "beds_source": "Source of the bed count: England KH03 or the devolved nation's own publication, which "
                       "count beds differently",
        "league_score": "NHS England acute league table composite score, Q2 2025/26 "
                        "(LOWER is better); England acute trusts only",
        "league_rank": "League-table rank (1 = best)",
        "league_segment": "NHS Oversight Framework segment (1 best to 5)",
        "dma_2025": "2025 Digital Maturity Assessment overall score (England only)",
        "n_departments_with_ai": "Number of department categories with a deployed system, counting "
                                 "Organisation-wide as one; unspecified departments are left out",
        "departments_with_ai": "Names of the departments counted in n_departments_with_ai",
        "n_ai_organisation_wide": "Deployed systems used organisation-wide",
        "n_ai_department_specific": "Deployed systems tied to a specific department (not "
                                    "organisation-wide)",
        "ai_per_department_with_ai": "n_ai_department_specific divided by the number of departments "
                                     "with AI, excluding Organisation-wide; blank if none",
    }
    for name, q in SURVEY_ITEMS.values():
        desc[name] = f"{q}: 1 yes, 0 no, blank if unanswered or the organisation did not respond"
    rows = [{"column": c, "description": desc.get(c, "")} for c in out.columns if c != "_org_norm"]
    return pd.DataFrame(rows)


def main() -> None:
    table, dictionary = build()
    table.to_csv(OUT_CSV, index=False)
    dictionary.to_csv(OUT_DICT, index=False)
    print(f"wrote {OUT_CSV.name} and {OUT_DICT.name}: {len(table)} organisations, "
          f"{table.shape[1]} columns")
    print(table.notna().sum().to_string())


if __name__ == "__main__":
    main()
